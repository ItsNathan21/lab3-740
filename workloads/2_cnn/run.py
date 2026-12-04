"""Workload 2: CNN case study - converted networks on the CPU, GPU and NPU.

Converted networks on three engines: MobileNetV2 (an image CNN), MiniLM (a
small text encoder) and DistilGPT2 (a small text decoder), plus MobileNetV2 cut
into three pieces.

    python workloads/2_cnn/run.py                 # the whole study
    python workloads/2_cnn/run.py --part affinity # one section
    python workloads/2_cnn/run.py --model minilm --engine npu

Knobs:

    --part      affinity | floor | split | all
    --model     which network (with --engine: time one model on one engine)
    --engine    cpu | gpu | npu
    --reps      inferences per dispatch
    --core      pin CPU work to cores: 7, 6,7, prime, gold, all
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from profiler import MODELS, Backend, Profiler, model  # noqa: E402

ENGINES = (Backend.CPU, Backend.GPU, Backend.NPU)
STAGES = ("mnv2_s1", "mnv2_s2", "mnv2_s3")


def pin_cpu(p: Profiler, spec) -> None:
    """Apply --core to every CPU time_model/run in this script (GPU/NPU untouched).

    Qualcomm's CPU runtime picks its own thread count; taskset is the only way
    to compare one core against all of them for a converted network.
    """
    if spec is None:
        return
    core = (int(spec) if str(spec).isdigit() else
            [int(c) for c in str(spec).split(",")] if "," in str(spec) else spec)
    tm, run = p.time_model, p.run
    p.time_model = lambda b, name, reps=100: tm(
        b, name, reps=reps, core=core if b is Backend.CPU else None)
    def run_pinned(task, **kw):
        if getattr(task, "workload", None) == "model" and task.backend is Backend.CPU:
            task.core = core
        return run(task, **kw)
    p.run = run_pinned
    print(f"  CPU engine pinned to: {spec}")


def affinity(p: Profiler, reps: int) -> dict:
    """Every model on every engine, per inference."""
    print("\n=== 1. Does the model's op mix decide the engine? ===\n")
    print(f"  {'model':13} {'kind':8} {'MACs':>7}  {'CPU':>8} {'GPU':>8} {'NPU':>8}  best  spread")
    out = {}
    for name in ("mobilenetv2", "minilm", "distilgpt2"):
        row = {}
        for b in ENGINES:
            p.cool_down()
            r = p.time_model(b, name, reps=reps)
            row[str(b)] = r["per_inference_ms"] if r["ok"] else None
        ok = {k: v for k, v in row.items() if v and v > 0}
        if not ok:
            print(f"  {name:13} unavailable -- is it pushed? scripts/model_partition.py")
            continue
        best, worst = min(ok, key=ok.get), max(ok, key=ok.get)
        out[name] = row
        f = lambda v: f"{v:8.2f}" if v else "    FAIL"
        print(f"  {name:13} {MODELS[name]['kind']:8} {MODELS[name]['macs']/1e6:6.0f}M "
              f"{f(row['cpu'])} {f(row['gpu'])} {f(row['npu'])}  {best:4}  "
              f"{ok[worst]/ok[best]:.2f}x")
    print("\n  ms per inference (time_model: graph preparation and the adb round trip"
          "\n  subtracted out). spread = slowest engine / fastest engine.")
    return out


def dispatch_floor(p: Profiler, name: str) -> None:
    """Sweep reps to separate fixed per-dispatch cost from per-inference cost."""
    print(f"\n=== 2. How much of the cost is fixed per dispatch? ({name}) ===\n")
    print(f"  {'engine':6} {'1 rep':>9} {'per-inference':>14} {'fixed overhead':>16}")
    for b in ENGINES:
        p.cool_down()
        r = p.time_model(b, name, reps=100)
        if not r["ok"]:
            continue
        one, per = r["prepare_plus_one_ms"], r["per_inference_ms"]
        print(f"  {str(b):6} {one:8.0f}ms {per:13.2f}ms {one - per:15.0f}ms")
    print("\n  1 rep = wall time of one dispatch with one inference; per-inference from"
          "\n  time_model; fixed overhead = the difference.")


def replicate_vs_split(p: Profiler, reps: int) -> None:
    """The heterogeneous question: copy the model, or cut it up?"""
    print("\n=== 3. Split the model across engines, or replicate it? ===\n")
    solo = {}
    for b in ENGINES:
        p.cool_down()
        r = p.time_model(b, "mobilenetv2", reps=reps)
        if r["ok"]:
            solo[str(b)] = r["per_inference_ms"]
    if not solo:
        print("  mobilenetv2 unavailable")
        return
    best = min(solo, key=solo.get)
    print("  whole model, one engine at a time:")
    for k, v in sorted(solo.items(), key=lambda x: x[1]):
        print(f"    {k:4} {v:7.2f} ms  ->  {1000/v:6.0f} img/s")

    print("\n  SPLIT: three stages, each pinned to its best engine")
    tot, chain = 0.0, []
    for s in STAGES:
        row = {}
        for b in ENGINES:
            p.cool_down()
            r = p.time_model(b, s, reps=reps)
            if r["ok"]:
                row[str(b)] = r["per_inference_ms"]
        if not row:
            print(f"    {s}: unavailable"); return
        bb = min(row, key=row.get)
        chain.append((s, bb, row[bb]))
        tot += row[bb]
        print(f"    {s:9} best={bb:4} {row[bb]:7.2f} ms   "
              f"(cpu {row.get('cpu',0):.2f} / gpu {row.get('gpu',0):.2f} / npu {row.get('npu',0):.2f})")
    print(f"    chain latency = {tot:.2f} ms  (sum: stages run in SERIES)")

    print("\n  REPLICATE: the whole model on all three engines at once")
    # Per engine, the same subtraction time_model uses (reps+1 minus 1), but with
    # all three engines running together. Two things this deliberately avoids:
    #  * one stopwatch around the whole batch: it stops when the SLOWEST engine
    #    finishes, so the fast ones sit idle and the aggregate is understated;
    #  * time.monotonic() around p.run(): that includes the cool-down wait after
    #    a hot run, which once made the baseline longer than the real run and
    #    printed 1.5e9 img/s. r.wall_us is the dispatch itself, no wait.
    def together(n):
        with ThreadPoolExecutor(max_workers=3) as ex:
            return list(ex.map(lambda b: p.run(model(b, "mobilenetv2", reps=n)), ENGINES))
    p.cool_down()
    longs = together(reps + 1)
    p.cool_down()
    bases = together(1)
    conc = {}
    for b, rl, rb in zip(ENGINES, longs, bases):
        if rl.ok and rb.ok and rl.wall_us and rb.wall_us:
            ms = (rl.wall_us - rb.wall_us) / reps / 1000.0
            if ms > 0:
                conc[str(b)] = ms
    if not conc:
        print("    replicate run failed or was too noisy -- raise --reps")
        agg = 0.0
    else:
        for k in sorted(conc, key=conc.get):
            alone = solo.get(k)
            slow = f"   ({conc[k]/alone:.2f}x its solo time)" if alone else ""
            print(f"    {k:4} {conc[k]:7.2f} ms  ->  {1000/conc[k]:6.0f} img/s{slow}")
        agg = sum(1000 / v for v in conc.values())
        ideal = sum(1000 / v for v in solo.values())
        print(f"    {agg:.0f} img/s aggregate   vs   {1000/solo[best]:.0f} img/s on {best} alone"
              f"   ({agg/(1000/solo[best]):.2f}x;  {agg/ideal*100:.0f}% of the {ideal:.0f} img/s"
              f" the three would give if they did not interfere)")



def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=("affinity", "floor", "split", "all"), default="all")
    ap.add_argument("--model", default=None, choices=sorted(MODELS))
    ap.add_argument("--engine", default=None, choices=("cpu", "gpu", "npu"))
    # 100, not 20: at reps=20 the graph-load noise can exceed the per-inference
    # signal, and time_model then refuses the measurement rather than returning a
    # negative time. Verified on this board across all three engines.
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--core", default=None,
                    help="CPU cores the CPU engine may use: a core number (7), a "
                         "list (0,1), prime, gold, all, or a hex mask. Single core "
                         "vs all cores is the knob; omitted = the runtime decides.")
    a = ap.parse_args()
    p = Profiler()
    pin_cpu(p, a.core)

    if a.model and a.engine:            # single point, for exploring by hand
        b = {"cpu": Backend.CPU, "gpu": Backend.GPU, "npu": Backend.NPU}[a.engine]
        p.cool_down()
        r = p.time_model(b, a.model, reps=a.reps)
        print(f"  {a.model} on {a.engine}: {r}")
        return 0 if r["ok"] else 1

    print(f"Converted networks on three engines. reps={a.reps} per dispatch.")
    print()
    if a.part in ("affinity", "all"):
        affinity(p, a.reps)
    if a.part in ("floor", "all"):
        dispatch_floor(p, a.model or "minilm")
    if a.part in ("split", "all"):
        replicate_vs_split(p, a.reps)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
