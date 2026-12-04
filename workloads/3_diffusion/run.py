"""Workload 3: diffusion pipeline - text encoder, UNet and VAE on three engines.

    python workloads/3_diffusion/run.py
    python workloads/3_diffusion/run.py --steps 20 --images 4

Every denoising step has identical shapes, so one UNet DLC serves all N steps.
Two stages sharing one engine are measured separately by replicate.py.

The pipeline, per image:

    text encoder   once      prompt -> [1, 77, 768]
    UNet           N times   latent -> latent      (N = --steps)
    VAE decoder    once      latent -> [1, 3, 512, 512]

Built by scripts/export_diffusion.py.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from profiler import Backend, Profiler, model  # noqa: E402

STAGES = ("sd_text_encoder", "sd_unet", "sd_vae_decoder")
LABEL = {"sd_text_encoder": "text encoder", "sd_unet": "UNet",
         "sd_vae_decoder": "VAE decoder"}
ENGINES = (Backend.CPU, Backend.GPU, Backend.NPU)

# CPU repetitions for the heavy stages. The reps floor of 10 exists for the NPU,
# whose graph preparation survives the 1-vs-(reps+1) subtraction at low reps. The
# CPU prepares quickly and these stages take seconds per inference, so a few reps
# measure them, and many back-to-back CPU calls overheat the board.
CPU_REPS = {"sd_unet": 2, "sd_vae_decoder": 1}
# The CPU runs of the UNet and the VAE take seconds per call and overheat the
# board, so they are skipped unless --with-cpu asks for them. The text encoder
# still runs on all three engines.
CPU_HEAVY = ("sd_unet", "sd_vae_decoder")
# The GPU VAE takes seconds per call, and many back-to-back calls overheat the
# GPU. Its graph preparation is short, so a few reps measure it.
GPU_REPS = {"sd_vae_decoder": 3}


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


def matrix(p: Profiler, reps: int, with_cpu: bool = False) -> dict:
    """Per-inference ms for every (stage, engine), plus the engine spread.

    reps steps DOWN per cell when a stage is slow, so that one dispatch stays
    inside the 180 s dispatch timeout instead of failing.
    """
    print(f"\n=== 1. Where does each stage want to run?  (reps<={reps}) ===\n")
    if not with_cpu:
        print("  (CPU skipped for the UNet and VAE: seconds per call, and it heats the")
        print("   board past 100 C. --with-cpu includes them.)\n")
    print(f"  {'stage':14} " + " ".join(f"{str(b):>10}" for b in ENGINES)
          + "   best  spread")
    out: dict = {}
    for s in STAGES:
        row = {}
        for b in ENGINES:
            if b is Backend.CPU and s in CPU_HEAVY and not with_cpu:
                row[b] = None
                continue
            top = (min(reps, CPU_REPS.get(s, reps)) if b is Backend.CPU else
                   min(reps, GPU_REPS.get(s, reps)) if b is Backend.GPU else reps)
            for n in [x for x in (top, 3, 1) if x <= top]:
                p.cool_down()
                r = p.time_model(b, s, reps=n)
                if r["ok"]:
                    row[b] = r["per_inference_ms"]
                    break
            else:
                row[b] = None
        out[s] = row
        got = {b: v for b, v in row.items() if v}
        best = min(got, key=got.get) if got else None
        cells = " ".join(f"{row[b]:10.1f}" if row[b] else f"{'n/a':>10}" for b in ENGINES)
        spread = max(got.values()) / min(got.values()) if len(got) > 1 else 1.0
        print(f"  {LABEL[s]:14} {cells}   {str(best) if best else '-':4} {spread:6.1f}x")
    return out


def budgets(m: dict, steps: int) -> None:
    """Single-image latency: every engine alone, then the best per-stage mix."""
    print(f"\n=== 2. One image, {steps} denoising steps ===\n")
    per = {}
    for b in ENGINES:
        te, un, va = (m[s][b] for s in STAGES)
        if None in (te, un, va):
            continue
        per[b] = te + steps * un + va
        print(f"  everything on {str(b):4} {per[b]/1000:8.2f} s"
              f"   (te {te:6.1f} + {steps}x unet {un:7.1f} + vae {va:7.1f} ms)")
    best_single = min(per, key=per.get)

    mix, total = {}, 0.0
    for s in STAGES:
        got = {b: v for b, v in m[s].items() if v}
        b = min(got, key=got.get)
        mix[s] = b
        total += got[b] * (steps if s == "sd_unet" else 1)
    print(f"\n  best engine per stage:  " +
          ", ".join(f"{LABEL[s]}->{mix[s]}" for s in STAGES))
    print(f"  that mix                {total/1000:8.2f} s")
    print(f"  best single engine      {per[best_single]/1000:8.2f} s  ({best_single})")
    gain = per[best_single] / total
    print(f"\n  splitting buys {gain:.3f}x.")
    un_share = steps * m["sd_unet"][mix["sd_unet"]] / total
    print(f"  (the UNet is {un_share:.0%} of that mix's time)")
    return mix, per, best_single


def pipeline(p: Profiler, m: dict, steps: int, images: int) -> None:
    """The actual heterogeneous win: overlap stages of DIFFERENT images."""
    print(f"\n=== 3. {images} images: overlap the stages ===\n")
    print("  Sequential, everything on the best single engine, is the baseline.")
    print("  Pipelined: UNet holds one engine while te+vae run on another, so")
    print("  image N denoises while image N-1 decodes.\n")

    un_b = min({b: v for b, v in m["sd_unet"].items() if v},
               key=lambda b: m["sd_unet"][b])
    # Put te+vae on the best engine that is NOT the UNet's -- co-locating them
    # with the UNet would serialize, and on the Hexagon that is brutal (disc 75).
    others = [b for b in ENGINES if b is not un_b]
    side = min(others, key=lambda b: (m["sd_text_encoder"][b] or 9e9)
                                     + (m["sd_vae_decoder"][b] or 9e9))
    unet_ms = steps * m["sd_unet"][un_b]
    side_ms = m["sd_text_encoder"][side] + m["sd_vae_decoder"][side]
    seq = min(m["sd_text_encoder"][b] + steps * m["sd_unet"][b] + m["sd_vae_decoder"][b]
              for b in ENGINES if all(m[s][b] for s in STAGES))
    print(f"  UNet on {str(un_b):4} {unet_ms/1000:7.2f} s/image")
    print(f"  te+vae on {str(side):4} {side_ms/1000:7.2f} s/image  (overlapped)")
    steady = max(unet_ms, side_ms)
    print(f"\n  sequential   {images * seq/1000:8.2f} s for {images} images")
    print(f"  pipelined    {(seq + (images-1)*steady)/1000:8.2f} s"
          f"   steady state {steady/1000:.2f} s/image")
    print(f"  throughput gain {seq/steady:.2f}x")
    print("\n  Measuring the overlap for real (2 stages, concurrent):")
    a = model(un_b, "sd_unet"); a.name = "unet"
    b = model(side, "sd_vae_decoder"); b.name = "vae"
    p.cool_down()
    t0 = time.time(); [p.run(a), p.run(b)]; ser = time.time() - t0
    p.cool_down()
    t0 = time.time(); p.run_parallel([a, b]); par = time.time() - t0
    print(f"    serial {ser:.2f} s   parallel {par:.2f} s   {ser/par:.2f}x")
    print("\n  Two stages on ONE engine: python workloads/3_diffusion/replicate.py --part trap")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=20, help="denoising steps per image")
    ap.add_argument("--images", type=int, default=4)
    # 10 is the floor, not a suggestion. These graphs are large -- the UNet DLC is
    # 1.23 GB -- and the NPU's graph preparation is the biggest of the three
    # engines. With too few reps, preparation that survives the N=1/N=reps+1
    # subtraction is counted as inference time.
    ap.add_argument("--reps", type=int, default=10,
                    help="inferences per timing. 10 is a floor: fewer leaves graph"
                         " preparation in the numbers and can invert the result")
    ap.add_argument("--with-cpu", action="store_true",
                    help="also time the CPU on the UNet and VAE (slow, and hot)")
    ap.add_argument("--core", default=None,
                    help="CPU cores the CPU engine may use: a core number (7), a "
                         "list (0,1), prime, gold, all, or a hex mask. Single core "
                         "vs all cores is the knob; omitted = the runtime decides.")
    a = ap.parse_args(argv[1:])

    p = Profiler()
    pin_cpu(p, a.core)
    if a.reps < 10:
        print(f"\n  WARNING: reps={a.reps} is below the floor of 10. Graph preparation can")
        print(  "  survive the subtraction (most on the NPU), so per-inference times,")
        print(  "  and which engine looks best, may be wrong.\n")
    m = matrix(p, a.reps, a.with_cpu)
    if not all(any(v for v in m[s].values()) for s in STAGES):
        print("\n  Stages missing. Build them:")
        print("    python scripts/export_diffusion.py --model nota-ai/bk-sdm-tiny")
        return 1
    budgets(m, a.steps)
    pipeline(p, m, a.steps, a.images)

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
