"""Workload 5: real-time camera pipeline - object detection at a frame rate.

    python workloads/5_camera/run.py --part stages          # measure, save
    python workloads/5_camera/run.py --part stream          # replay the clip
    python workloads/5_camera/run.py --part stream --pre gpu --det npu
    python workloads/5_camera/run.py --part stream --fused npu --fps 60
    python workloads/5_camera/run.py --part stream --replicate npu,gpu
    python workloads/5_camera/run.py --part overlap --pre gpu --det npu

The pipeline, per camera frame (640x480, BGR):

    stage 1  pre    resize + letterbox to 416x416      cam_pre.dlc     CPU / GPU / NPU
    stage 2  det    YOLOX-nano object detector          cam_det.dlc     CPU / GPU / NPU
    stage 3  post   decode boxes, threshold, NMS       yolox_post      CPU
    (1+2)    fused  stages 1 and 2 as ONE graph         cam_frame.dlc   CPU / GPU / NPU

Frames arrive at a fixed rate (--fps). Every frame has a latency budget
(--deadline-ms) from the moment it arrives to the moment its boxes are ready.

How the stream is measured. Each stage on this board is its own program launch,
and a launch costs more than a frame period, so frames cannot be fed one Task at
a time. Instead:

  * Stages 1 and 2 have fixed shapes and dense math: their cost is the same for
    every frame. They are timed per inference with time_model (launch and graph
    preparation subtracted out), on one stored frame. That time still includes
    qnn-net-run loading the input file and converting it for the engine; the
    writing of outputs is switched off (keep_outputs=1, see qnn_opts).
  * Stage 3's cost depends on the frame -- how many candidate boxes clear the
    threshold -- so yolox_post runs over all frames of the recorded clip and
    reports each frame's time.
  * --part stream then REPLAYS the clip: frames arrive every 1000/fps ms, each
    stage occupies its engine for its measured time, stages on the same engine
    wait their turn, and frames are processed in order. That gives throughput,
    per-frame latency, deadline misses and engine utilisation for any mapping.

The replay is a model built on measured stage times. It assumes engines do not
slow each other down, and it assumes the handoff between stages is free unless
you say otherwise (--handoff-ms). --part overlap measures the first assumption:
it runs the mapping's stages on their engines AT THE SAME TIME and reports how
much each one slowed down; --contention feeds those slowdowns back into the replay
of the same mapping. (The CPU box filter is not part of that measurement.)

--part stages saves every measurement to --db (camera_stages.json), and the other
parts read it, so the board is measured once and the replay can be rerun freely.

Built by scripts/export_camera.py; the clip is synthetic (a slow pan and zoom
over one still image, 60 frames), because the board has no camera we can open
from adb and a recorded clip gives every run the same input.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from profiler import Backend, Profiler, custom, model  # noqa: E402

ENGINES = {"cpu": Backend.CPU, "gpu": Backend.GPU, "npu": Backend.NPU}
STAGES = {"pre": "cam_pre", "det": "cam_det", "fused": "cam_frame"}
CLIP = "/data/local/tmp/cam/det_out_clip.raw"
CLIP_FRAMES = 60


# ── measurement ────────────────────────────────────────────────────────────────

def pin_core(spec):
    if spec is None:
        return None
    s = str(spec)
    return int(s) if s.isdigit() else [int(c) for c in s.split(",")] if "," in s else s


def qnn_opts(a) -> dict:
    """qnn-net-run settings for every model dispatch in this script.

    keep_outputs=1 (the profiler's default, spelled out here): qnn-net-run on
    its own writes every inference's output tensors to storage. Here those
    tensors are 1-2 MB per frame, and writing them cost more than the detector
    itself (scripts/qnn_io_check.py). --keep-all-outputs writes them all.
    """
    o = {"keep_outputs": "all"} if a.keep_all_outputs else {"keep_outputs": 1}
    if a.perf:
        o["perf_profile"] = a.perf
    return o


def measure_models(p: Profiler, reps: int, core, opts: dict) -> dict:
    """Per-inference ms for every (stage, engine). Graph preparation and the adb
    round trip are subtracted out (time_model). The NPU needs reps >= 10."""
    print(f"\n=== stages 1 and 2: per-inference time on each engine (reps={reps}) ===\n")
    print(f"  qnn-net-run options: {opts or 'none'}\n")
    print(f"  {'stage':8} " + " ".join(f"{e:>10}" for e in ENGINES) + "   (ms per frame)")
    out: dict = {}
    for st, name in STAGES.items():
        row = {}
        for e, b in ENGINES.items():
            n = max(reps, 10) if e == "npu" else reps
            p.cool_down()
            o = {k: v for k, v in opts.items() if k != "perf_profile" or e == "npu"}
            r = p.time_model(b, name, reps=n, core=core if e == "cpu" else None, **o)
            row[e] = r["per_inference_ms"] if r["ok"] else None
            if not r["ok"]:
                print(f"    {st} on {e}: {str(r.get('error'))[:110]}")
        out[st] = row
        print(f"  {st:8} " + " ".join(f"{row[e]:10.3f}" if row[e] else f"{'n/a':>10}"
                                       for e in ENGINES))
    return out


def measure_post(p: Profiler, frames: int, iterations: int, conf: float,
                 iou: float, core) -> dict | None:
    """Stage 3 over the whole recorded clip: one time per frame."""
    print(f"\n=== stage 3: box filter on the CPU, every frame of the clip "
          f"(conf={conf}, iou={iou}) ===\n")
    p.cool_down()
    t = custom(Backend.CPU, "yolox_post", input=CLIP, frames=frames,
               iterations=iterations, conf=conf, iou=iou)
    if core is not None:
        t.core = core
    r = p.run(t)
    if not r.ok:
        print(f"  failed: {r.error}")
        print("  Is it on the board?  python scripts/new_kernel.py yolox_post --push")
        return None
    f = r.fields
    frame_us = [float(x) for x in str(f["frame_us"]).split(",")]
    boxes = [int(x) for x in str(f["frame_boxes"]).split(",")]
    print(f"  mean {f['mean_us']:.1f} us   p50 {f['p50_us']:.1f}   p99 {f['p99_us']:.1f}"
          f"   max {f['max_us']:.1f}   boxes/frame {f['boxes_mean']:.2f}"
          f"   candidates/frame {f['candidates_mean']:.1f}")
    return {"conf": conf, "iou": iou, "frame_ms": [u / 1000.0 for u in frame_us],
            "boxes": boxes, "mean_us": f["mean_us"], "p99_us": f["p99_us"],
            "fingerprint": f.get("fingerprint")}


def together(p: Profiler, jobs: list[tuple[str, str]], reps: int, opts: dict) -> dict:
    """Per-inference ms for each (stage, engine) while ALL of them run at once.

    Same subtraction as time_model -- a reps+1 run minus a 1-rep run -- but with
    every job dispatched at the same moment, so each one sees the others' load.
    """
    def go(n):
        with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
            return list(ex.map(lambda j: p.run(model(
                ENGINES[j[1]], STAGES[j[0]], reps=n(j),
                **{k: v for k, v in opts.items() if k != "perf_profile" or j[1] == "npu"})),
                jobs))
    p.cool_down()
    longs = go(lambda j: (max(reps, 10) if j[1] == "npu" else reps) + 1)
    p.cool_down()
    bases = go(lambda j: 1)
    out = {}
    for j, rl, rb in zip(jobs, longs, bases):
        n = max(reps, 10) if j[1] == "npu" else reps
        ok = rl.ok and rb.ok and rl.wall_us and rb.wall_us
        ms = (rl.wall_us - rb.wall_us) / n / 1000.0 if ok else None
        out[j] = ms if ms and ms > 0 else None
    return out


# ── the replay ─────────────────────────────────────────────────────────────────

def plan(a) -> tuple[str, list]:
    """The mapping from the command line, as (label, stages).

    Pipeline: a list of (stage, engine); a frame runs them in order.
    Replicate: whole frames go to whichever listed engine frees up first.
    """
    if a.replicate:
        engs = a.replicate.split(",")
        return (f"replicate fused on {'+'.join(engs)}, post on cpu", [("replicate", engs)])
    if a.fused:
        return (f"fused on {a.fused}, post on cpu", [("fused", a.fused), ("post", "cpu")])
    return (f"pre on {a.pre}, det on {a.det}, post on cpu",
            [("pre", a.pre), ("det", a.det), ("post", "cpu")])


def replay(db: dict, stages: list, fps: float, frames: int, deadline_ms: float,
           handoff_ms: float, max_inflight: int | None, slow: dict) -> dict:
    """Frames arrive every 1000/fps ms; each stage holds its engine for its time.

    Frames are taken in arrival order. A stage starts when its frame's previous
    stage is done AND its engine is free. With max_inflight set, a frame that
    arrives while that many older frames are still unfinished is dropped -- what
    a camera app does when it falls behind. slow[(stage, engine)] multiplies a
    stage's time (from --part overlap).
    """
    period = 1000.0 / fps
    post = db["post"]["frame_ms"]
    def dur(st, eng, i):
        base = post[i % len(post)] if st == "post" else db["models"][st][eng]
        if base is None:
            raise SystemExit(f"no measurement for {st} on {eng}: run --part stages")
        return base * slow.get((st, eng), 1.0)

    free = {}                       # engine -> time it is next free
    busy = {}                       # engine -> total busy time
    done, lat, dropped = [], [], 0
    for i in range(frames):
        t = i * period
        if max_inflight and sum(1 for f in done if f > t) >= max_inflight:
            dropped += 1
            continue
        ready, prev = t, None
        for st, eng in stages:
            if st == "replicate":
                e = min(eng, key=lambda x: free.get(x, 0.0))
                seq = [("fused", e)]
            else:
                seq = [(st, eng)]
            for s2, e2 in seq:
                if prev is not None and prev != e2:
                    ready += handoff_ms
                d = dur(s2, e2, i)
                start = max(ready, free.get(e2, 0.0))
                free[e2] = ready = start + d
                busy[e2] = busy.get(e2, 0.0) + d
                prev = e2
        if stages[0][0] == "replicate":         # post always follows on the CPU
            if prev != "cpu":
                ready += handoff_ms
            d = dur("post", "cpu", i)
            start = max(ready, free.get("cpu", 0.0))
            free["cpu"] = ready = start + d
            busy["cpu"] = busy.get("cpu", 0.0) + d
        done.append(ready)
        lat.append(ready - t)

    span = max(done) if done else 1.0
    s = sorted(lat)
    pct = lambda q: s[min(len(s) - 1, int(q * (len(s) - 1)))] if s else float("nan")
    return {"done": len(done), "dropped": dropped,
            "missed": sum(1 for x in lat if x > deadline_ms),
            # steady-state rate: frames finished per second between the first
            # and the last completion
            "fps": ((len(done) - 1) / ((done[-1] - done[0]) / 1000.0)
                    if len(done) > 1 and done[-1] > done[0] else 0.0),
            "p50": pct(0.5), "p99": pct(0.99), "max": s[-1] if s else float("nan"),
            "util": {e: busy[e] / span for e in busy}, "lat": lat}


def print_replay(label: str, r: dict, a) -> None:
    print(f"  {label}")
    print(f"    {a.frames} frames at {a.fps:g} fps, deadline {a.deadline_ms:g} ms, "
          f"handoff {a.handoff_ms:g} ms per engine change"
          + (f", drop when {a.max_inflight} in flight" if a.max_inflight else ""))
    print(f"    completed {r['done']}   dropped {r['dropped']}   "
          f"missed deadline {r['missed']}   achieved {r['fps']:.1f} fps")
    print(f"    latency ms   p50 {r['p50']:.2f}   p99 {r['p99']:.2f}   max {r['max']:.2f}")
    print("    engine busy  " + "   ".join(f"{e} {u * 100:5.1f}%"
                                         for e, u in sorted(r["util"].items())))
    if a.trace:
        print("    frame  latency ms")
        for i, x in enumerate(r["lat"][:a.trace]):
            print(f"    {i:5d}  {x:9.2f}")


# ── main ───────────────────────────────────────────────────────────────────────

def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=("stages", "stream", "overlap"), default="stages")
    ap.add_argument("--db", default="camera_stages.json",
                    help="where --part stages saves its measurements, and the "
                         "others read them")
    # measuring
    ap.add_argument("--reps", type=int, default=100, help="inferences per timing "
                    "(the NPU always gets at least 10)")
    ap.add_argument("--perf", default=None,
                    help="NPU perf profile for qnn-net-run: burst, high_performance, "
                         "sustained_high_performance, balanced, power_saver, ...")
    ap.add_argument("--keep-all-outputs", action="store_true",
                    help="let qnn-net-run write every inference's output (its default)")
    ap.add_argument("--conf", type=float, default=0.3, help="box score threshold")
    ap.add_argument("--iou", type=float, default=0.45, help="NMS overlap threshold")
    ap.add_argument("--iterations", type=int, default=5,
                    help="passes over the clip for the box filter")
    ap.add_argument("--core", default=None,
                    help="pin CPU work to cores: 7, 6,7, prime, gold, all")
    # the mapping
    ap.add_argument("--pre", choices=sorted(ENGINES), default="gpu")
    ap.add_argument("--det", choices=sorted(ENGINES), default="npu")
    ap.add_argument("--fused", choices=sorted(ENGINES), default=None,
                    help="run stages 1+2 as one graph on this engine instead")
    ap.add_argument("--replicate", default=None,
                    help="engines to send whole frames to, e.g. npu,gpu")
    # the stream
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--frames", type=int, default=300,
                    help="frames to replay (the 60-frame clip loops)")
    ap.add_argument("--deadline-ms", type=float, default=100.0)
    ap.add_argument("--handoff-ms", type=float, default=0.0,
                    help="cost added each time a frame moves to another engine")
    ap.add_argument("--max-inflight", type=int, default=None,
                    help="drop a frame that arrives while this many are unfinished")
    ap.add_argument("--contention", action="store_true",
                    help="apply the slowdowns --part overlap saved")
    ap.add_argument("--trace", type=int, default=0, help="print the first N latencies")
    a = ap.parse_args(argv[1:])

    db_path = pathlib.Path(a.db)
    db = json.loads(db_path.read_text()) if db_path.exists() else {}
    core = pin_core(a.core)

    if a.part == "stages":
        p = Profiler()
        db["models"] = measure_models(p, a.reps, core, qnn_opts(a))
        db["qnn_opts"] = qnn_opts(a)
        post = measure_post(p, CLIP_FRAMES, a.iterations, a.conf, a.iou, core)
        if post:
            db["post"] = post
        db["core"] = a.core
        db_path.write_text(json.dumps(db, indent=1))
        print(f"\n  saved to {db_path}")
        return 0

    label, stages = plan(a)
    if a.part == "overlap":
        if stages[0][0] == "replicate":
            jobs = [("fused", e) for e in stages[0][1]]
        else:
            jobs = [(s, e) for s, e in stages if s != "post"]
        if len({e for _, e in jobs}) < len(jobs):
            raise SystemExit("two stages share an engine: they cannot overlap; "
                             "the replay already runs them one after the other")
        if "models" not in db:
            raise SystemExit(f"no {db_path}: run --part stages first")
        p = Profiler()
        print(f"\n=== overlap: {', '.join(f'{s} on {e}' for s, e in jobs)} "
              f"at the same time (reps={a.reps}) ===\n")
        got = together(p, jobs, a.reps, qnn_opts(a))
        slow = db.setdefault("slowdown", {}).setdefault(label, {})
        for (s, e), ms in got.items():
            solo = db["models"][s][e]
            if ms and solo:
                slow[f"{s}@{e}"] = ms / solo
                print(f"  {s:6} on {e}   alone {solo:8.3f} ms   together {ms:8.3f} ms"
                      f"   x{ms / solo:.2f}")
            else:
                print(f"  {s:6} on {e}   no timing")
        db_path.write_text(json.dumps(db, indent=1))
        print(f"\n  saved to {db_path}; replay with --part stream --contention")
        return 0

    # stream
    if "models" not in db or "post" not in db:
        raise SystemExit(f"no complete {db_path}: run --part stages first")
    slow = {}
    if a.contention:
        for k, v in db.get("slowdown", {}).get(label, {}).items():
            s, e = k.split("@")
            slow[(s, e)] = v
        if not slow:
            print("  (no slowdowns saved yet: run --part overlap with this mapping)")
    print(f"\n=== stream replay ===\n")
    r = replay(db, stages, a.fps, a.frames, a.deadline_ms, a.handoff_ms,
               a.max_inflight, slow)
    print_replay(label + ("  [with measured contention]" if slow else ""), r, a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
