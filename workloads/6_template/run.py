"""Part 2 template - your own converted network on the CPU, GPU and NPU.

Copy this folder to workloads/6_<name>/, fill in the YOUR MODEL block below,
then, in the container:

    python workloads/6_<name>/run.py --check            # is the output right on every engine?
    python workloads/6_<name>/run.py --time             # per-inference time on every engine
    python workloads/6_<name>/run.py --time --reps 300 --engine npu

Before this works you must have (see the handout, "Porting your workload"):
  1. exported and converted your network (scripts/export_camera.py, STEP 1-4),
     including a reference output saved with ONNX Runtime;
  2. pushed the .dlc, the input .raw files and the input list to
     /data/local/tmp/<BOARD_DIR>/ and run
     python scripts/lab4_setup.py --runtime-to <BOARD_DIR>

--check and --time are a starting point. Your experiments (sweeps, combinations
of engines, splits) go in this file too, as new functions next to them.
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from profiler import MODEL_DIR, MODELS, Backend, Profiler, model  # noqa: E402

# ── YOUR MODEL: fill these in ─────────────────────────────────────────────────
NAME = "mymodel"            # the name you use in model() and time_model()
BOARD_DIR = "mymodel"       # folder under /data/local/tmp with the .dlc, inputs and runtime
DLC = "model.dlc"           # the converted network
LIST = "l_in.txt"           # the input list (one line: the input file(s))
MACS = 1.2e9                # multiply-accumulates per inference: your own count
REFERENCE = HERE / "reference.raw"   # ONNX Runtime's output, float32, from your export script
OUTPUT = None               # the output file in Result_0/ (e.g. "y.raw"); None = the only one
TOLERANCE = 0.05            # largest relative error ||board - ref|| / ||ref|| you accept.
                            # Justify your choice in your report (see compare() below).
# ──────────────────────────────────────────────────────────────────────────────

# Registering here, not in profiler.py: profiler.py is replaced when it is updated.
MODELS[NAME] = {"dir": BOARD_DIR, "dlc": DLC, "list": LIST, "macs": MACS}

ENGINES = {"cpu": Backend.CPU, "gpu": Backend.GPU, "npu": Backend.NPU}


def on_board(p: Profiler) -> None:
    """Stop early, with a clear message, if a file this model needs is not on the board."""
    folder = f"{MODEL_DIR}/{BOARD_DIR}"
    out, _, _ = p.device.shell(f"ls {folder} 2>/dev/null")
    have = set(out.split())
    missing = [f for f in (DLC, LIST, "qnn-net-run") if f not in have]
    if missing:
        hint = ("python scripts/lab4_setup.py --runtime-to " + BOARD_DIR
                if missing == ["qnn-net-run"] else "adb push them (step 2 of the handout)")
        raise SystemExit(f"not on the board in {folder}: {', '.join(missing)}. Fix: {hint}")


def board_output(p: Profiler, engine: Backend) -> np.ndarray:
    """Pull the first inference's output of the last run on `engine`."""
    folder = f"{MODEL_DIR}/{BOARD_DIR}/run_{NAME}_{engine}/Result_0"
    name = OUTPUT
    if name is None:
        out, _, _ = p.device.shell(f"ls {folder}")
        raws = [f for f in out.split() if f.endswith(".raw")]
        if len(raws) != 1:
            raise SystemExit(f"{folder} holds {raws or 'no .raw files'}; set OUTPUT to the "
                             f"one to compare against the reference.")
        name = raws[0]
    with tempfile.TemporaryDirectory() as tmp:
        local = pathlib.Path(tmp) / name
        r = subprocess.run(["adb", "pull", f"{folder}/{name}", str(local)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"adb pull failed: {(r.stderr or r.stdout).strip()}")
        return np.fromfile(local, dtype=np.float32)


def compare(board: np.ndarray, ref: np.ndarray) -> tuple[bool, str]:
    """First check: the raw numbers, as ||board - ref|| / ||ref|| over the whole output.

    CPU and GPU results normally land far below TOLERANCE. The NPU often does
    not: it computes in lower precision, so its raw numbers drift even when its
    answer is right. On Workload 5's detector the NPU was 11% off overall, yet it
    found the same objects with nearly the same scores. When this check fails,
    task_check() below decides.
    """
    rel = float(np.linalg.norm(board - ref) / max(np.linalg.norm(ref), 1e-30))
    worst = float(np.abs(board - ref).max())
    return rel <= TOLERANCE, f"relative error {rel:.2e} (worst value off by {worst:.3g})"


def task_check(board: np.ndarray, ref: np.ndarray) -> tuple[bool, str] | None:
    """Second check: the answer your application uses. WRITE THIS for your model.

    Turn both outputs into what your application actually produces (the class,
    the detections, the words, the image) and compare those. Return (ok,
    message), or None while it is not written. Example for a classifier with
    1000 classes:

        b, r = board.reshape(-1, 1000), ref.reshape(-1, 1000)
        same = float((b.argmax(1) == r.argmax(1)).mean())
        return same == 1.0, f"top-1 class matches on {same:.0%} of inputs"

    Report both checks for every engine in your report, and justify the
    thresholds you chose.
    """
    return None


def check(p: Profiler, engines: list[str]) -> list[str]:
    """Run once on each engine and compare the output with the reference.
    Returns the engines that passed."""
    if not REFERENCE.is_file():
        raise SystemExit(f"{REFERENCE} not found: save ONNX Runtime's output there first "
                         f"(export_camera.py, STEP 2).")
    ref = np.fromfile(REFERENCE, dtype=np.float32)
    passed = []
    print(f"Check {NAME} against {REFERENCE.name} ({ref.size} values, "
          f"relative tolerance {TOLERANCE})")
    for e in engines:
        r = p.run(model(ENGINES[e], NAME))
        if not r.ok:
            print(f"  {e}: run failed: {str(r.error)[:200]}")
            continue
        got = board_output(p, ENGINES[e])
        if got.size != ref.size:
            print(f"  {e}: {got.size} values, reference has {ref.size}: wrong output file "
                  f"or shape")
            continue
        ok, why = compare(got, ref)
        if not ok:
            task = task_check(got, ref)
            if task is None:
                why += "; write task_check() to judge this engine by your application's answer"
            else:
                ok, task_why = task
                why += f"; task check: {task_why}"
        print(f"  {e}: {why}   {'PASS' if ok else 'FAIL'}")
        if ok:
            passed.append(e)
    return passed


def time_all(p: Profiler, engines: list[str], reps: int) -> None:
    """Per-inference time on each engine, from a cool board."""
    print(f"Time {NAME}, reps={reps}")
    for e in engines:
        p.cool_down()
        t = p.time_model(ENGINES[e], NAME, reps=reps)
        if t["ok"]:
            print(f"  {e}: {t['per_inference_ms']:.3f} ms/inference   "
                  f"(prepare + first: {t['prepare_plus_one_ms']:.0f} ms)")
        else:
            print(f"  {e}: {t['error']}")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare each engine with the reference")
    ap.add_argument("--time", action="store_true", help="per-inference time on each engine")
    ap.add_argument("--engine", default="cpu,gpu,npu", help="e.g. npu or cpu,gpu")
    ap.add_argument("--reps", type=int, default=100,
                    help="inferences per timed run (the NPU needs at least 10)")
    a = ap.parse_args(argv[1:])
    engines = [e.strip() for e in a.engine.split(",")]
    bad = [e for e in engines if e not in ENGINES]
    if bad:
        ap.error(f"unknown engine {bad}; use cpu, gpu, npu")
    if not (a.check or a.time):
        ap.error("say what to do: --check, --time, or both")
    p = Profiler()
    on_board(p)
    if a.check:
        passed = check(p, engines)
        failed = [e for e in engines if e not in passed]
        if failed:
            print(f"\nNot timing {', '.join(failed)}: its output failed both checks or "
                  f"task_check() is not written yet.")
        engines = passed
    if a.time and engines:
        time_all(p, engines, a.reps)
    return 0 if engines else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
