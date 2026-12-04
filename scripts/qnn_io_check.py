"""qnn_io_check.py - how much of a model's per-inference time is qnn-net-run's output writing?

    python scripts/qnn_io_check.py                       # every workload model
    python scripts/qnn_io_check.py --models cam_det mobilenetv2 --reps 100
    python scripts/qnn_io_check.py --burst               # + NPU burst column

On its own, qnn-net-run writes EVERY inference's output tensors to storage, and
that time lands inside time_model's measurement. The profiler now keeps only the
first output by default (keep_outputs=1). For each model and engine this times
one inference both ways:
  all       keep_outputs="all": every output written (qnn-net-run's own default)
  keep1     keep_outputs=1: only the first output written (the profiler default)
and prints the output size, so a large difference can be traced to it.

Heavy cells are skipped or given few reps: the CPU never runs the UNet or the
VAE here (minutes per call, and it drives the board past 100 C).
"""
from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from profiler import Backend, Profiler  # noqa: E402

ENG = {"cpu": Backend.CPU, "gpu": Backend.GPU, "npu": Backend.NPU}

# model -> (output bytes per inference, {engine: reps}); an engine left out is skipped.
# distilgpt2 writes its logits [1,128,50257] AND twelve KV tensors per inference.
SUITE = {
    "mobilenetv2":     (4_000,       {"cpu": 500, "gpu": 500, "npu": 500}),
    "minilm":          (196_608,     {"cpu": 100, "gpu": 100, "npu": 100}),
    "distilgpt2":      (30_450_176,  {"cpu": 20,  "gpu": 20,  "npu": 20}),
    "sd_text_encoder": (236_544,     {"cpu": 10,  "gpu": 10,  "npu": 10}),
    "sd_unet":         (65_536,      {"gpu": 3,   "npu": 10}),
    "sd_vae_decoder":  (3_145_728,   {"gpu": 3,   "npu": 10}),
    "cam_pre":         (2_076_672,   {"cpu": 100, "gpu": 100, "npu": 100}),
    "cam_det":         (1_206_660,   {"cpu": 100, "gpu": 100, "npu": 100}),
    "cam_frame":       (1_206_660,   {"cpu": 100, "gpu": 100, "npu": 100}),
}
DEFAULT = ["minilm", "distilgpt2", "sd_text_encoder", "sd_vae_decoder"]


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="+", default=DEFAULT,
                    help=f"default: {' '.join(DEFAULT)}; known: {' '.join(SUITE)}")
    ap.add_argument("--reps", type=int, default=None,
                    help="override the per-model reps (the NPU always gets >= 10)")
    ap.add_argument("--burst", action="store_true", help="add keep1 + burst on the NPU")
    a = ap.parse_args(argv[1:])
    p = Profiler()
    cols = ["all", "keep1"] + (["keep1+burst"] if a.burst else [])
    print("\n  per-inference ms\n")
    print(f"  {'model':16} {'engine':6} {'reps':>5} {'out MB':>7} "
          + " ".join(f"{c:>12}" for c in cols) + "   keep1/all")
    for m in a.models:
        out_bytes, engines = SUITE.get(m, (0, {"cpu": 30, "gpu": 30, "npu": 30}))
        for e, n in engines.items():
            n = a.reps or n
            if e == "npu":
                n = max(n, 10)
            cells = []
            for c in cols:
                if c == "keep1+burst" and e != "npu":
                    cells.append(None)
                    continue
                opts = {"keep_outputs": "all"} if c == "all" else {"keep_outputs": 1}
                if c == "keep1+burst":
                    opts["perf_profile"] = "burst"
                p.cool_down()
                r = p.time_model(ENG[e], m, reps=n, **opts)
                cells.append(r["per_inference_ms"] if r["ok"] else None)
                if not r["ok"]:
                    print(f"    {m} {e} {c}: {str(r.get('error'))[:110]}")
            f = lambda v: f"{v:12.3f}" if v else f"{'-':>12}"
            ratio = (f"{cells[1] / cells[0]:8.2f}" if cells[0] and cells[1] else f"{'-':>8}")
            print(f"  {m:16} {e:6} {n:5d} {out_bytes / 1e6:7.2f} "
                  + " ".join(f(v) for v in cells) + f"   {ratio}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
