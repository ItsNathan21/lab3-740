"""bench.py - llama-bench on the board, one setting at a time, on a cool board.

llama.cpp runs outside profiler.py, so it gets none of the profiler's pacing. Run
as llama-bench normally does -- every setting back to back, in order -- the last
settings run on the hottest board, and a trend in temperature looks like a trend
in the setting you are sweeping.

So this runs each setting as its own llama-bench call, waits for the board to
drop below --cool before each one, shuffles the order every round, and repeats.
Run it from the lab container (it uses profiler.py's adb connection).

    python workloads/4_llm_chatbot/bench.py --engine npu --ngl 0,4,8,12,16,99
    python workloads/4_llm_chatbot/bench.py --engine cpu --threads 1,2,4,6,8
    python workloads/4_llm_chatbot/bench.py --engine gpu --ngl 0,8,99 -p 512 -n 128

Needs llama.cpp pushed to /data/local/tmp/llama.cpp and a GGUF model on the board.
"""

from __future__ import annotations

import argparse
import csv
import io
import itertools
import pathlib
import random
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from profiler import Profiler  # noqa: E402

LLAMA = "/data/local/tmp/llama.cpp"
MODEL = "/data/local/tmp/gguf/Llama-3.2-1B-Instruct-Q4_0.gguf"
LIBS = ("LD_LIBRARY_PATH=./lib ADSP_LIBRARY_PATH=./lib CDSP_LIBRARY_PATH=./lib")
# What llama.cpp's own scripts/snapdragon/run.py sets for each engine.
ENGINE = {
    "npu": ("GGML_HEXAGON_DEVICES=HTP0", "--device HTP0 --ubatch-size 1024"),
    "gpu": ("", "--device GPUOpenCL"),
    "cpu": ("", "--device none"),
}


def ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def run_one(p: Profiler, a, ngl: int, t: int, poll: str = "on") -> dict | None:
    env, dev = ENGINE[a.engine]
    # GGML_HEXAGON_OPPOLL=1 (what llama.cpp's own Snapdragon script sets): the
    # host polls for each NPU operation to finish instead of waiting to be told.
    if a.engine == "npu" and poll == "on":
        env += " GGML_HEXAGON_OPPOLL=1"
    cmd = (f"cd {LLAMA} && {LIBS} {env} ./bin/llama-bench -m {a.model} "
           f"-p {a.p} -n {a.n} -ngl {ngl} -t {t} -r {a.reps} -o csv {dev}")
    out, err, rc = p.device.shell(cmd, timeout=900)
    if rc != 0:
        print(f"    ngl={ngl} t={t}: failed (rc {rc}): {(err or out).strip()[-200:]}")
        return None
    lines = out.splitlines()
    start = next((i for i, l in enumerate(lines) if "avg_ts" in l), None)
    if start is None:
        print(f"    ngl={ngl} t={t}: no CSV in the output")
        return None
    res = {}
    for row in csv.DictReader(io.StringIO("\n".join(lines[start:]))):
        phase = "prefill" if int(row.get("n_prompt") or 0) > 0 else "decode"
        res[phase] = float(row["avg_ts"])
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--engine", choices=sorted(ENGINE), required=True)
    ap.add_argument("--ngl", default="99", help="layers on the accelerator, e.g. 0,4,8,99")
    ap.add_argument("--threads", default="6", help="CPU threads, e.g. 1,2,4,6,8")
    ap.add_argument("-p", type=int, default=128, help="prompt tokens (prefill)")
    ap.add_argument("-n", type=int, default=64, help="generated tokens (decode)")
    ap.add_argument("--reps", type=int, default=3, help="llama-bench -r inside one call")
    ap.add_argument("--rounds", type=int, default=3, help="times every setting is run")
    ap.add_argument("--cool", type=float, default=65.0, help="wait until below this (C)")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--poll", default="on",
                    help="NPU only: GGML_HEXAGON_OPPOLL on, off, or on,off to compare")
    a = ap.parse_args()

    ngls = [0] if a.engine == "cpu" else ints(a.ngl)
    polls = [x.strip() for x in a.poll.split(",")] if a.engine == "npu" else ["on"]
    if any(x not in ("on", "off") for x in polls):
        raise SystemExit("--poll takes on, off, or on,off")
    configs = list(itertools.product(ngls, ints(a.threads), polls))
    p = Profiler()
    rng = random.Random(a.seed)
    got: dict = {c: [] for c in configs}
    temps: dict = {c: [] for c in configs}
    print(f"{a.engine}: {len(configs)} settings x {a.rounds} rounds, -p {a.p} -n {a.n}, "
          f"cool below {a.cool:.0f} C before each\n")
    for r in range(a.rounds):
        order = configs[:]
        rng.shuffle(order)
        print(f"round {r + 1}/{a.rounds}: order "
              f"{['ngl=%d t=%d poll=%s' % c for c in order]}")
        for c in order:
            p.cool_down(below_c=a.cool)
            res = run_one(p, a, *c)
            hot = p._thermal.read() if p.thermal else {}
            peak = max(hot.values()) if hot else float("nan")
            if res:
                got[c].append(res)
                temps[c].append(peak)
                print(f"    ngl={c[0]:>3} t={c[1]} poll={c[2]:3}  prefill {res.get('prefill', 0):8.1f}  "
                      f"decode {res.get('decode', 0):6.1f} tokens/s   (board {peak:.0f} C after)")

    print(f"\nSummary: median tokens/s over {a.rounds} rounds [min - max]\n")
    print(f"  {'ngl':>4} {'thr':>4} {'poll':>4}   {'prefill':>22}   {'decode':>18}   {'hottest':>7}")
    for c in configs:
        rows = got[c]
        if not rows:
            print(f"  {c[0]:>4} {c[1]:>4} {c[2]:>4}   no valid runs")
            continue
        cell = []
        for k, w in (("prefill", 8), ("decode", 6)):
            v = [x[k] for x in rows if k in x]
            cell.append(f"{statistics.median(v):{w}.1f} [{min(v):.1f}-{max(v):.1f}]" if v else "-")
        print(f"  {c[0]:>4} {c[1]:>4} {c[2]:>4}   {cell[0]:>22}   {cell[1]:>18}   "
              f"{max(temps[c]):5.0f} C")
    print(f"\n  waited {getattr(p, 'cooled_s', 0):.0f} s in total for the board to cool")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
