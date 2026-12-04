"""hexagon_share.py - the NPU and the DSP are one Hexagon processor: what happens when both run?

Each test starts a background job on one engine, gives it a head start, then
runs a short foreground job on another engine and records its per-call time and
how long it took end to end:

    foreground NPU matmul:  alone | CPU busy (control) | DSP busy | DSP busy, 2x longer
    foreground DSP matmul:  alone | CPU busy (control) | NPU busy

The CPU-busy rows are the control: a busy peer that does not share the Hexagon.
The two DSP lengths show whether the NPU's end time follows the DSP's. "end gap"
is the foreground job's end minus the background job's end.

    python workloads/1_operator_dag/hexagon_share.py [--trials 3] [--rest 30]
"""

from __future__ import annotations

import argparse
import pathlib
import statistics
import sys
import threading
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from profiler import Backend, Profiler, matmul  # noqa: E402

N = 512
LEAD_S = 1.5            # background head start (covers adb + NPU graph prep)

FG_NPU_REPS = 10000     # ~1.3 s of graphExecute alone
FG_DSP_ITERS = 150      # ~1-1.6 s alone
BG_NPU_REPS = 40000     # ~5 s; kept short because a full-duty NPU heats the board
BG_DSP_ITERS = 900      # ~6-9 s
BG_DSP_LONG = 1800      # ~12-18 s: the "2x longer" background
BG_CPU_ITERS = 700      # ~7-10 s on one Gold core (core 0, away from the
                        # NPU/DSP host threads on cores 4-7)


def fg_npu(): return matmul(Backend.NPU, size=N, reps=FG_NPU_REPS)
def fg_dsp(): return matmul(Backend.DSP, size=N, iterations=FG_DSP_ITERS)
def bg_npu(): return matmul(Backend.NPU, size=N, reps=BG_NPU_REPS)
def bg_dsp(): return matmul(Backend.DSP, size=N, iterations=BG_DSP_ITERS)
def bg_dsp_long(): return matmul(Backend.DSP, size=N, iterations=BG_DSP_LONG)
def bg_cpu(): return matmul(Backend.CPU, size=N, iterations=BG_CPU_ITERS, core=0)


# Per-call time of the foreground job, in us.
def npu_us(r): return float(r.fields["execute_us_mean"])                 # mean graphExecute
def dsp_us(r): return float(r.fields["wall_us"]) / FG_DSP_ITERS          # client wall / calls


TESTS = [
    ("NPU", "alone",              fg_npu, None,        npu_us),
    ("NPU", "CPU busy (control)", fg_npu, bg_cpu,      npu_us),
    ("NPU", "DSP busy",           fg_npu, bg_dsp,      npu_us),
    ("NPU", "DSP busy, 2x longer", fg_npu, bg_dsp_long, npu_us),
    ("DSP", "alone",              fg_dsp, None,        dsp_us),
    ("DSP", "CPU busy (control)", fg_dsp, bg_cpu,      dsp_us),
    ("DSP", "NPU busy",           fg_dsp, bg_npu,      dsp_us),
]


def _timed(p, task, out, key):
    t0 = time.monotonic()
    r = p._run_one(task)
    # End = start + the adb round trip itself. _run_one also waits for the board
    # to cool after a hot run, and that wait must not count as the job running.
    shell_s = float(r.fields.get("host_wall_us", 0)) / 1e6 or (time.monotonic() - t0)
    out[key] = (r, t0, t0 + shell_s)


def measure(p, fg, bg):
    """Run fg while bg runs. Returns a dict, or a string saying what failed."""
    out: dict = {}
    th = None
    if bg is not None:
        th = threading.Thread(target=_timed, args=(p, bg, out, "bg"))
        th.start()
        time.sleep(LEAD_S)
    _timed(p, fg, out, "fg")
    if th is not None:
        th.join()
    r, f0, f1 = out["fg"]
    if not r.ok:
        return f"foreground failed: {r.error}"
    m = {"r": r, "span": f1 - f0, "gap": None}
    if bg is not None:
        rb, _, b1 = out["bg"]
        if not rb.ok:
            return f"background failed: {rb.error}"
        m["gap"] = f1 - b1          # > 0: foreground finished AFTER the background
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--rest", type=float, default=10.0,
                    help="seconds between tests, to keep the board cool")
    a = ap.parse_args()

    p = Profiler()
    print(f"matmul N={N}. {a.trials} trials x {len(TESTS)} tests, "
          f"about {a.trials * (len(TESTS) * a.rest + 70) / 60:.0f} min.\n")

    rows: dict = {(e, c): [] for e, c, *_ in TESTS}
    for t in range(a.trials):
        print(f"trial {t + 1}/{a.trials}")
        for eng, cond, fg, bg, metric in TESTS:
            p.cool_down()           # silent; before the test, never inside it
            m = measure(p, fg(), bg() if bg else None)
            if isinstance(m, str):
                print(f"  {eng} {cond:21} {m}")
            else:
                m["v"] = metric(m["r"])
                rows[(eng, cond)].append(m)
                gap = "" if m["gap"] is None else (
                    f"   finished {m['gap']:+5.1f} s vs background end")
                print(f"  {eng} {cond:21} {m['v']:10.1f} us/call   "
                      f"took {m['span']:5.1f} s{gap}")
            time.sleep(a.rest)

    med = statistics.median
    print("\nSummary (medians across trials)\n")
    print(f"  {'':25} {'us/call':>10} {'vs alone':>9} {'took':>7} {'end vs bg':>10}")
    for eng in ("NPU", "DSP"):
        alone = rows[(eng, "alone")]
        base = med(m["v"] for m in alone) if alone else None
        for e, c, *_ in TESTS:
            if e != eng:
                continue
            v = rows[(e, c)]
            if not v:
                print(f"  {e} {c:21} no valid runs")
                continue
            val = med(m["v"] for m in v)
            ratio = f"{val / base:8.2f}x" if base else "        -"
            gaps = [m["gap"] for m in v if m["gap"] is not None]
            gap = f"{med(gaps):+9.1f}s" if gaps else "         -"
            print(f"  {e} {c:21} {val:10.1f} {ratio} {med(m['span'] for m in v):6.1f}s {gap}")
        print()

    # NPU summary: per-call slowdown, and end times against the DSP's.
    a_, c_ = rows[("NPU", "alone")], rows[("NPU", "CPU busy (control)")]
    d1, d2 = rows[("NPU", "DSP busy")], rows[("NPU", "DSP busy, 2x longer")]
    if a_ and d1 and d2:
        s_alone = med(m["span"] for m in a_)
        s1, s2 = med(m["span"] for m in d1), med(m["span"] for m in d2)
        g1, g2 = med(m["gap"] for m in d1), med(m["gap"] for m in d2)
        ctrl = med(m["span"] for m in c_) if c_ else float("nan")
        print(f"  NPU took {s_alone:.1f} s alone, {ctrl:.1f} s with the CPU busy, "
              f"{s1:.1f} s / {s2:.1f} s with the DSP busy (short / 2x long).")
        v_alone = med(m["v"] for m in a_)
        v_ctrl = med(m["v"] for m in c_) / v_alone if c_ else float("nan")
        v_dsp = med(m["v"] for m in d1 + d2) / v_alone
        print(f"  NPU per call: {v_dsp:.2f}x slower with the DSP busy, "
              f"{v_ctrl:.2f}x with the CPU busy (control).")
        print(f"  NPU end minus DSP end: {g1:+.1f} s (short) / {g2:+.1f} s (2x long).\n")

    # DSP summary: against alone and against the control.
    a_, c_, n_ = (rows[("DSP", k)] for k in ("alone", "CPU busy (control)", "NPU busy"))
    if a_ and c_ and n_:
        al, ct, nb = (med(m["v"] for m in x) for x in (a_, c_, n_))
        print(f"  DSP per call: {al:.0f} us alone, {ct:.0f} us with the CPU busy, "
              f"{nb:.0f} us with the NPU busy ({nb / ct:.2f}x the control).")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
