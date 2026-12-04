"""replicate.py - whole images on two engines at once, and two stages on one engine.

  A. REPLICATE. Run WHOLE images on two engines at the same time: image A on the
     NPU, image B on the GPU. Each engine's per-inference time is measured while
     the other is busy, and turned into images per hour for the pair.

  B. THE TRAP. Put the UNet and the VAE decoder on the NPU at the same time, so
     they share one engine, and compare with a control pair on two different
     engines (UNet on the NPU, VAE on the GPU).

Method, part A: the same subtraction profiler.time_model uses (one dispatch of
reps+1 inferences minus one of 1, divided by reps, which removes graph
preparation), with both engines dispatched TOGETHER. Each engine gets its own
reps so the two long runs last about as long: the subtraction is only fair when
both jobs overlap the same way in the long run and in the short one.

Method, part B: two jobs of MATCHED length, timed alone and then together, with
staggered starts so their compute phases line up. If the engine runs both side
by side, together takes about as long as the longer one; if they take turns, it
takes about the sum.

    python workloads/3_diffusion/replicate.py [--reps 10] [--steps 20] [--part all|replicate|trap]
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from profiler import Backend, Profiler, model  # noqa: E402

GPU, NPU = Backend.GPU, Backend.NPU
TE, UN, VAE = "sd_text_encoder", "sd_unet", "sd_vae_decoder"
NAME = {TE: "text encoder", UN: "UNet", VAE: "VAE decoder"}


# The GPU VAE takes seconds per call and overheats the GPU when run many times in
# a row; its graph preparation is short, so a few reps cancel it.
REPS = {(GPU, VAE): 3}


def together(p: Profiler, pairs, reps) -> dict:
    """Per-inference ms for each (engine, stage), all dispatched at once.

    `reps` is one number, or one per pair, so jobs of different speed can be
    given runs of about the same length.
    """
    reps = list(reps) if isinstance(reps, (list, tuple)) else [reps] * len(pairs)
    def go(ns):
        with ThreadPoolExecutor(max_workers=len(pairs)) as ex:
            return list(ex.map(lambda x: p.run(model(x[0][0], x[0][1], reps=x[1])),
                               zip(pairs, ns)))
    p.cool_down()
    longs = go([n + 1 for n in reps])
    p.cool_down()
    bases = go([1] * len(pairs))
    out = {}
    for (b, s), n, rl, rb in zip(pairs, reps, longs, bases):
        if rl.ok and rb.ok and rl.wall_us and rb.wall_us:
            ms = (rl.wall_us - rb.wall_us) / n / 1000.0
            out[(b, s)] = ms if ms > 0 else None
        else:
            out[(b, s)] = None
            err = (rl.error if not rl.ok else rb.error) or "no timing"
            print(f"    {b} {NAME[s]}: failed -- {str(err)[:120]}")
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=10,
                    help="inferences per timing (10 is the floor for the HTP)")
    ap.add_argument("--steps", type=int, default=20, help="UNet calls per image")
    ap.add_argument("--part", choices=("all", "replicate", "trap"), default="all")
    a = ap.parse_args(argv[1:])
    p = Profiler()

    print(f"\n=== solo, one stage on one engine at a time (reps={a.reps}) ===\n")
    solo = {}
    for s in (TE, UN, VAE):
        for b in (GPU, NPU):
            p.cool_down()
            r = p.time_model(b, s, reps=REPS.get((b, s), a.reps))
            solo[(b, s)] = r["per_inference_ms"] if r["ok"] else None
            v = solo[(b, s)]
            print(f"  {NAME[s]:13} {str(b):4} " + (f"{v:9.1f} ms" if v else "   failed"))

    def image_ms(b, unet_ms, vae_ms):
        parts = (solo[(b, TE)], unet_ms, vae_ms)
        return None if None in parts else parts[0] + a.steps * parts[1] + parts[2]

    if a.part in ("all", "replicate"):
        # ── A. replicate whole images on the NPU and the GPU at once ─────────────
        print("\n=== A. Replicate: whole images on the NPU and the GPU at once ===\n")
        print("  UNet on both engines together, then the VAE on both together")
        print("  (the text encoder is <1% of an image and stays solo).\n")
        cu = together(p, [(NPU, UN), (GPU, UN)], a.reps)
        cv = together(p, [(NPU, VAE), (GPU, VAE)], [a.reps, 2])
        rows = []
        for b in (NPU, GPU):
            su, sv, ju, jv = solo[(b, UN)], solo[(b, VAE)], cu[(b, UN)], cv[(b, VAE)]
            alone, both = image_ms(b, su, sv), image_ms(b, ju, jv)
            if su and ju:
                print(f"  {str(b):4} UNet {su:8.1f} ms alone, {ju:8.1f} ms together "
                      f"({ju/su:.2f}x)")
            if sv and jv:
                print(f"  {str(b):4} VAE  {sv:8.1f} ms alone, {jv:8.1f} ms together "
                      f"({jv/sv:.2f}x)")
            rows.append((b, alone, both))
        singles = [x[1] for x in rows if x[1]]
        boths = [x[2] for x in rows if x[2]]
        if singles and len(boths) == 2:
            best = min(singles)
            agg = sum(3600e3 / t for t in boths)          # images per hour
            print(f"\n  best single engine   {best/1000:6.2f} s/image  "
                  f"= {3600e3/best:5.0f} images/hour")
            for b, _, t in rows:
                print(f"  {str(b):4} in the pair     {t/1000:6.2f} s/image")
            print(f"  both engines         {agg:5.0f} images/hour   "
                  f"= {agg/(3600e3/best):.2f}x the best single engine")
        else:
            print("\n  could not complete part A")

    if a.part in ("all", "trap"):
        # ── B. the trap: UNet and VAE both on the NPU at once ────────────────────
        print("\n=== B. The trap: two stages on ONE engine at once ===\n")
        print("  Each job is graph preparation (on the host CPU) followed by inferences.")
        print("  The job with the shorter preparation starts later, by the difference,")
        print("  so the two compute phases line up.\n")
        def calls(b, s, secs=10.0):
            v = solo.get((b, s))
            return max(2, round(secs * 1000 / v)) if v else None

        def wall(b, s, n):
            p.cool_down()
            r = p.run(model(b, s, reps=n))
            return r.wall_us / 1e6 if r.ok and r.wall_us else None

        def staggered(pair, ns, delays):
            """Run both, the second `delays[i]` s late; return the makespan (s)."""
            t0 = time.monotonic()
            ends = [None, None]
            def go(i):
                time.sleep(delays[i])
                start = time.monotonic() - t0
                r = p.run(model(pair[i][0], pair[i][1], reps=ns[i]))
                # start + the dispatch itself: p.run's thermal read afterwards and
                # any wait for the other thread are not part of this job.
                if r.ok and r.wall_us:
                    ends[i] = start + r.wall_us / 1e6
            p.cool_down()
            th = [threading.Thread(target=go, args=(i,)) for i in (0, 1)]
            for t in th: t.start()
            for t in th: t.join()
            return None if None in ends else max(ends)

        fracs = {}
        for label, pair in (("trap: UNet + VAE both on npu", [(NPU, UN), (NPU, VAE)]),
                            ("control: UNet on npu, VAE on gpu", [(NPU, UN), (GPU, VAE)])):
            ns = [calls(b, s) for b, s in pair]
            if None in ns:
                print(f"  {label}: solo times missing, skipped")
                continue
            one = [wall(b, s, 1) for b, s in pair]                  # preparation + 1 call
            alone = [wall(b, s, n) for (b, s), n in zip(pair, ns)]
            if None in one or None in alone:
                print(f"  {label}: a run failed, skipped")
                continue
            # Take that one call back out: left in, it starts the faster-preparing job
            # one call too early, onto the other job's preparation instead of its
            # compute.
            prep = [max(0.0, w - solo[(b, s)] / 1000) for w, (b, s) in zip(one, pair)]
            comp = [max(0.1, w - q) for w, q in zip(alone, prep)]   # compute phase
            lead = max(prep)
            delays = [lead - q for q in prep]                       # line the computes up
            both = staggered(pair, ns, delays)
            if both is None:
                print(f"  {label}: the paired run failed, skipped")
                continue
            side = lead + max(comp)                                 # computes overlap fully
            turns = lead + comp[0] + comp[1]                        # computes back to back
            # Not clamped: below 0 means faster than the model of full overlap,
            # above 1 means slower than taking turns -- something besides sharing
            # the engine added time (heat throttling, the host CPU busy preparing).
            frac = (both - side) / min(comp)
            fracs[label] = frac
            (b1, s1), (b2, s2) = pair
            print(f"  {label}")
            print(f"    preparation {prep[0]:4.1f} s / {prep[1]:4.1f} s, compute"
                  f" {comp[0]:4.1f} s ({NAME[s1]} on {b1} x{ns[0]}) / {comp[1]:4.1f} s"
                  f" ({NAME[s2]} on {b2} x{ns[1]})")
            print(f"    together {both:5.1f} s   (side by side ~{side:.1f} s, taking turns"
                  f" ~{turns:.1f} s)  ->  {frac:.0%} of the shorter compute added on top"
                  + ("   [MORE than taking turns]" if frac > 1.05 else "") + "\n")
        if len(fracs) == 2:
            t, c = fracs.values()
            print(f"  trap: {t:.0%} of the shorter compute added; control: {c:.0%}.")
    if getattr(p, "cooled_s", 0):
        print(f"\n  (waited {p.cooled_s:.0f} s in total for the board to cool)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
