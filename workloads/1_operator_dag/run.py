"""Workload 1: operator DAG - one transformer block, placed step by step on four engines.

A transformer block expressed as a dependency graph. Every node can run on any
of the four engines, so the only thing that changes between runs is WHERE each
stage executes.

    python workloads/1_operator_dag/run.py
    python workloads/1_operator_dag/run.py --mappings spread hexagon-trap
    python workloads/1_operator_dag/run.py --n 1024 --vec 4194304
    python workloads/1_operator_dag/run.py --hexagon separate

Placements live in MAPPINGS below; add your own and pass its name to --mappings.

Two properties of `run_dag` that shape the result:

  * It runs **level by level**: every task in a level finishes before the next
    level starts. So the makespan you measure is what a simple scheduler
    achieves, and beating it is the scheduling exercise.
  * Each node is an **independent dispatch**. The graph expresses dependency and
    placement, which is what you are varying here -- so the makespan reflects
    engine choice alone, with no data movement mixed in.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from profiler import Backend, Profiler, matmul, reduction, saxpy  # noqa: E402

CPU, GPU, DSP, NPU = Backend.CPU, Backend.GPU, Backend.DSP, Backend.NPU

N = 512               # projection width
VEC = 1 << 20         # elements for the memory-bound stages


# One transformer block. `kind` picks the kernel; the mapping picks the engine.
#   norm -> reduction   (layernorm needs a mean: many-to-one, memory-bound)
#   proj -> matmul      (the projections and the feedforward)
#   add  -> saxpy       (residual add: memory-bound)
GRAPH = [
    # name       kind    depends on
    ("norm1",   "norm",  []),
    ("q",       "proj",  ["norm1"]),        # -+
    ("k",       "proj",  ["norm1"]),        #  + independent: the parallel level
    ("v",       "proj",  ["norm1"]),        # -+
    ("attn",    "proj",  ["q", "k", "v"]),
    ("out",     "proj",  ["attn"]),
    ("resid1",  "add",   ["out"]),
    ("norm2",   "norm",  ["resid1"]),
    ("ffn1",    "proj",  ["norm2"]),
    ("ffn2",    "proj",  ["ffn1"]),
    ("resid2",  "add",   ["ffn2"]),
]

# Placements to compare. Every stage of the block, assigned to an engine.
# This dict is the whole exercise: change it and the makespan changes.
MAPPINGS: dict[str, dict[str, Backend]] = {
    "all-CPU": {n: CPU for n, _, _ in GRAPH},

    # Memory-bound stages on the CPU (it owns bandwidth), the projections
    # spread over three engines so the q/k/v level actually overlaps.
    "spread": {
        "norm1": CPU, "q": NPU, "k": GPU, "v": CPU, "attn": NPU,
        "out": NPU, "resid1": CPU, "norm2": CPU, "ffn1": NPU,
        "ffn2": NPU, "resid2": CPU,
    },

    # Same idea, but q/k/v go to NPU + DSP + NPU: three engines in the graph,
    # two of them on the same Hexagon processor.
    "hexagon-trap": {
        "norm1": CPU, "q": NPU, "k": DSP, "v": NPU, "attn": NPU,
        "out": NPU, "resid1": CPU, "norm2": CPU, "ffn1": NPU,
        "ffn2": NPU, "resid2": CPU,
    },
}


def build(mapping: dict[str, Backend], n: int = N, vec: int = VEC) -> list:
    tasks = []
    for name, kind, deps in GRAPH:
        b = mapping[name]
        if kind == "proj":
            t = matmul(b, size=n)
        elif kind == "norm":
            t = reduction(b, size=vec)
        else:
            t = saxpy(b, size=vec)
        t.name, t.depends_on = name, list(deps)
        tasks.append(t)
    return tasks


# How the critical-path model below treats the Hexagon. "shared": NPU and DSP
# are ONE resource, so a DSP node and an NPU node never overlap. "separate":
# two independent resources. Both are modelling choices -- the NPU and the DSP
# are one processor (see hexagon_share.py for how they behave when both run).
HEXAGON = "shared"


def resource_of(b: Backend) -> str:
    """Which resource a backend occupies in the critical-path model."""
    if HEXAGON == "shared" and b in (Backend.NPU, Backend.DSP):
        return "hexagon"
    return str(b)


def schedule(mapping: dict[str, Backend], compute: dict[str, float]) -> float:
    """Makespan under dependencies AND finite engines.

    List-schedule in topological order: a node starts when its dependencies
    have finished and its engine is free. Treating each engine as one resource
    is a simplification for the CPU, which has eight cores and could in
    principle host two stages at once -- pin them if you want to model that.
    """
    deps = {n: d for n, _, d in GRAPH}
    finish: dict[str, float] = {}
    free: dict[str, float] = {}
    for n, _, _ in GRAPH:
        res = resource_of(mapping[n])
        ready = max([finish[d] for d in deps[n]], default=0.0)
        start = max(ready, free.get(res, 0.0))
        finish[n] = start + compute[n]
        free[res] = finish[n]
    return max(finish.values())


def main(argv: list[str] | None = None) -> int:
    global HEXAGON
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mappings", nargs="+", default=list(MAPPINGS),
                    help=f"which placements to run (default: all of {list(MAPPINGS)})")
    ap.add_argument("--n", type=int, default=N, help="matmul size for the projections")
    ap.add_argument("--vec", type=int, default=VEC,
                    help="vector length for the norm (reduction) and residual (saxpy) steps")
    ap.add_argument("--hexagon", choices=("shared", "separate"), default=HEXAGON,
                    help="model the NPU and DSP as one resource or two")
    a = ap.parse_args(argv)
    HEXAGON = a.hexagon
    unknown = [m for m in a.mappings if m not in MAPPINGS]
    if unknown:
        raise SystemExit(f"unknown mapping(s) {unknown}; known: {list(MAPPINGS)}")

    p = Profiler()
    print(f"Transformer block as a DAG: {len(GRAPH)} nodes, "
          f"matmul N={a.n}, vectors {a.vec//1024}Ki, Hexagon modelled as {a.hexagon}\n")

    out = {}
    for label in a.mappings:
        mapping = MAPPINGS[label]
        p.cool_down()               # silent; outside the stopwatch
        t0 = time.monotonic()
        res = p.run_dag(build(mapping, a.n, a.vec))
        makespan = time.monotonic() - t0
        failed = [n for n, r in res.items() if not r.ok]
        if failed:
            print(f"  {label:14} FAILED: {failed[:3]}")
            for n in failed[:1]:
                print(f"      {res[n].error}")
            continue

        # Per dispatch, not the total: CPU kernels repeat inside one dispatch
        # (matmul 10x, saxpy/reduction 200x) and report the sum, while the
        # accelerators report one run. Using the total charged the CPU 10-200x.
        compute = {n: (r.compute_us_per_iter or 0) / 1e6 for n, r in res.items()}
        sched = schedule(mapping, compute)
        out[label] = (makespan, sched)
        print(f"  {label:14} makespan {makespan:6.2f} s   "
              f"engine-limited critical path {sched*1e3:7.1f} ms")

    if len(out) > 1:
        base = next(iter(out))
        print(f"\n  relative to {base}:")
        for label, (mk, sched) in out.items():
            if label == base:
                continue
            print(f"    {label:14} makespan {out[base][0] / mk:5.2f}x   "
                  f"critical path {out[base][1] / sched:5.2f}x   (>1 = faster)")

    print("""
The two columns:

MAKESPAN is wall clock for the whole graph, as run by run_dag. It includes the
adb round trip and program launch of every dispatch.

The ENGINE-LIMITED CRITICAL PATH is a model: each node's measured compute time,
list-scheduled under the graph's dependencies with each engine running one node
at a time (--hexagon decides whether the NPU and DSP count as one engine).

run_dag is level-synchronous: a node waits for its whole level, not just its
own dependencies. No tensors move between nodes: each dispatch generates its
own inputs.""")
    return 0 if out else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
