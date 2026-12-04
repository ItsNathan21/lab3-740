"""chat.py - talk to the Llama 3.2 1B chatbot running on your board.

    python workloads/4_llm_chatbot/chat.py                  # on the NPU
    python workloads/4_llm_chatbot/chat.py --engine gpu
    python workloads/4_llm_chatbot/chat.py --engine cpu --threads 4

Type /exit (or press Ctrl+C) to quit; a plain "exit" is sent to the model as a
message. Keep chats short: the board heats up quickly, and the speeds llama.cpp
prints after each answer are not measurements -- use bench.py for those.

Runs on your machine (with adb on PATH) or in the lab3 container.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys

LLAMA = "/data/local/tmp/llama.cpp"
MODEL = "/data/local/tmp/gguf/Llama-3.2-1B-Instruct-Q4_0.gguf"
LIBS = "LD_LIBRARY_PATH=./lib ADSP_LIBRARY_PATH=./lib CDSP_LIBRARY_PATH=./lib"
ENGINE = {   # same settings as bench.py
    "npu": ("GGML_HEXAGON_DEVICES=HTP0 GGML_HEXAGON_OPPOLL=1", "--device HTP0"),
    "gpu": ("", "--device GPUOpenCL"),
    "cpu": ("", "--device none"),
}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--engine", choices=sorted(ENGINE), default="npu")
    ap.add_argument("--ngl", type=int, default=99,
                    help="layers on the accelerator, counted from the end (ignored on cpu)")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads (-t)")
    a = ap.parse_args(argv[1:])
    adb = shutil.which("adb")
    if not adb:
        sys.exit("adb is not on PATH (on your machine: run the .toolchain activate line from Lab 3)")
    env, dev = ENGINE[a.engine]
    extra = (f" -ngl {a.ngl}" if a.engine != "cpu" else "") + \
            (f" -t {a.threads}" if a.threads else "")
    cmd = f"cd {LLAMA} && {LIBS} {env} ./bin/llama-cli -m {MODEL} {dev}{extra}"
    return subprocess.call([adb, "shell", "-t", cmd])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
