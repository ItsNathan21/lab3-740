#!/usr/bin/env python3
"""lab4_setup.py - install your Lab 4 workload on your board. Run it once.

Lab 4 builds on your Lab 3 setup: the same container, the same SDKs, the same
board. Nothing from Lab 3 is reinstalled. Download the zip of the workload you
study, copy it into the container, then inside the lab3 container:

    python scripts/lab4_setup.py --bundle /tmp/lab4_camera.zip

    lab4_cnn.zip        Workload 2: CNN case study
    lab4_diffusion.zip  Workload 3: diffusion pipeline
    lab4_llm.zip        Workload 4: LLM chatbot
    lab4_camera.zip     Workload 5: real-time camera pipeline
    (Workload 1, the operator DAG, needs no zip: it runs your Lab 3 kernels.)

(get the zip into the container first, from your own machine:
    docker cp lab4_camera.zip lab3:/tmp/lab4_camera.zip )

What it does, in order:

  1. checks the board is connected and was set up in Lab 3
  2. copies every file in the zip(s) to /data/local/tmp on the board, checking each
     one's SHA-256 (files already there are skipped, so re-running after an
     interruption only sends what is missing)
  3. copies Qualcomm's runtime (qnn-net-run and the libQnn* libraries) from YOUR
     QAIRT SDK into each model folder -- it cannot be redistributed, which is why
     it is not in the zip
  4. for the camera pipeline, builds its box filter and pushes it
  5. runs each installed workload once, briefly, and prints a PASS/FAIL table

    python scripts/lab4_setup.py --bundle /tmp/lab4_cnn.zip /tmp/lab4_llm.zip  # several
    python scripts/lab4_setup.py --check                  # step 5 only, for what is installed
    python scripts/lab4_setup.py --runtime-to mymodel     # Part 2: Qualcomm's runtime into
                                                          # /data/local/tmp/mymodel

It is safe to re-run at any time.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
BOARD = "/data/local/tmp"
MODEL_DIRS = ("mnv2", "nlp", "sd15", "cam")       # folders that run qnn-net-run
ARCH = "v81"                                        # Hexagon of the SM8850 (HDK8850)
RUNTIME = [                                         # (path in the QAIRT SDK, name on board)
    ("bin/aarch64-android/qnn-net-run", "qnn-net-run"),
    ("lib/aarch64-android/libQnnCpu.so", "libQnnCpu.so"),
    ("lib/aarch64-android/libQnnGpu.so", "libQnnGpu.so"),
    ("lib/aarch64-android/libQnnHtp.so", "libQnnHtp.so"),
    ("lib/aarch64-android/libQnnHtpPrepare.so", "libQnnHtpPrepare.so"),
    (f"lib/aarch64-android/libQnnHtp{ARCH.upper()}Stub.so", f"libQnnHtp{ARCH.upper()}Stub.so"),
    ("lib/aarch64-android/libQnnSystem.so", "libQnnSystem.so"),
    (f"lib/hexagon-{ARCH}/unsigned/libQnnHtp{ARCH.upper()}Skel.so",
     f"libQnnHtp{ARCH.upper()}Skel.so"),
]


class Fail(Exception):
    """Setup cannot continue; the message says what to do."""


def say(msg: str = "") -> None:
    print(msg, flush=True)


def adb(*args: str, timeout: int = 1800) -> subprocess.CompletedProcess:
    exe = shutil.which("adb")
    if not exe:
        raise Fail("adb is not on PATH. Run this inside the lab3 container "
                   "(python scripts/lab3.py), where Lab 3 set it up.")
    return subprocess.run([exe, *args], capture_output=True, text=True, timeout=timeout)


def sh(cmd: str, timeout: int = 600) -> tuple[str, int]:
    r = adb("shell", cmd, timeout=timeout)
    return (r.stdout + r.stderr).strip(), r.returncode


def remote_sha(path: str) -> str | None:
    out, rc = sh(f"sha256sum {path} 2>/dev/null")
    return out.split()[0] if rc == 0 and out else None


def push(local: pathlib.Path, remote: str) -> None:
    r = adb("push", str(local), remote, timeout=3600)
    if r.returncode != 0:
        raise Fail(f"adb push failed for {remote}: {(r.stderr or r.stdout).strip()[-300:]}")


# ── 1. board ───────────────────────────────────────────────────────────────────

def check_board() -> None:
    state = adb("get-state").stdout.strip()
    if state != "device":
        raise Fail("no board on adb. Check the USB-C data cable and that the board is "
                   "on, then run `adb devices` (it should say `device`).")
    out, rc = sh(f"ls {BOARD}/profiler-kernels")
    if rc != 0:
        raise Fail("this board has no Lab 3 kernels. Lab 4 builds on Lab 3: provision "
                   "it first with scripts/provision_device.py, as in Lab 3.")
    say("  board connected, Lab 3 setup found")


# ── 2. workload files ──────────────────────────────────────────────────────────

def open_bundle(spec: str, scratch: pathlib.Path) -> zipfile.ZipFile:
    if spec.startswith(("http://", "https://")):
        dest = scratch / pathlib.PurePosixPath(spec.split("?")[0]).name
        say(f"  downloading {spec}")
        with urllib.request.urlopen(spec) as r, open(dest, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 22)
        spec = str(dest)
    p = pathlib.Path(spec).expanduser()
    if not p.is_file():
        raise Fail(f"bundle not found: {p}\n  Copy it into the container first, from "
                   f"your own machine, e.g.:\n    docker cp lab4_camera.zip lab3:/tmp/")
    try:
        z = zipfile.ZipFile(p)
        z.getinfo("MANIFEST.json")
    except (zipfile.BadZipFile, KeyError):
        raise Fail(f"{p} is not a complete Lab 4 zip (bad zip or no MANIFEST.json). "
                   f"Download it again.")
    return z


def install_files(z: zipfile.ZipFile, only: set[str] | None, force: bool) -> set[str]:
    """Push the zip's files; return the board folders it holds."""
    manifest = json.loads(z.read("MANIFEST.json"))
    say(f"  {manifest.get('bundle', '?')}: {manifest.get('workload', '')}")
    files = [f for f in manifest["files"]
             if only is None or f["path"].split("/", 1)[0] in only]
    total = sum(f["size"] for f in files)
    say(f"  {len(files)} files, {total / 1e9:.2f} GB")
    sent = skipped = 0
    with tempfile.TemporaryDirectory() as t:
        for f in files:
            remote = f"{BOARD}/{f['path']}"
            if not force and remote_sha(remote) == f["sha256"]:
                skipped += 1
                continue
            sh(f"mkdir -p {os.path.dirname(remote)}")
            local = pathlib.Path(t) / pathlib.Path(f["path"]).name
            with z.open(f["path"]) as src, open(local, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 22)
            say(f"    {f['path']:45} {f['size'] / 1e6:9.1f} MB")
            push(local, remote)
            local.unlink()
            if remote_sha(remote) != f["sha256"]:
                raise Fail(f"{remote} arrived corrupted (SHA-256 mismatch). Re-run this "
                           f"script; if it happens again, try another USB port or cable.")
            sent += 1
    say(f"  sent {sent}, already on the board {skipped}")
    folders = {f["path"].split("/", 1)[0] for f in files}
    if "llama.cpp" in folders:
        sh(f"chmod 755 {BOARD}/llama.cpp/bin/*")
    return folders


# ── 3. Qualcomm runtime ────────────────────────────────────────────────────────

def find_qairt(given: str | None) -> pathlib.Path:
    cands = [given] if given else []
    cands += [os.environ.get("QNN_SDK_ROOT", "")]
    cands += sorted(glob.glob("/opt/qcom/aistack/qairt/*"), reverse=True)
    for c in cands:
        if c and (pathlib.Path(c) / RUNTIME[0][0]).is_file():
            return pathlib.Path(c)
    raise Fail("Qualcomm's QAIRT SDK was not found (looked in $QNN_SDK_ROOT and "
               "/opt/qcom/aistack/qairt/*). You installed it in Lab 3; pass its folder "
               "with --qairt-root, e.g. --qairt-root /opt/qcom/aistack/qairt/2.40.0.251030")


def install_runtime(qairt: pathlib.Path, dirs: list[str], force: bool) -> None:
    say(f"  from {qairt}")
    for rel, name in RUNTIME:
        src = qairt / rel
        if not src.is_file():
            raise Fail(f"{src} is missing from your QAIRT SDK. Is it version 2.40, the "
                       f"one Lab 3 used?")
        want = hashlib.sha256(src.read_bytes()).hexdigest()
        first = f"{BOARD}/{dirs[0]}/{name}"
        if force or remote_sha(first) != want:
            sh(f"mkdir -p {BOARD}/{dirs[0]}")
            push(src, first)
            if remote_sha(first) != want:
                raise Fail(f"{first} arrived corrupted; re-run this script.")
        for d in dirs[1:]:                      # copy on the board: no second USB trip
            other = f"{BOARD}/{d}/{name}"
            if force or remote_sha(other) != want:
                sh(f"mkdir -p {BOARD}/{d} && cp {first} {other}")
        say(f"    {name}")
    for d in dirs:
        sh(f"chmod 755 {BOARD}/{d}/qnn-net-run")


# ── 4. box filter ──────────────────────────────────────────────────────────────

def install_box_filter() -> None:
    r = subprocess.run([sys.executable, str(ROOT / "scripts/new_kernel.py"), "yolox_post",
                        "--push"], capture_output=True, text=True, cwd=ROOT)
    if r.returncode != 0 or "pushed to" not in r.stdout:
        raise Fail("building the box filter failed:\n" + (r.stdout + r.stderr)[-800:])
    say("  built and pushed profiler-kernels/custom/yolox_post")


# ── 5. check ───────────────────────────────────────────────────────────────────

def installed() -> set[str]:
    """Which Lab 4 board folders exist right now."""
    out, _ = sh(f"ls {BOARD}")
    return {d for d in out.split() if d in (*MODEL_DIRS, "llama.cpp", "gguf")}


def check_all() -> bool:
    sys.path.insert(0, str(ROOT))
    from profiler import Backend, Profiler, custom, model   # noqa: E402
    have = installed()
    if not have:
        say("  no Lab 4 workload is installed yet (nothing to check). Workload 1, the "
            "operator DAG,\n  needs no install: python scripts/verify_board.py checks "
            "its kernels.")
        return True
    p = Profiler()
    E = {"cpu": Backend.CPU, "gpu": Backend.GPU, "npu": Backend.NPU}
    rows: list[tuple[str, bool, str]] = []

    def run_model(name: str, eng: str) -> None:
        p.cool_down(below_c=85.0, max_s=90.0)
        r = p.run(model(E[eng], name, reps=1))
        rows.append((f"{name} on {eng}", r.ok, "" if r.ok else str(r.error)[:90]))
        say(f"    {rows[-1][0]:34} {'PASS' if r.ok else 'FAIL'}")

    # One model per folder per engine family; the slow CPU runs of the UNet and
    # the VAE are left out on purpose (tens of seconds each, and hot).
    plan = {"mnv2": (("mobilenetv2", "cpu"), ("mnv2_s2", "npu")),
            "nlp": (("minilm", "npu"), ("distilgpt2", "gpu")),
            "sd15": (("sd_text_encoder", "gpu"), ("sd_unet", "npu"),
                     ("sd_vae_decoder", "npu")),
            "cam": (("cam_pre", "cpu"), ("cam_det", "npu"), ("cam_frame", "gpu"))}
    for folder, checks in plan.items():
        if folder in have:
            for name, eng in checks:
                run_model(name, eng)

    if "cam" in have:
        r = p.run(custom(Backend.CPU, "yolox_post", input=f"{BOARD}/cam/det_out_clip.raw",
                         frames=60, iterations=1))
        boxes = r.fields.get("boxes_mean") if r.ok else None
        ok = bool(r.ok and isinstance(boxes, float) and abs(boxes - 3.983) < 0.05)
        rows.append(("box filter (yolox_post)", ok,
                     "" if ok else (str(r.error)[:90] if not r.ok else
                                    f"boxes per frame {boxes}, expected 3.983")))
        say(f"    {rows[-1][0]:34} {'PASS' if ok else 'FAIL'}")

    if {"llama.cpp", "gguf"} <= have:
        for eng, env, dev in (("cpu", "", "--device none"),
                              ("npu", "GGML_HEXAGON_DEVICES=HTP0", "--device HTP0"),
                              ("gpu", "", "--device GPUOpenCL")):
            p.cool_down(below_c=85.0, max_s=90.0)
            out, err, rc = p.device.shell(
                f"cd {BOARD}/llama.cpp && LD_LIBRARY_PATH=./lib ADSP_LIBRARY_PATH=./lib "
                f"CDSP_LIBRARY_PATH=./lib {env} ./bin/llama-bench -m {BOARD}/gguf/"
                f"Llama-3.2-1B-Instruct-Q4_0.gguf -p 16 -n 8 -r 1 -o csv {dev}", timeout=300)
            ok = rc == 0 and "avg_ts" in out
            rows.append((f"llama.cpp on {eng}", ok, "" if ok else (err or out).strip()[-90:]))
            say(f"    {rows[-1][0]:34} {'PASS' if ok else 'FAIL'}")

    bad = [r for r in rows if not r[1]]
    say(f"\n  {len(rows) - len(bad)}/{len(rows)} passed")
    for name, _, why in bad:
        say(f"    FAIL {name}: {why}")
    if bad:
        say("\n  Re-run this script first (it only re-sends what is missing or damaged).\n"
            "  If a check still fails, run python scripts/verify_board.py and send both\n"
            "  outputs to a TA.")
    return not bad


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", nargs="+", default=None,
                    help="one or more workload zips (paths inside the container, or URLs)")
    ap.add_argument("--qairt-root", default=None,
                    help="your QAIRT SDK (default: $QNN_SDK_ROOT or /opt/qcom/aistack/qairt/*)")
    ap.add_argument("--only", nargs="+", default=None,
                    help="only these board folders from the zip(s), e.g. mnv2")
    ap.add_argument("--runtime-to", nargs="+", default=None, metavar="FOLDER",
                    help="copy Qualcomm's runtime into /data/local/tmp/FOLDER (Part 2)")
    ap.add_argument("--force", action="store_true", help="re-send files even if present")
    ap.add_argument("--skip-check", action="store_true", help="install, but do not test")
    ap.add_argument("--check", action="store_true", help="only test what is installed")
    a = ap.parse_args(argv[1:])

    try:
        say("\n1. Board")
        check_board()
        if a.runtime_to:
            bad = [d for d in a.runtime_to if "/" in d or d in ("", ".", "..")]
            if bad:
                raise Fail(f"--runtime-to takes folder names under {BOARD}, not paths: {bad}")
            say("\n3. Qualcomm runtime")
            install_runtime(find_qairt(a.qairt_root), a.runtime_to, a.force)
            say(f"\nDone: qnn-net-run and the QNN libraries are in "
                f"{', '.join(BOARD + '/' + d for d in a.runtime_to)}")
            return 0
        if not a.check:
            if not a.bundle:
                raise Fail("pass --bundle <your workload's zip>, e.g. --bundle "
                           "/tmp/lab4_camera.zip (or --check to test what is installed)")
            only = set(a.only) if a.only else None
            got: set[str] = set()
            with tempfile.TemporaryDirectory() as t:
                say("\n2. Workload files")
                for spec in a.bundle:
                    with open_bundle(spec, pathlib.Path(t)) as z:
                        got |= install_files(z, only, a.force)
            dirs = [d for d in MODEL_DIRS if d in got]
            if dirs:
                say("\n3. Qualcomm runtime")
                install_runtime(find_qairt(a.qairt_root), dirs, a.force)
            if "cam" in got:
                say("\n4. Camera box filter")
                install_box_filter()
        if a.skip_check and not a.check:
            say("\nInstalled. Test it with: python scripts/lab4_setup.py --check")
            return 0
        say("\n5. Check: each installed workload, once")
        return 0 if check_all() else 1
    except Fail as e:
        say(f"\nSTOPPED: {e}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
