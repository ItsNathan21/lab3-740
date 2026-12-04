#!/usr/bin/env bash
# Cross-compile the camera pipeline's CPU stage (decode + NMS) for arm64-android.
# Source: workloads/5_camera/box_filter/. Easiest from inside the lab3 container,
# which builds AND pushes it:
#
#   python scripts/new_kernel.py yolox_post --push
#
# It lands in /data/local/tmp/profiler-kernels/custom/, so it runs as
#   custom(Backend.CPU, "yolox_post", frames=60, iterations=5)
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! command -v android-clang >/dev/null 2>&1; then
    echo "ERROR: android-clang not on PATH. Run from inside the lab3 container." >&2
    exit 1
fi

android-clang -std=c11 -O3 -Wall -o "$DIR/yolox_post" "$DIR/yolox_post.c" -lm
echo "Built: $DIR/yolox_post"
