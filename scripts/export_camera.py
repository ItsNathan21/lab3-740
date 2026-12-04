"""export_camera.py - build Workload 5's models and inputs (and the Part 2 template).

This is how Workload 5's networks were put on the board, and it is the worked
example for porting your own network in Part 2. It writes everything into
.models/camera/:

    yolox_nano.onnx     the detector, from the YOLOX release (Apache-2.0)
    dog.jpg             the still image the synthetic clip is cut from (YOLOX assets)
    cam_pre.onnx        stage 1: camera frame -> detector input (resize + letterbox)
    cam_frame.onnx      stage 1 + stage 2 fused into one graph (the "whole frame" model)
    det_out_frame0.raw  REFERENCE: the detector's output for frame 0, from ONNX Runtime
    reference.json      REFERENCE: detections per frame, to check stage 3 against
    device/             what gets pushed to /data/local/tmp/cam on the board:
        frame.raw         one camera frame, float32 [1,3,480,640], BGR, 0..255
        det_in.raw        that frame after stage 1, float32 [1,3,416,416]
        det_out_clip.raw  stage-2 output for EVERY frame of the clip, float32
                          [F,3549,85], read by the CPU box filter (stage 3)
        l_frame.txt, l_det.txt   input lists for qnn-net-run

    python scripts/export_camera.py                 # 60 frames
    python scripts/export_camera.py --frames 90

USING THIS AS A TEMPLATE (Part 2). main() is marked STEP 1 to STEP 4; your own
export script needs the same four steps:

  STEP 1  Get the network as ONNX, with FIXED input shapes. This script downloads
          a ready-made ONNX file and builds the resize stage by hand (build_pre).
          From PyTorch it is one call, with a dummy input of the exact shape and
          no dynamic_axes:
              torch.onnx.export(model.eval(), torch.zeros(1, 3, 224, 224),
                                "model.onnx", input_names=["x"],
                                output_names=["y"], opset_version=17)
          A converted model only accepts the shape it was exported with: export
          one model per input size or split point you want to test. To split a
          network, cut it with onnx.utils.extract_model (or merge two graphs
          with onnx.compose.merge_models, as build_frame does).

  STEP 2  Run the ONNX model on your laptop with ONNX Runtime, on the same input
          the board will get, and save the output. That is your reference: the
          board's output on every engine is compared against it.

  STEP 3  Write each input as raw float32 in the model's own layout (NCHW here),
          with array.astype(np.float32).tofile(...), and write the input list
          qnn-net-run reads: one line naming the file, or for several inputs
          "name1:=a.raw name2:=b.raw" using the model's input names.

          INPUTS MUST BE FLOAT. The converter replaces integer graph inputs with
          a constant, silently: the model then returns the same answer for every
          input. That is why the camera frame, naturally uint8, is staged as
          float32 here. Do integer steps (such as token embedding lookups) on
          your laptop and feed the network floats.

  STEP 4  Convert each ONNX file at fp32, in your container (the CPU engine
          refuses fp16 models, so do not pass --float_bitwidth 16), with one -d
          per input giving its name and shape. The converter needs a one-time
          setup in the container (see the handout, Part 2). This script prints
          the commands;
          for the camera they are, from .models/camera:

    source /opt/qcom/aistack/qairt/2.40.0.251030/bin/envsetup.sh
    qairt-converter --input_network cam_pre.onnx   -d frame 1,3,480,640  --output_path device/cam_pre.dlc
    qairt-converter --input_network yolox_nano.onnx -d images 1,3,416,416 --output_path device/cam_det.dlc
    qairt-converter --input_network cam_frame.onnx -d frame 1,3,480,640  --output_path device/cam_frame.dlc

  The converter keeps the ONNX layout (NCHW stays NCHW), so the .raw files from
  STEP 3 feed the converted model unchanged. Pushing, registering the model in
  profiler.MODELS, checking it on the board and timing it are in the handout.

Why the clip is synthetic: the board has no camera we can open from adb, and a
recorded input is what an experiment wants anyway -- every run sees the same
frames. Stage 1 and stage 2 cost the same for any frame (fixed shapes, dense
math), so they are timed on one stored frame. Stage 3's cost depends on how many
boxes the detector proposes, so it runs over the whole clip.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import urllib.request

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
WORK = ROOT / ".models" / "camera"
DEV = WORK / "device"

YOLOX_URL = ("https://github.com/Megvii-BaseDetection/YOLOX/releases/download/"
             "0.1.1rc0/yolox_nano.onnx")
DOG_URL = "https://raw.githubusercontent.com/Megvii-BaseDetection/YOLOX/main/assets/dog.jpg"

CAM_H, CAM_W = 480, 640          # the "camera" resolution
DET = 416                        # YOLOX-nano input size
RATIO = min(DET / CAM_H, DET / CAM_W)               # 0.65
RS_H, RS_W = int(CAM_H * RATIO), int(CAM_W * RATIO)  # 312 x 416
PAD_VALUE = 114.0                # YOLOX's letterbox grey
STRIDES = (8, 16, 32)

COCO = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
        "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
        "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
        "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
        "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
        "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
        "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
        "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
        "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
        "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"]


def fetch(url: str, dst: pathlib.Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        return
    print(f"  downloading {dst.name}")
    with urllib.request.urlopen(url) as r:
        dst.write_bytes(r.read())


def build_pre():
    """frame [1,3,480,640] -> resize to [1,3,312,416] -> pad bottom to [1,3,416,416]."""
    import onnx
    from onnx import TensorProto, helper

    sizes = helper.make_tensor("sizes", TensorProto.INT64, [4], [1, 3, RS_H, RS_W])
    roi = helper.make_tensor("roi", TensorProto.FLOAT, [0], [])
    scales = helper.make_tensor("scales", TensorProto.FLOAT, [0], [])
    pads = helper.make_tensor("pads", TensorProto.INT64, [8],
                              [0, 0, 0, 0, 0, 0, DET - RS_H, DET - RS_W])
    padv = helper.make_tensor("pad_value", TensorProto.FLOAT, [], [PAD_VALUE])
    nodes = [
        helper.make_node("Resize", ["frame", "roi", "scales", "sizes"], ["resized"],
                         mode="linear", coordinate_transformation_mode="half_pixel"),
        helper.make_node("Pad", ["resized", "pads", "pad_value"], ["det_input"],
                         mode="constant"),
    ]
    g = helper.make_graph(
        nodes, "cam_pre",
        [helper.make_tensor_value_info("frame", TensorProto.FLOAT, [1, 3, CAM_H, CAM_W])],
        [helper.make_tensor_value_info("det_input", TensorProto.FLOAT, [1, 3, DET, DET])],
        initializer=[sizes, roi, scales, pads, padv])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 7
    onnx.checker.check_model(m)
    return m


def build_frame(pre, det):
    """Stage 1 and stage 2 as one graph: what 'run the whole frame on one engine' means."""
    import onnx
    from onnx import compose, version_converter

    det13 = version_converter.convert_version(det, 13)
    det13.ir_version = pre.ir_version
    m = compose.merge_models(pre, det13, io_map=[("det_input", "images")],
                             prefix2="det_")
    onnx.checker.check_model(m)
    return m


def conv_macs(model) -> int:
    """Multiply-accumulates in every Conv, from inferred shapes."""
    import onnx
    from onnx import shape_inference

    m = shape_inference.infer_shapes(model)
    shapes = {}
    for vi in list(m.graph.value_info) + list(m.graph.output) + list(m.graph.input):
        shapes[vi.name] = [d.dim_value for d in vi.type.tensor_type.shape.dim]
    inits = {i.name: list(i.dims) for i in m.graph.initializer}
    total = 0
    for n in m.graph.node:
        if n.op_type != "Conv":
            continue
        w = inits[n.input[1]]                      # [out, in/groups, kh, kw]
        out = shapes.get(n.output[0])
        if not out:
            continue
        total += int(np.prod(out)) * w[1] * w[2] * w[3]
    return total


def make_clip(img: np.ndarray, frames: int) -> list[np.ndarray]:
    """A camera panning and zooming slowly over a still image: F frames of 480x640 BGR.

    Moving the window changes what is in view (objects enter and leave the frame
    edge), so stage 3 -- which only does work for boxes the detector proposes --
    gets a frame-to-frame cost that varies the way a real clip's would.
    """
    from PIL import Image

    H, W = img.shape[:2]
    out = []
    for i in range(frames):
        t = i / max(1, frames - 1)
        zoom = 1.0 - 0.35 * np.sin(np.pi * t)          # 1.0 -> 0.65 -> 1.0 of the image
        ch, cw = int(H * zoom), int(W * zoom)
        y0 = int((H - ch) * (0.5 + 0.5 * np.sin(2 * np.pi * t)))
        x0 = int((W - cw) * t)
        crop = Image.fromarray(img[y0:y0 + ch, x0:x0 + cw])
        rgb = np.asarray(crop.resize((CAM_W, CAM_H), Image.BILINEAR), dtype=np.float32)
        bgr = rgb[:, :, ::-1]                           # YOLOX was trained on BGR
        out.append(np.ascontiguousarray(bgr.transpose(2, 0, 1))[None])  # [1,3,H,W]
    return out


def decode_nms(raw: np.ndarray, conf: float = 0.3, iou: float = 0.45) -> list[dict]:
    """Host reference for stage 3: the same decode + per-class NMS the C program does."""
    grids, strides = [], []
    for s in STRIDES:
        n = DET // s
        yy, xx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        grids.append(np.stack([xx, yy], -1).reshape(-1, 2))
        strides.append(np.full((n * n, 1), s))
    g = np.concatenate(grids).astype(np.float32)
    st = np.concatenate(strides).astype(np.float32)
    xy = (raw[:, :2] + g) * st
    wh = np.exp(raw[:, 2:4]) * st
    cls = raw[:, 5:].argmax(1)
    score = raw[:, 4] * raw[np.arange(len(raw)), 5 + cls]
    keep = score >= conf
    boxes = np.concatenate([xy - wh / 2, xy + wh / 2], 1)[keep] / RATIO
    score, cls = score[keep], cls[keep]
    order = np.argsort(-score, kind="stable")
    boxes, score, cls = boxes[order], score[order], cls[order]
    alive = np.ones(len(score), bool)
    out = []
    for i in range(len(score)):
        if not alive[i]:
            continue
        out.append({"cls": COCO[cls[i]], "score": round(float(score[i]), 3),
                    "box": [round(float(v), 1) for v in boxes[i]]})
        for j in range(i + 1, len(score)):
            if alive[j] and cls[j] == cls[i]:
                a, b = boxes[i], boxes[j]
                iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
                ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
                inter = iw * ih
                union = ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
                         - inter)
                if union > 0 and inter / union > iou:
                    alive[j] = False
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--frames", type=int, default=60, help="clip length (default 60 = 2 s at 30 fps)")
    a = ap.parse_args(argv[1:])

    import onnx
    import onnxruntime as ort
    from PIL import Image

    WORK.mkdir(parents=True, exist_ok=True)
    DEV.mkdir(parents=True, exist_ok=True)

    # STEP 1: the networks as ONNX, fixed shapes. The detector comes ready-made;
    # stage 1 is built by hand; the fused model merges the two graphs.
    fetch(YOLOX_URL, WORK / "yolox_nano.onnx")
    fetch(DOG_URL, WORK / "dog.jpg")

    det = onnx.load(str(WORK / "yolox_nano.onnx"))
    pre = build_pre()
    frame_model = build_frame(pre, det)
    onnx.save(pre, str(WORK / "cam_pre.onnx"))
    onnx.save(frame_model, str(WORK / "cam_frame.onnx"))
    macs = conv_macs(det)
    print(f"  detector: {macs / 1e6:.0f} M MACs per frame (Conv layers)")

    img = np.asarray(Image.open(WORK / "dog.jpg").convert("RGB"))
    clip = make_clip(img, a.frames)

    # STEP 2: run every model with ONNX Runtime on the laptop. These outputs are
    # the reference the board is checked against.
    so = ort.SessionOptions()
    s_pre = ort.InferenceSession(pre.SerializeToString(), so, providers=["CPUExecutionProvider"])
    s_det = ort.InferenceSession(det.SerializeToString(), so, providers=["CPUExecutionProvider"])
    s_frame = ort.InferenceSession(frame_model.SerializeToString(), so,
                                   providers=["CPUExecutionProvider"])

    outs, ref = [], []
    for i, f in enumerate(clip):
        d_in = s_pre.run(None, {"frame": f})[0]
        d_out = s_det.run(None, {"images": d_in})[0]
        if i == 0:
            # STEP 3: inputs as raw float32 (NCHW), plus the reference output.
            fused = s_frame.run(None, {"frame": f})[0]
            err = float(np.abs(fused - d_out).max())
            print(f"  fused model vs two stages: max |diff| = {err:.2e}")
            f.astype(np.float32).tofile(DEV / "frame.raw")
            d_in.astype(np.float32).tofile(DEV / "det_in.raw")
            d_out[0].astype(np.float32).tofile(WORK / "det_out_frame0.raw")
        outs.append(d_out[0].astype(np.float32))
        ref.append(decode_nms(d_out[0]))
    np.stack(outs).tofile(DEV / "det_out_clip.raw")
    # STEP 3 (cont.): the input lists qnn-net-run reads, one line per inference.
    (DEV / "l_frame.txt").write_text("frame.raw\n")
    (DEV / "l_det.txt").write_text("det_in.raw\n")
    (WORK / "reference.json").write_text(json.dumps(
        {"frames": a.frames, "conf": 0.3, "iou": 0.45, "macs_det": macs,
         "per_frame": ref}, indent=1))

    counts = [len(r) for r in ref]
    print(f"  {a.frames} frames; boxes per frame {min(counts)}..{max(counts)}")
    print(f"  frame 0: " + ", ".join(f"{d['cls']} {d['score']:.2f}" for d in ref[0]))
    for p in sorted(DEV.iterdir()):
        print(f"    {p.name:20} {p.stat().st_size / 1e6:8.2f} MB")
    # STEP 4: convert. Run these in your container after `source /opt/qcom/aistack/qairt/2.40.0.251030/bin/envsetup.sh`.
    print("\nConvert, from .models/camera (fp32, no --float_bitwidth):")
    print("  qairt-converter --input_network cam_pre.onnx    -d frame 1,3,480,640  "
          "--output_path device/cam_pre.dlc")
    print("  qairt-converter --input_network yolox_nano.onnx -d images 1,3,416,416 "
          "--output_path device/cam_det.dlc")
    print("  qairt-converter --input_network cam_frame.onnx  -d frame 1,3,480,640  "
          "--output_path device/cam_frame.dlc")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
