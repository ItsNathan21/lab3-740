# Lab 4 workloads

One folder per workload, numbered as in the handout. Each one's section in
Section II of the handout says what it does, how it is measured, its knobs and
every file it uses. Install them on your board first: `python scripts/lab4_setup.py`.

| Folder | Workload | Run |
| --- | --- | --- |
| `1_operator_dag/` | One transformer block as 11 kernel steps, placed on CPU, GPU, DSP, NPU | `run.py`, `hexagon_share.py` |
| `2_cnn/` | Converted networks (MobileNetV2, MiniLM, DistilGPT2) on CPU, GPU, NPU | `run.py` |
| `3_diffusion/` | Text-to-image: text encoder, UNet (x steps), VAE decoder | `run.py`, `replicate.py` |
| `4_llm_chatbot/` | Llama 3.2 1B in llama.cpp on CPU, GPU, NPU | `bench.py`, `chat.py` |
| `5_camera/` | Object detection on a stream of frames, with a deadline per frame | `run.py`; the CPU box filter is in `box_filter/` |
| `6_template/` | Part 2: a template for your own converted network. Copy it to `6_<name>/` | `run.py --check`, `run.py --time` |

Run everything from the repository root, inside the lab3 container, e.g.
`python workloads/5_camera/run.py --part stages`.
