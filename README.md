# Qwen3-VL Video Pre-Processing Guide

Reference for video pre-processing (frame sampling and resizing) when running inference with Qwen3-VL and Qwen3.5-VL, covering both HuggingFace Transformers and vLLM.

Knowing and controlling these defaults is essential for reproducible evaluation.

## What this covers

- How frame sampling and spatial resizing work by default in HF and vLLM
- How to reproduce those defaults manually for reproducible evaluation
- Limitations of online vLLM for fine-grained frame control
- `frame_store.py` — a helper that loads all frames at native resolution once and serves them with configurable per-model sampling and resizing via `VideoSamplingConfig`

## Setup & Usage

See [video_inference_qwen3_guide.ipynb](video_inference_qwen3_guide.ipynb).

The notebook covers:
- **HF-1** — default HF frame sampling and resizing
- **HF-2** — manual reproduction of HF defaults
- **vLLM-1** — default vLLM frame sampling and resizing
- **vLLM-2** — manual reproduction of vLLM defaults
- **vLLM-3** — frame control for online vLLM appears to be limited currently
