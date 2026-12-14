# RKNN SDXL / SSD-1B Work Summary: Brief Executive Overview

## 1. Core Objective
Achieve clean, artifact-free **SDXL/SSD-1B image generation** on Rockchip RK3588 NPU hardware using RKNN, focusing on pipeline integration in Go (`pkg/rknn`), VAE decoding, text encoding/conditioning, and scheduler parity.

---

## 2. Major Milestones & Key Fixes

### A. VAE Decoder & Artifact Resolution
- **Simulator vs. NPU Divergence:** Simulator `accuracy_analysis` reported near-perfect cosine similarity (`cos ≥ 0.9999`) while NPU hardware exhibited severe horizontal banding, neon color saturation, and a top-left glitch bar (`y=0..3`).
- **Decoder Replacement:** Switched to the `danielferr85` VAE decoder (`danielferr85-lcm-ssd-1b-3588`), which successfully eliminated the top-left glitch bar.
- **Scale Factor Tuning:** Found that setting `RKNN_VAE_SCALE_FACTOR=0.25` (instead of default `0.13025`) effectively tames neon color clipping and saturation across portraits, landscapes, and still lifes.

### B. Tokenizer & Text Conditioning Alignment
- **Tokenizer Defect Fixed:** Discovered and corrected a GPT-2 whitespace tokenization defect in Go (`clipTokenPat`), aligning Go token IDs bit-for-bit with source CLIP tokenizers (encoder 1 padding with `49407`, encoder 2 with `0`).
- **CLIP1 Outlier Mitigation:** Added CLIP1 scaling and clamping (`RKNN_CLIP1_SCALE=0.5`, `RKNN_CLIP1_MAX_ABS=50`) to handle extreme token-0 outlier activations (`~±72 to ±832`).
- **Source Comparison:** Verified RKNN text embeddings against source PyTorch and ONNX references, confirming low MAE/RMSE across hidden states, pooled embeddings, and assembled conditioning.

### C. LCM Scheduler Parity & Trace Replay
- **Trace Replay Validation:** Implemented opt-in `RKNN_SCHEDULER_TRACE_DIR` capture and compared step-by-step NPU execution against Hugging Face Diffusers `LCMScheduler`.
- **Result:** Maximum absolute error between Go scheduler updates and Diffusers reference was `< 2.6e-6` across all steps, definitively ruling out scheduler math or stochastic noise as sources of image drift.

---

## 3. Current Project State
- **Resolved:** Tokenizer parity, text conditioning pipeline, VAE decoder selection & scaling, and LCM scheduler math.
- **Ongoing / Optional:** UNet prediction parity and internal model precision auditing for remaining semantic/structural nuances.
