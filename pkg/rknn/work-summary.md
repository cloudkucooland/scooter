# RKNN SDXL Image Generation & VAE Decoder Work Summary

## 1. Project Overview & Main Goal
Our primary objective is to achieve clean, artifact-free **SDXL image generation** on Rockchip RK3588 NPU hardware using RKNN. Specifically, we focus on the **VAE Decoder** submodel (`1x4x128x128` latent input -> `1x3x1024x1024` RGB image output) and the integration pipeline within the Go runtime (`pkg/rknn`).

---

## 2. Python Reference & Utility Scripts (Virtual Environments)
Python scripts rely on the RKNN Toolkit2 virtual environment located at `/home/scot/3588-stuff/venvs/rknn-250/bin/python3`:

| Script Path | Description & Core Functions |
| :--- | :--- |
| `accuracy_check.py` | Runs RKNN layer-by-layer `accuracy_analysis` comparing source ONNX models against built RKNN models (`--onnx`, `--rknn`, `--skip-build`). Outputs error analysis and intermediate tensor statistics. |
| `decode_ref.py` | Generates reference decoded PNG images from final latents using PyTorch and Hugging Face Diffusers (`madebyollin/sdxl-vae-fp16-fix`), validating scaling factors (`0.13025`) and decode quality. |
| `run_onnx_vae.py` | Executes ONNX VAE decoder inference (`onnxruntime` CPU provider) on binary NCHW input tensors (`vae_input_nchw.bin`) to produce floating-point reference output tensors (`vae_onnx_ref_nchw.bin`). |
| `test.py` | Quick utility script for running reference VAE decoding checks against RKNN-produced latents. |
| `../../scripts/imgen-model-convert/convert_submodel.py` | Converts ONNX submodels (e.g., UNet, VAE encoder/decoder, CLIP) to RKNN format for RK3588 with specified optimization levels and quantization settings. |
| `analyze_vae_output.py` | Analyzes VAE output float32 NCHW binary against ONNX reference binary, computing per-channel bias, mean absolute error, RMSE, and detecting row DC bias spikes (banding diagnosis). |
| `inspect_onnx_vae.py` | Inspects ONNX VAE decoder graph structure, operator counts, normalization layers (`InstanceNormalization`), and convolution padding attributes. |
| `reproduce_npu_bug.py` | Upstream bug reproduction tool that runs NPU hardware inference, compares outputs against ONNX reference binaries, computes error statistics, and profiles row DC bias spikes. |

---

## 3. Go Test Suite (`*_test.go`)
The Go implementation in `pkg/rknn` is thoroughly tested across multiple dimensions:

| Test File | Key Test Functions & Purpose |
| :--- | :--- |
| `diag_test.go` | `TestSDXLDiagnostics`: Validates SDXL diagnostic logging and state inspection. |
| `models_test.go` | `TestIsValidRKNNModelDir`, `TestListAndGetRKNNModels`, `TestCheckRKNNVisionStatus`: Manages model directory validation, discovery, and status checks. |
| `pipeline_test.go` | Comprehensive pipeline validation:<br>• `TestCopyTensorFloat32ToMemRequiresExactSize`, `TestCopyIntegerTensorToMemValidatesTypeAndSize`<br>• `TestFormatLatentsRejectsMismatchedShape`<br>• `TestTensorMemToFloat32RejectsOversizedAttribute`, `TestInputTensorByteSizeUsesElementType`<br>• `TestGuidanceScaleEmbeddingMatchesReferenceLayout`<br>• `TestResolveSDXLUNetInputs`, `TestEffectiveGuidance`, `TestFloat16Conversions`<br>• `TestValidateInputTensorBufferEdgeCases`, `TestResolveIOBufferSizes`, `TestLoadPipelineAndIOValidation`<br>• `TestCLIPTextOutputSelectionAndConcat`, `TestSDXLCFGDetectionAndGuidanceMath`<br>• `TestSchedulerConfigAndStepConsistency`, `TestGenerateWithNegativeHonorsCanceledContext`<br>• `TestTensorMemToRGBAAndInPlaceStep` |
| `rknn_test.go` | Core RKNN bindings and scheduler testing:<br>• `TestCABIStructLayouts`: Verifies C-ABI alignment and struct packing.<br>• `TestSchedulerMath`, `TestLCMSchedulerDefaultStepSchedule`: Validates LCM diffusion step schedules.<br>• `TestCLIPTokenizer`: Tests text tokenization logic.<br>• `TestInspectRKNNModels`, `TestGenerateImage`: Integration tests for model inspection and image generation flows. |
| `vae_smoke_test.go` | `TestVAEDecodeSmoke`: Executes end-to-end VAE decoding smoke tests on NPU hardware with dynamic latent size support (`128x128` or `64x64`), measuring runtime, comparing outputs against ONNX reference binaries, logging per-channel/per-row signed DC bias, and exporting visual artifacts (`vae_smoke.png`, `vae_smoke_out.bin`). |
| `vision_test.go` | `TestVisionPipelineSynthetic`, `TestVisionPipelineHardware`: Validates vision model pipelines with synthetic and hardware inputs. |

---

## 4. VAE Decoder Status: What Works vs. What Fails

### What Is Working
- **Model Conversion:** Converting ONNX VAE decoder graphs (`1x4x128x128` -> `1x3x1024x1024`) to `.rknn` (`convert_submodel.py`, RK3588 target, FLOAT16) succeeds cleanly.
- **Harness Execution:** `TestVAEDecodeSmoke` (Go), `run_onnx_vae.py`, and `accuracy_check.py` execute end-to-end without crashing.
- **NPU Stability:** NPU execution completes reliably (~29.4s for 1024x1024, ~5.5s for 512x512) with zero NaN or Inf values (`nan=0`, `inf=0`).
- **Resolution Scaling:** Successfully verified 512x512 VAE decoding on NPU hardware using the Ghibli LCM 512 model (`ghibli-lcm-512-rk3588`).

### What Is Not Working / Diverging
- **Simulator vs. NPU Divergence Confirmed:** RKNN simulator `accuracy_analysis` reports near-perfect cosine similarity (`cos ≥ 0.9999`) across all layers, completely failing to reflect real hardware anomalies.
- **Visual Artifacts:** Decoded 1024x1024 images on NPU hardware exhibit strong horizontal color banding (`vae_smoke.png`) and repeating block/grid structures.
- **Numerical Discrepancy:** Error against ONNX reference on NPU hardware sits around `mean_abs ≈ 0.096`, `rmse ≈ 0.110–0.111`, and `max_abs ≈ 0.605`, driven by signed row DC offsets (`|bias| ≈ mean_abs` on peak rows such as `y=507` at `+0.246` and `y=1023` at `-0.229`) and positive channel-wide bias.
- **Buffer vs. Stride Padding:** Confirmed that `SizeWithPad` (e.g., 16MB vs 6.29MB) is hardware memory alignment padding and is correctly skipped by output reading logic.

---

## 5. What Has Been Ruled Out
- **Model Version / Optimization:** Both `onnx-vae-fix` (opt0 and opt2) and `onnx-lcm-ssd-1b` (opt2) exhibit identical runtime, `mean_abs ≈ 0.096`, and row spikes.
- **Numerical Collapse:** Every layer in simulator `accuracy_analysis` maintained `cos >= 0.99991`.
- **Buffer Under-reading / Corruption:** `SizeWithPad` padding does not corrupt output extraction.

---

## 6. Reproduction & Conversion Commands (with venv)

### 1. Run Baseline RKNN Smoke Test (Go)
```bash
cd /home/scot/projects/scooter/pkg/rknn
RKNN_VAE_SAVE_INPUT_BIN=/export/data/3588-debugging/vae_input_nchw.bin \
  go test -v . -run TestVAEDecodeSmoke
```

### 2. Convert ONNX VAE Decoder to RKNN
```bash
/home/scot/3588-stuff/venvs/rknn-250/bin/python3 ../../scripts/imgen-model-convert/convert_submodel.py \
  --src /home/scot/3588-stuff/src/onnx-lcm-ssd-1b \
  --dst /home/scot/3588-stuff/rknn-models/compare-lcm-ssd-1b \
  --sub vae_decoder \
  --input "latent_sample=1,4,128,128"
```

### 3. Generate ONNX Reference Output
```bash
/home/scot/3588-stuff/venvs/rknn-250/bin/python3 run_onnx_vae.py \
  --onnx /home/scot/3588-stuff/src/onnx-lcm-ssd-1b/vae_decoder/model.onnx \
  --input-bin /export/data/3588-debugging/vae_input_nchw.bin \
  --ref-bin /export/data/3588-debugging/vae_onnx_ref_nchw.bin
```

### 4. Compare RKNN Output Against ONNX Reference
```bash
RKNN_VAE_MODEL=/home/scot/3588-stuff/rknn-models/scooter-lcm-ssd-1b-3588/vae_decoder/model.rknn \
RKNN_VAE_INPUT_BIN=/export/data/3588-debugging/vae_input_nchw.bin \
RKNN_VAE_REF_BIN=/export/data/3588-debugging/vae_onnx_ref_nchw.bin \
RKNN_VAE_OUT_DIR=/export/data/3588-debugging/vae_compare_lcm_ssd1b \
go test -v . -run TestVAEDecodeSmoke
```

### 5. Layer-by-Layer Simulator Accuracy Analysis
```bash
/home/scot/3588-stuff/venvs/rknn-250/bin/python3 accuracy_check.py \
  --onnx /home/scot/3588-stuff/src/onnx-lcm-ssd-1b/vae_decoder/model.onnx \
  --input-bin /export/data/3588-debugging/vae_input_nchw.bin \
  --out-dir /export/data/3588-debugging/vae_acc_lcm_ssd1b
```

### 6. Run 512x512 VAE Smoke Test (Ghibli Model)
```bash
RKNN_VAE_MODEL=/home/scot/3588-stuff/rknn-models/ghibli-lcm-512-rk3588/vae_decoder/model.rknn \
RKNN_VAE_OUT_DIR=/export/data/3588-debugging/vae_512_out \
go test -v . -run TestVAEDecodeSmoke
```

---

## 7. Open Hypotheses & Next Steps
1. **Spatial Tiling & GroupNorm/Normalization:** Examine NPU tile boundaries (`_tile0_conv` through `_tile3_conv`) and GroupNorm decomposition (`Reshape` + `exNorm` + `BatchNormalization`) around row spikes at `y ≈ 512` and `y = 1023`.
2. **Hardware FP16 Precision & Accumulator Overflow:** Investigate whether certain layers in the VAE decoder decoder graph lose precision or clip under FP16 NPU execution vs CPU reference.
