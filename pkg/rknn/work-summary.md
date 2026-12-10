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
- **Same-Input PyTorch/ONNX Comparison:** The new harness fed identical `vae_input_nchw.bin` data directly to the ONNX graph and the Diffusers checkpoint used for the Segmind export, with no latent scaling on either path. CPU PyTorch and ONNX still diverged (`mean_abs = 0.043678`, `rmse = 0.054805`, `max_abs = 1.549830`), so the reference gate failed before attributing the full discrepancy to RKNN. The earlier `madebyollin/sdxl-vae-fp16-fix` result (`mean_abs = 0.2462`, `max_abs = 25.1639`) remains non-comparable because it used a separate latent/checkpoint/scaling path.
- **Three-Way Same-Input Comparison:** On that same real latent (`sha256 = ee8c4a17d1b3974533f6dab7f6a47802d9a6d78d432506bcaa38e195db6ffcfc`), RKNN vs. ONNX CPU measured `mean_abs = 0.096775`, `rmse = 0.111259`, `max_abs = 0.604147`; RKNN vs. PyTorch measured `mean_abs = 0.078624`, `rmse = 0.096539`, `max_abs = 1.591060`. These comparisons show both a pre-RKNN PyTorch/ONNX difference and an additional RKNN/ONNX difference; they do not yet identify a single root cause.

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
The same-input test establishes two distinct differences: PyTorch-vs-ONNX CPU and RKNN-vs-ONNX CPU. Therefore, the divergence cannot currently be attributed solely to NPU tiling or padding. The ONNX graph's input is `latent_sample` with shape `[1,4,128,128]`, and the export wrapper calls `vae.decode(latent_sample)` directly; the harness applies no scaling or image postprocessing. Selected ONNX convolution weights (`decoder.conv_in` and `decoder.conv_out`) match the Segmind checkpoint exactly, but this alone does not explain the PyTorch/ONNX output difference.

1. **Resolve PyTorch-vs-ONNX CPU first:** Inspect graph semantics and intermediate values. The exported graph contains 30 `InstanceNormalization` nodes and 66 `Reshape` nodes in the GroupNorm-related path; compare their epsilon/scale/bias and outputs against the corresponding PyTorch normalization layers.
2. **Then localize the RKNN-only residual:** Once the CPU gate passes, run the synthetic zero, channel-constant, and moved-impulse cases. Fixed-coordinate errors suggest tile stitching; errors moving with an impulse suggest input-dependent behavior; edge-only errors suggest boundary handling.
3. **Test precision/conversion changes last:** After locating the first layer where backend outputs diverge, vary one RKNN conversion/runtime setting at a time. FP16 sensitivity and tile/padding defects remain hypotheses, not findings.

## 8. Root-Cause Isolation Harness

`pkg/rknn/vae_root_cause_test.py` now runs a real or deterministic synthetic latent through PyTorch and ONNX Runtime CPU, and optionally through the RKNN model via the repository's Go `TestVAEDecodeSmoke` path. It writes raw NCHW outputs, global/per-channel metrics, row/column residual CSVs, input hashes, and a JSON report. Cases include zero, channel-constant, impulses at latent rows 63/64, and top/bottom-edge impulses. `--reuse-cpu-references` adds RKNN output to an existing report without repeating the slow CPU decode.

### Stage A: Same-input reference gate
Use the exact `vae_input_nchw.bin` saved by `TestVAEDecodeSmoke` for every backend. Run the source VAE checkpoint used for ONNX export directly in PyTorch and feed the same tensor directly to ONNX; the exported wrapper expects the raw decoder input and no `/ scaling_factor` is applied here. Compare raw float32 NCHW decoder outputs before image clamping or conversion.

**Run performed:** The ONNX LCM-SSD-1B model was paired with `/home/scot/3588-stuff/src/segmind-SSD-1B/vae`. The exact real input was also passed through `/home/scot/3588-stuff/rknn-models/scooter-lcm-ssd-1b-3588/vae_decoder/model.rknn` using the Go runtime. The CPU reference gate (`mean_abs <= 1e-4`, `max_abs <= 1e-2`) **failed** with the metrics recorded above. The full report and tensors are in `/export/data/3588-debugging/vae-root-cause-test/cpu-real/`. Stage B synthetic cases were not run because Stage A has not passed.

Reproduce the same-input run (requires the local RKNN virtualenv and checkpoint files):

```bash
PYTHONPATH=/home/scot/3588-stuff/venvs/rknn-250/lib/python3.11/site-packages \
/home/scot/3588-stuff/venvs/rknn-250/bin/python3 pkg/rknn/vae_root_cause_test.py \
  --onnx /home/scot/3588-stuff/src/onnx-lcm-ssd-1b/vae_decoder/model.onnx \
  --vae-dir /home/scot/3588-stuff/src/segmind-SSD-1B/vae \
  --input-bin /export/data/3588-debugging/vae_input_nchw.bin \
  --output-dir /export/data/3588-debugging/vae-root-cause-test/cpu-real \
  --cases real
```

Attach NPU output from the same model/input without recomputing the CPU references:

```bash
PYTHONPATH=/home/scot/3588-stuff/venvs/rknn-250/lib/python3.11/site-packages \
/home/scot/3588-stuff/venvs/rknn-250/bin/python3 pkg/rknn/vae_root_cause_test.py \
  --onnx /home/scot/3588-stuff/src/onnx-lcm-ssd-1b/vae_decoder/model.onnx \
  --vae-dir /home/scot/3588-stuff/src/segmind-SSD-1B/vae \
  --input-bin /export/data/3588-debugging/vae_input_nchw.bin \
  --rknn-model /home/scot/3588-stuff/rknn-models/scooter-lcm-ssd-1b-3588/vae_decoder/model.rknn \
  --output-dir /export/data/3588-debugging/vae-root-cause-test/cpu-real \
  --cases real --reuse-cpu-references
```

### Stage B: Spatial localization on RKNN
With the same fixed model and input shape, run a small deterministic corpus through PyTorch CPU, ONNX CPU, and RKNN:

| Input | Purpose |
| --- | --- |
| All-zero latent | Baseline for fixed spatial offsets and boundary behavior |
| Constant, distinct value per latent channel | Detect channel/layout mistakes and spatially fixed bias |
| Single nonzero latent impulse, repeated at center and at adjacent rows around the suspected half-height boundary | Track whether the residual follows the input feature or stays at a fixed output row |
| Same impulse near the latent top and bottom edges | Distinguish edge effects from an interior tile boundary |

For each case, save the input and all three outputs, then report global and per-channel error plus row/column residual maps. In particular, compare errors at fixed output rows near `y=512` and `y=1023` while moving the impulse. A residual that stays at the same output coordinate supports a tile/stitching hypothesis; one that moves with the impulse points toward input-dependent model behavior; errors limited to image edges support a boundary/padding hypothesis. These signatures localize the fault but do not alone prove which RKNN operator is responsible.

Run Stage B only after the CPU-reference discrepancy is understood and the reference gate passes. Keep the existing real-latent case as the baseline and add synthetic cases as separate inputs, not as changes to the production model or latent pipeline.

### Additional Diagnostic Scripts (`pkg/rknn`)
| Script Path | Description & Core Functions |
| :--- | :--- |
| `cpu-real-analyse.py` | Reports peak `|pt - onnx|` coordinates `(c, y, x)` and top rows by MAE/bias from `cpu-real` outputs. |
| `neighbor_rows.py` | Compares `y=203` vs. `y=331` (`Δy = 128`) and neighboring rows across `pytorch`, `onnx_cpu`, and `rknn`. |
| `norm_graph.py` | Audits `model.onnx` node counts, `InstanceNormalization` attributes (`epsilon`), and initializer dtypes (`FLOAT`). |
| `midblock_check.py` / `pre-affine.py` | Inspects `Reshape` (`[0, 32, -1]`) + `InstanceNormalization` and downstream affine (`Reshape_1` -> `Mul` -> `Add`) at `mid_block/resnets.0/norm1` against PyTorch hooks (requires explicit `import safetensors.torch` in `rknn-250`). |
| `cpu_decoder_boundaries.py` | Compares the same real latent at selected PyTorch/ONNX CPU decoder boundaries: `norm1` inputs and outputs, mid-block residual/attention outputs, up-block outputs, final normalization, and decoder output. Reports error distributions; `--detail-up-block N` adds per-residual-block probes, and `--save-diffs` optionally saves full residual arrays. |

Re-run the detailed up-block 1 CPU comparison:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
PYTHONPATH=/home/scot/3588-stuff/venvs/rknn-250/lib/python3.11/site-packages \
/home/scot/3588-stuff/venvs/rknn-250/bin/python3 pkg/rknn/cpu_decoder_boundaries.py \
  --onnx /home/scot/3588-stuff/src/onnx-lcm-ssd-1b/vae_decoder/model.onnx \
  --vae-dir /home/scot/3588-stuff/src/segmind-SSD-1B/vae \
  --input-bin /export/data/3588-debugging/vae-root-cause-test/cpu-real/real/input_nchw.bin \
  --output-dir /export/data/3588-debugging/vae-root-cause-test/cpu-boundaries \
  --detail-up-block 1
```
The current JSON metrics are in `/export/data/3588-debugging/vae-root-cause-test/cpu-boundaries/cpu_decoder_boundaries.json`.

### Recent Findings (Pre-Affine `mid_block` & `Δy = 128` Analysis)
- **`Δy = 128` Periodicity on CPU:** Both `pytorch` and `onnx_cpu` are bit-for-bit identical (`max_abs = 0.000000`) between `y=203` and `y=331` (`Δy = 128`, matching a `16`-row step in `128x128` latent space). Peak `|pt - onnx|` spikes (`~1.53–1.55`) appear at paired right-edge coordinates (`x=1019..1020`, `y=201/203` and `329/331`), where `pytorch` reaches `~1.60–1.73` vs. `~0.07–0.19` in `onnx_cpu`. By contrast, `rknn` differs between `y=331` and `y=203` (`max_abs = 0.141479`, `mean_abs = 0.024371`).
- **`model.onnx` Norm & Precision Audit:** `model.onnx` has 30 `InstanceNormalization` nodes (`epsilon ≈ 1e-6`), 66 `Reshape`, 6 `Transpose`, 3 `Resize`, and 36 `Conv` nodes, with all 140 initializers in `FLOAT` (`float32`) and per-norm scale/bias in `Constant` nodes.
- **`mid_block/resnets.0/norm1` Input and Output Match:** `cpu_decoder_boundaries.py` explicitly compared PyTorch's GroupNorm input with the ONNX tensor entering the GroupNorm reshape. This is the same tensor as `decoder.conv_in` output; both comparisons have `mean_abs = 7.14e-08`, `max_abs = 9.54e-07`. The post-affine norm output matches with `mean_abs = 5.02e-06`, `max_abs = 9.87e-05`. So the initial decoder path through this boundary is consistent; the earlier caveat about an untested norm input is resolved.
- **CPU Error Growth by Decoder Stage:** Mid-block residual and attention outputs remain close (`mean_abs` ranges from `2.08e-05` to `5.22e-05`). Differences grow at `up_blocks.0.output` (`mean_abs = 6.50e-04`, `max_abs = 0.00982`). In `up_blocks.1.resnets.0`, the norm1 output (`mean_abs = 3.21e-05`), norm2 output (`5.27e-05`), and residual output (`8.52e-04`) are still comparatively close. Yet the complete `up_blocks.1.output` differs sharply (`mean_abs = 4.71`, `p99_abs = 72.74`, `max_abs = 389.25`; 25.7% of elements exceed `1e-2`). Later block outputs also have large internal differences, while the final decoder output falls to `mean_abs = 0.03935`, `max_abs = 0.9156`. This localizes the large growth to after `up_blocks.1.resnets.0` and before that block's output, but does not yet distinguish its remaining residual blocks from upsampling.
- **Up-Block 1 Residuals vs. Upsampling:** The `--detail-up-block 1` run compared outputs from all three residual blocks. Their PyTorch-vs-ONNX MAEs remain small and grow gradually (`resnets.0 = 8.52e-04`, `.1 = 1.38e-03`, `.2 = 1.90e-03`), while the whole up-block output jumps to `4.71` MAE (`389.25` max). This narrows the large CPU discrepancy to the upsampler path after `resnets.2`, rather than the residual blocks themselves.
- **Upsampler CPU Probe:** The PyTorch tensor entering `up_blocks.1.upsamplers.0.conv` and the ONNX `/decoder/up_blocks.1/upsamplers.0/Resize` output differ only by the upstream drift (`mean_abs = 0.00190`, `max_abs = 0.01723`). The output tensor is `[1,512,512,512]`. Applying PyTorch's convolution to that exact ONNX Resize output still differs from ONNX's Conv output (`mean_abs = 4.7069`, `p99_abs = 72.7414`, `max_abs = 389.2486`). The Conv weights and bias match exactly, as do the inspected kernel, stride, dilation, groups, and padding (`3x3`, stride 1, pad 1). A separate 8x8 standalone ONNX Conv control agrees with PyTorch (`mean_abs = 2.06e-06`, `max_abs = 2.81e-05`); because it is a small synthetic input, it does not rule out a production-size or data-dependent issue. The large mismatch is isolated to the production-size upsampler Conv evaluation or the large intermediate's interpretation/capture, not yet a proven ONNX Runtime defect.
- **Next CPU Probe:** Save the actual large Resize tensor and Conv output, then compare a cropped region through both the original graph and a minimal Conv graph using those exact tensors. This will validate intermediate layout/capture and distinguish a production-size ORT Conv kernel issue from model-graph or input differences. The RKNN-vs-ONNX discrepancy remains a separate unresolved question.

## 2026-12-08 — SDXL / SSD-1B VAE Decoder Diagnostics on RK3588 (`chorus`)

### What Was Done
- **Added VAE dump & NPU diagnostic tests in `pkg/rknn`**:
  - Added `TestInspectVAEDump` in `pkg/rknn/vae_dump_inspect_test.go` to check `vae_out_nchw.bin` (`1x3x1024x1024` float32) for global and top-left (`x<64, y<32`) min/max ranges, out-of-range counts (`<-1` or `>1`), `NaN`s, and `Inf`s.
  - Added `TestInspectVAEInputAndRunDecoder` in `pkg/rknn/vae_dump_inspect_test.go` to inspect `vae_in_nchw.bin` (`1x4x128x128` float32) and run standalone `vae_decoder/model.rknn` inference against saved latents without re-running full diffusion.
  - Added `TestInspectVAEInputRegionsAndClamp` in `pkg/rknn/vae_dump_inspect_test.go` to inspect latent magnitudes across the full `128x128` map and top-left `x<8, y<4` patch (corresponding to `x<64, y<32` at `1024x1024`), and test pre-unscale latent clamping (`RKNN_VAE_CLAMP_MAX`).
  - Added `TestInspectVAEAttrs` in `pkg/rknn/vae_attrs_test.go` to query and log input/output `TensorAttr` metadata (`Fmt`, `Type`, `Dims`, `Size`, `SizeWithPad`, `WStride`, `HStride`) from `vae_decoder/model.rknn`.
- **Captured & inspected dumps across prompts**:
  - Chibi elf dump (`/tmp/vae-dump-20261208-105154`, seed `2081998826`, `scooter-lcm-ssd-1b-3588`): `vae_out_nchw.bin` was clean (`min=-1.2089844`, `max=1.3652344`, top-left `x<64, y<32` `min=0.7211914`, `max=0.86621094`, `oob=0`).
  - Brass astrolabe/wood dump (`/tmp/vae-dump-brass-20261208-112354`, seed `2081998826`, `scooter-lcm-ssd-1b-3588`): `vae_out_nchw.bin` showed severe excursions (`min=-27.34375`, `max=13.125`, `oob=162156`) concentrated in the top-left corner (`x<64, y<32`: `min=-27.34375`, `max=12.1328125`, `oob=2788`).
- **Compared `sdxl-vae-fp16-fix` vs. `danielferr85` VAE on identical latents**:
  - `vae_in_nchw.bin` from the brass dump had `min=-24.04844`, `max=19.150167` (`nan=0`, `inf=0`).
  - `danielferr85`'s `vae_decoder/model.rknn` (`NCHW`) kept top-left (`x<64, y<32`) within `min=-1.9052734`, `max=1.3300781` (`oob=660`; global `[-4.5546875, 2.1953125]`).
  - `scooter-lcm-ssd-1b-3588`'s `sdxl-vae-fp16-fix` decoder produced `min=-27.34375`, `max=12.1328125` (`oob=2788`) in the top-left corner, and even clamping input latents to `±6.0` prior to `1/0.13025` scaling still produced top-left `min=-22.703125`, `max=13.2734375` (`oob=2234`).
- **Checked NPU attributes & re-exported `_stage-sdxl-vae-fp16-fix`**:
  - `TestInspectVAEAttrs` showed `output[0]` (`sample`, `NCHW`, `FLOAT16`, `1x3x1024x1024`) with `size=6291456` and `size_with_pad=16777216` (`w_stride=0`, `h_stride=0`).
  - Re-exporting `_stage-sdxl-vae-fp16-fix/vae_decoder/model.rknn` reported `Total Internal Memory Size: 2.73728e+06KB` vs. `Total Weight Memory Size: 96823.4KB`, and copying it into `scooter-lcm-ssd-1b-3588` still yielded top-left `min=-20.46875`, `max=12.53125` (`oob=1794`) on `/tmp/vae-dump-brass-20261208-112354/vae_in_nchw.bin`.

### Current Status & Next Steps
- The top-left spike is localized to the `_stage-sdxl-vae-fp16-fix` / `scooter-lcm-ssd-1b-3588` VAE decoder build rather than latent input bounds alone.
- Next, compare `TensorAttr` and graph behavior between `_stage-sdxl-vae-fp16-fix` and `danielferr85`'s VAE decoder and validate full image output quality with the cleaner decoder.


## 2026-12-08 / 2026-12-09 — Full VAE Sweep, CLI Overrides & Saturation Findings (`chorus`)

### What Was Done
- **Ran full automated VAE test sweep (`./scripts/full-vae-test.sh --all`)** into `/export/data/3588-debugging/20261209-005054`:
  - `landscape-seed-202`: `max_abs=2.072664`, `mean_abs=0.071850`, `rmse=0.130741`, `got_clipped_percent=1.858%` vs. `reference_clipped_percent=1.871%`, `rgb_mean_abs=9.063`, `rgb_rmse=16.583`.
  - `portrait-seed-101`: `max_abs=27.983962`, `mean_abs=0.154414`, `rmse=0.357226`, `got_clipped_percent=5.651%` vs. `reference_clipped_percent=0.275%`, `rgb_mean_abs=18.097`, `rgb_rmse=24.790`; largest negative row biases concentrated in top rows `y=1` (`-0.9666`), `y=2` (`-0.8590`), `y=0` (`-0.7710`), and `y=3` (`-0.5995`).
  - `still-life-seed-303`: `max_abs=27.551593`, `mean_abs=0.457000`, `rmse=0.614828`, `got_clipped_percent=0.588%` vs. `reference_clipped_percent=26.708%`, `rgb_mean_abs=55.507`, `rgb_rmse=64.986`; largest negative row biases concentrated in top rows `y=1` (`-1.3562`), `y=2` (`-1.1836`), `y=0` (`-1.1075`), and `y=3` (`-0.7836`).
  - SD 1.5 `64x64` latent decoders (`danielferr85-lcm-sd-1.5`, `darkbit1001`, `ghibli-lcm-512`, `SD1.5_rknn_3588_euler`) rejected `128x128` (`65536`-element) test inputs as expected (`65536 != 16384`).
- **Added CLI model/submodel flags (`--model`, `--vae-model`, `--unet-model`)** using `--imagine` for prompts in `scooter`.
- **Tested end-to-end `scooter` renders on `seed 101` and `seed 303` with `danielferr85-lcm-ssd-1b-rknn-2.3.2-rk3588/vae_decoder/model.rknn`**:
  - Eliminated the top-left glitch bar seen in `sdxl-vae-fp16-fix` (`decoded.png` / `decoded_2.png`)[span_0](start_span)[span_0](end_span)[span_1](start_span)[span_1](end_span)[span_2](start_span)[span_2](end_span).
  - Matched the CPU ONNX VAE references (`vae_onnx.png` and `vae_onnx_2.png`) in color/saturation[span_3](start_span)[span_3](end_span)[span_4](start_span)[span_4](end_span)[span_5](start_span)[span_5](end_span), confirming the high contrast / neon saturation on `seed 101` and `seed 303` comes from pre-VAE latent amplitudes (`~[-24.89, +24.24]` after `1/0.13025`) rather than `danielferr85`'s decoder itself.
- **Verified scheduler behavior (`scheduler.go` & `scheduler_config.json`)**:
  - `scooter-lcm-ssd-1b-3588` selects `"lcm"` mode (`stepLCMInto`) and does not double-unscale latents in the scheduler or `decodeVAE`.

### Next Steps
- Test `RKNN_VAE_CLAMP_MAX` and `RKNN_VAE_SCALE_FACTOR` across model, UNet, and VAE combinations on `seed 101` and `seed 303` to evaluate natural color balance and top-edge cleanliness.

## 2026-12-08 — 18-Run VAE/Scale/Clamp Sweep & `RKNN_VAE_SCALE_FACTOR` Results (`chorus`)

### What Was Done
- **Completed all 18 runs in `scripts/test-vae-scaling-clamp.sh`** under `/export/data/3588-debugging/vae-sweep-20261208-201334` across `seed 101` (`portrait`) and `seed 303` (`still-life`), covering `base` (`scooter-lcm-ssd-1b-3588`), `segmind` (`scooter-segmind-ssd-1b-3588` UNet), `stage_vae` (`_stage-sdxl-vae-fp16-fix`), and `daniel` (`danielferr85-lcm-ssd-1b-rknn-2.3.2-rk3588/vae_decoder/model.rknn`), with clamping (`6.0`, `8.0`, `10.0`) and `0.18215` scale factor overrides.
- **Confirmed top-left glitch behavior across full renders**:
  - Pre-unscale clamping (`10.0`, `8.0`, `6.0`) on `base` (`scooter-lcm-ssd-1b-3588`) and `_stage-sdxl-vae-fp16-fix` does **not** eliminate the top-left (`y=0..3`) glitch bar.
  - `danielferr85-lcm-ssd-1b-rknn-2.3.2-rk3588/vae_decoder/model.rknn` cleanly eliminates the top-left glitch bar on both `seed 101` and `seed 303` (~182–183s per render vs. ~169–172s for `base`/`stage_vae`).
- **Wired `RKNN_VAE_CLAMP_MAX` and `RKNN_VAE_SCALE_FACTOR` into `decodeVAE` (`pkg/rknn/pipeline.go`)** and tested higher scale factors on `seed 303` with `danielferr85`'s VAE decoder:
  - `0.18215` still leaves strong neon saturation on `seed 303`.
  - `0.25` noticeably tames the neon clipping and oversaturation while keeping detail and clean top edges.
  - `0.35` produces a washed-out, low-contrast image.

### Next Steps
- Verify `RKNN_VAE_SCALE_FACTOR=0.25` on `seed 101` (portrait) and `seed 202` (landscape) to confirm skin tones and foliage stay natural without washing out.
- Decide whether to keep `0.13025` as default and use `RKNN_VAE_SCALE_FACTOR=0.25` selectively or expose a CLI/config option for high-amplitude prompts.

## 2026-12-08 — `RKNN_VAE_SCALE_FACTOR=0.25` Verification & Final VAE Findings (chorus)

### What Was Done
- Verified `RKNN_VAE_SCALE_FACTOR=0.25` with `danielferr85-lcm-ssd-1b-rknn-2.3.2-rk3588/vae_decoder/model.rknn` across all three reference prompts:
  - Seed 101 (portrait): preserved natural skin tones, fine facial/beard detail, and background foliage without washing out or top-edge artifacts.
  - Seed 202 (landscape): maintained tonal range across the misty dawn sky, forested mountain ridges, and meadow grass without clipping or top-edge corruption.
  - Seed 303 (still life): tamed the neon color clipping seen at the default (`0.13025`) and `0.18215` without washing out/pastel tones like `0.35`.

### Conclusions
- `danielferr85-lcm-ssd-1b-rknn-2.3.2-rk3588/vae_decoder/model.rknn` eliminates the `y=0..3` top-left artifact present in `scooter-lcm-ssd-1b-3588` and `_stage-sdxl-vae-fp16-fix`; pre-unscale clamping at `6.0–10.0` did not fix it.
- Scale factor `0.25` provides a good balance across portraits, landscapes, and high-amplitude still lifes.

### Code Changes (`pkg/rknn/pipeline.go`)
- **Penultimate CLIP hidden-state selection:** Added `parseHiddenStateLayerIndex` and `selectPenultimateHiddenState`; multi-output CLIP exports select `hidden_states[-2]` (`hidden_states.11` for CLIP-L and `hidden_states.31` for OpenCLIP-bigG) ahead of `last_hidden_state`.
- **CLIP1 conditioning guards:** Added `RKNN_CLIP1_MAX_ABS` (symmetric clamping) and `RKNN_CLIP1_SCALE` (magnitude scaling) to `concatSDXLTextEmbeddings`, applied to the 77x768 CLIP1 hidden state before concatenating it with the 77x1280 CLIP2 hidden state into 77x2048 conditioning.
- **Tensor diagnostics:** Added `RKNN_DEBUG_TENSORS=1` logging for encoder output shapes, embedding statistics, and CLIP1 outlier channels.

### Diagnostic Findings
- With penultimate selection enabled, the Danielferr85 and scooter SSD-1B packages produce matching distributions: CLIP1 standard deviation is about `4.78`, with four token-0 spikes around ±72 to ±832; CLIP2 standard deviation is about `0.63–1.02`; pooled embeddings have standard deviation around `0.94–0.96`. The extreme CLIP1 token-0 values are present in both packages, not isolated to one export.
- CLIP1 clamping (`RKNN_CLIP1_MAX_ABS=50`) and scaling (`RKNN_CLIP1_SCALE=0.25` or `0.5`), paired with guidance `1.0` and non-pink prompts, changed pose/layout and eliminated the solid pink wall wash in the tested renders (`scooter_20261209_123122.png` and `scooter_20261209_130945.png`).
- At `RKNN_CLIP1_SCALE=1.0`, pink ballet priors overrode “yellow camisole”; at `0.25–0.5`, yellow shifted onto the hair bun while the top/skirt became white and dark red.
- Cross-model tests on the pocket-watch prompt (seed 101, 5 steps, guidance 1.5) were pixel-identical between `scooter-lcm-ssd-1b-3588` and `scooter-segmind-ssd-1b-3588`, with both native and Danielferr85 VAEs. Their UNet artifacts are identical.
- Swapping the Danielferr85 VAE onto `scooter-lcm-ssd-1b-3588` removed the fine checkerboard/grid texture but retained concentric brass rings and missing prompt elements (exposed gears and old oak table) at 1, 5, and 8 steps with guidance 1.0 and 1.5.

### Verified Pipeline & Scheduler Components
- `Tokenizer.EncodeDual` pads encoder 1 IDs with `49407` (`<|endoftext|>`) and encoder 2 IDs with `0` (`<pad>`).
- `configurePipelineFromUNetIO`, `configurePipelineFromVAEIO`, latent formatting, `initLatents`, and `copyTensorFloat32ToMem` consistently handle the tested NHWC/NCHW and FLOAT16/FLOAT32 cases.
- Both SSD-1B model configs use epsilon prediction, scaled-linear betas (`0.00085–0.012`), leading timestep spacing, `steps_offset=1`, and `time_cond_proj_dim=256`, consistent with `Scheduler.stepLCMInto`.

### Open Items & Recommended Next Steps
- Investigate shared SSD-1B UNet export/conversion precision or calibration behavior: the tested SSD-1B RKNN packages have concentric structural priors and smoothed textures, unlike the tested SD 1.5 models.
- Establish matched source PyTorch/ONNX versus RKNN tests for text conditioning and UNet predictions before attributing the remaining semantic drift to conversion.

## 2026-12-09 — SDXL Tokenizer, CLIP & Conditioning Diagnostics (chorus)

### What Was Added
- Added `TestSDXLTextConditioningDiagnostics` in `pkg/rknn/sdxl_text_diagnostics_test.go`, following the existing opt-in RKNN hardware test pattern. It validates dual token sequence lengths, BOS/EOS placement, shared token IDs, and encoder-specific padding; checks embedding sizes and finite values; and records tokenizer IDs, selected CLIP hidden states, pooled embeddings, and conditioning tensors.
- Extended `RKNN_DEBUG_TENSORS=1` logging to show prompt text and both token-ID arrays, report when an LCM pipeline skips the negative prompt, and report conditioning statistics split by CLIP1 and CLIP2.
- Added unit coverage for CLIP1 scale-then-clamp behavior and splitting combined 77x2048 conditioning into the original CLIP1/CLIP2 channels.

### Run & Artifacts
Ran the 1-step pocket-watch generation with seed 101, guidance 1.0, the scooter SSD-1B model, Danielferr85 VAE, and `RKNN_CLIP1_MAX_ABS=50` / `RKNN_CLIP1_SCALE=0.5`. The hardware diagnostic and targeted unit tests passed. Artifacts are stored under `/export/data/3588-debugging/sdxl-text-diagnostics/`:

- `positive/` and `negative/`: token IDs, JSON statistics, raw CLIP1/CLIP2 penultimate hidden states, pooled embeddings, combined conditioning embeddings, and conditioning split by CLIP encoder.
- `imagine-seed101.log` and `imagine-seed101.png`: end-to-end debug output and rendered image.

### Findings
- Token IDs match across the two encoders before EOS; encoder 1 pads with `49407` and encoder 2 with `0`. The generated prompt decodes to the expected text.
- CLIP1 penultimate hidden states contain four large token-0 outliers (`-786.5`, `-72.5`, `135.5`, and `832.5`), with standard deviation about `4.79`. They remain in the raw encoder output; after the current `0.5` scale and `±50` clamp, CLIP1 conditioning has range `[-50, 50]` and standard deviation about `0.49`.
- CLIP2 hidden states have standard deviation about `1.02`; pooled embeddings have standard deviation about `0.96`. The negative prompt’s pooled embedding is also captured by the diagnostic.
- `scooter-lcm-ssd-1b-3588` has `UseCFG=false`; therefore the supplied negative prompt is not encoded or used during this LCM generation. The diagnostic captures it separately for inspection only.
- The one-step run completed successfully. Its output shows a sharply rendered but surreal, ring-like watch face, consistent with the previously observed semantic/geometry issue rather than a VAE decode failure.

### Next Diagnostic Step
The source tokenizer and text-encoder comparison was completed in the follow-up below. Next, feed identical latent, timestep, pooled embeddings, and conditioning embeddings to the source and RKNN UNets to locate the first stage where prediction drift appears.

## 2026-12-09 — Source-vs-RKNN Text Embedding Comparison & Tokenizer Fix (chorus)

### Source Comparison
- Added `pkg/rknn/run_sdxl_text_pytorch_reference.py` to validate token IDs against both source CLIP tokenizers and run the checkpoint’s PyTorch text encoders. Added `pkg/rknn/compare_sdxl_text_embeddings.py` to compare saved RKNN outputs with source PyTorch and ONNX outputs, including raw CLIP1/CLIP2 hidden states, pooled embeddings, and assembled conditioning.
- Source used: `/home/scot/3588-stuff/src/segmind-SSD-1B`; ONNX reference: `/home/scot/3588-stuff/src/onnx-lcm-ssd-1b`. PyTorch CLIP outputs matched ONNX closely (maximum absolute difference below `0.001` for all compared tensors), validating the ONNX reference.
- The source CLIP tokenizers produced exactly the same 77 token IDs as RKNN after correcting the Go tokenizer, for both the positive pocket-watch prompt and negative prompt. Encoder 1 pads with `49407`; encoder 2 pads with `0`.
- All comparison reports and intermediate tensors are under `/export/data/3588-debugging/sdxl-text-diagnostics/source-vs-rknn/`. The pre-fix tensors and report are preserved under `/export/data/3588-debugging/sdxl-text-diagnostics/pre-tokenizer-fix/`.

### Tokenizer Defect Found and Corrected
- The source `CLIPTokenizer` pattern separates words on whitespace without emitting whitespace tokens. The Go tokenizer had copied a GPT-2-style optional-leading-space pattern; its output inserted token ID `220` between words. For example, `"a photo of a cat"` was encoded as `[49406, 320, 220, 1125, ...]` instead of source IDs `[49406, 320, 1125, 539, 320, 2368, 49407]`. This shifted every later token and meant the earlier source-vs-RKNN embedding comparison fed incorrect token positions to both encoders.
- Updated `clipTokenPat` and corrected the tokenizer fixtures to match the SSD-1B source tokenizers. Encoder 2’s tokenizer also uses `!` as its pad token (ID `0`), so literal exclamation marks map to `0` for that encoder, matching the source tokenizer.
- The hardware tokenizer fixture test and text-conditioning diagnostics pass with the corrected IDs.

### Corrected Embedding Results
With identical source/RKNN token IDs and `RKNN_CLIP1_SCALE=0.5`, `RKNN_CLIP1_MAX_ABS=50`:

| Positive prompt tensor | RKNN vs source PyTorch MAE | RMSE | Max absolute error |
| --- | ---: | ---: | ---: |
| CLIP1 hidden | 0.00983 | 0.01545 | 1.9755 (token 0, channel 19) |
| CLIP2 hidden | 0.02381 | 0.03841 | 1.0105 (token 19, channel 1060) |
| Pooled embeddings | 0.01737 | 0.02426 | 0.1882 (channel 1262) |
| Combined conditioning | 0.01671 | 0.03061 | 1.0105 (token 19, channel 1828) |

Negative-prompt CLIP2 maximum error is `1.0561` (token 74, channel 1060); pooled maximum error is `0.1530`. This is substantially smaller than the apparent positive CLIP2 maximum error (`24.77`) from the earlier comparison using misaligned tokens. Remaining CLIP1 maximum error is at the large token-0 activation and is consistent with the precision difference; the CLIP2 residual is concentrated around channel 1060 and remains a separate RKNN encoder discrepancy to investigate.

### End-to-End Confirmation
- Re-ran the pocket-watch prompt with corrected tokenization, seed 101, 8 LCM steps, guidance 1.0, `scooter-lcm-ssd-1b-3588`, and the Danielferr85 VAE.
- The generated image now has a recognizable brass watch face, case, and wooden table instead of the previous concentric-ring abstraction. Some surreal details remain (including a partial second watch and malformed dial markings), so UNet behavior is not fully cleared.
- Updated run log and image: `/export/data/3588-debugging/sdxl-text-diagnostics/imagine-seed101.log` and `imagine-seed101.png`.

### Reproduction
Capture corrected RKNN tensors:

```bash
SDXL_MODEL_DIR=/home/scot/3588-stuff/rknn-models/scooter-lcm-ssd-1b-3588 \
RKNN_TEXT_DIAG_OUT_DIR=/export/data/3588-debugging/sdxl-text-diagnostics \
RKNN_DEBUG_TENSORS=1 RKNN_CLIP1_MAX_ABS=50 RKNN_CLIP1_SCALE=0.5 \
go test ./pkg/rknn -run '^TestSDXLTextConditioningDiagnostics$' -v
```

Run source tokenization and PyTorch references, then compare against ONNX and RKNN:

```bash
/home/scot/3588-stuff/venvs/onnx-export/bin/python3 \
  pkg/rknn/run_sdxl_text_pytorch_reference.py \
  --source-dir /home/scot/3588-stuff/src/segmind-SSD-1B \
  --diagnostics-dir /export/data/3588-debugging/sdxl-text-diagnostics

PYTHONPATH=/home/scot/3588-stuff/venvs/rknn-250/lib/python3.11/site-packages \
/home/scot/3588-stuff/venvs/rknn-250/bin/python3 \
  pkg/rknn/compare_sdxl_text_embeddings.py \
  --onnx-dir /home/scot/3588-stuff/src/onnx-lcm-ssd-1b \
  --rknn-dir /export/data/3588-debugging/sdxl-text-diagnostics \
  --pytorch-source-dir /home/scot/3588-stuff/src/segmind-SSD-1B \
  --output-dir /export/data/3588-debugging/sdxl-text-diagnostics/source-vs-rknn
```

## 2026-12-09 — LCM Scheduler Source Parity (chorus)

### What Was Compared
- Compared Scooter's scheduler against the installed Diffusers `0.43.0` `LCMScheduler` using the SSD-1B configuration: 1,000 training steps, scaled-linear betas (`0.00085–0.012`), 50 original inference steps, epsilon prediction, and timestep scaling `10`.
- The inference timesteps match exactly for 1, 4, 5, and 8 steps: `[999]`, `[999, 759, 499, 259]`, `[999, 799, 599, 399, 199]`, and `[999, 879, 759, 639, 499, 379, 259, 139]`.
- Compared a four-step synthetic trajectory with identical initial latent, model output, and explicit per-step noise. Scooter's scheduler output matched the Diffusers reference with maximum absolute error `2.38e-6`. The largest cumulative-alpha difference, attributable to Go's float64 calculation versus Diffusers' float32 tensors, was below `4.7e-7`.
- Added `TestLCMSchedulerDiffusersReference` and an internal explicit-noise path to make the multistep comparison deterministic. Targeted scheduler tests pass.

### Finding and Next Step
No timestep-selection or LCM update-equation discrepancy was found. A same-seed full-pipeline comparison is not noise-aligned: Scooter uses Go's `math/rand` for scheduler noise, reset separately from the initial-latent RNG, while the Diffusers pipeline shares a PyTorch generator across initial and scheduler noise. The real scheduler-layer comparison below avoids that mismatch by replaying the captured per-step inputs and noise.

### Real RKNN Trace Replay
- Added opt-in `RKNN_SCHEDULER_TRACE_DIR` capture for each LCM step: input latent, raw UNet model output, exact float32 noise used, next latent, and step/timestep metadata. Added `pkg/rknn/compare_lcm_scheduler_trace.py` to replay the trace through Diffusers `LCMScheduler` with those exact inputs and noise.
- Ran the eight-step pocket-watch generation with seed 101, guidance 1.0, CLIP1 scale `0.5`, and clamp `50`. The source replay used the saved RKNN latents and UNet predictions at each step, so differences isolate the scheduler update.
- All eight steps passed the `1e-4` max-absolute threshold. The largest Scooter-vs-Diffusers output error was `2.62e-6` at timestep `139`; earlier-step errors were smaller. This confirms scheduler math and stochastic-noise application are not causing the observed image drift.
- Trace tensors, per-step Diffusers outputs, comparison report, run log, and image are in `/export/data/3588-debugging/scheduler-source-parity/`. The report is `source_scheduler_comparison.json`; the image is `imagine-seed101.png`.

Replay the saved trace with:

```bash
PYTHONPATH=/home/scot/3588-stuff/venvs/onnx-export/lib/python3.11/site-packages \
/home/scot/3588-stuff/venvs/onnx-export/bin/python3 \
  pkg/rknn/compare_lcm_scheduler_trace.py \
  --trace-dir /export/data/3588-debugging/scheduler-source-parity \
  --scheduler-config /home/scot/3588-stuff/src/segmind-SSD-1B/scheduler/scheduler_config.json \
  --max-abs-threshold 0.0001
```

The three SDXL packages' UNet artifacts are bit-for-bit identical, so cross-package UNet comparison is not informative. That does not establish parity with the source UNet; if pursuing the root cause further, compare source and RKNN UNet predictions using the same captured per-step inputs and corrected text conditioning.
