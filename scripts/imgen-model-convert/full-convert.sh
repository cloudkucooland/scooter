#!/usr/bin/env bash
set -euo pipefail

# --- Paths ---
BASE_DIR="/home/scot/3588-stuff"
SCRIPT_DIR="/home/scot/projects/scooter/scripts/imgen-model-convert"
SRC_DIR="${BASE_DIR}/src"
VENV_DIR="${BASE_DIR}/venvs"
ONNX_VENV="${VENV_DIR}/onnx-export"
RKNN_VENV="${VENV_DIR}/rknn-250"

RKNN_WHL="${BASE_DIR}/rknn-toolkit2/rknn-toolkit2/packages/arm64/rknn_toolkit2-2.5.0-cp311-cp311-manylinux_2_17_aarch64.manylinux2014_aarch64.whl"

SEG_SRC="${SRC_DIR}/segmind-SSD-1B"
LCM_SRC="${SRC_DIR}/latent-consistency-lcm-ssd-1b"
ONNX_OUT="${SRC_DIR}/onnx-lcm-ssd-1b"
RKNN_OUT="${BASE_DIR}/rknn-models/scooter-lcm-ssd-1b-3588"
FALLBACK_RKNN="${BASE_DIR}/rknn-models/danielferr85-lcm-ssd-1b-rknn-2.3.2-rk3588"

EXPORT_SCRIPT="${SCRIPT_DIR}/export_ssd1b_lcm_onnx.py"
CONVERT_SCRIPT="${SCRIPT_DIR}/convert_submodel.py"

HEIGHT=1024
WIDTH=1024
OPSET=14
LATENT_H=$((HEIGHT / 8))
LATENT_W=$((WIDTH / 8))

mkdir -p "${VENV_DIR}" "${ONNX_OUT}" "${RKNN_OUT}"

create_venv() {
  local target_venv="$1"
  if [ -d "${target_venv}" ]; then
    echo "[venv] Reusing existing ${target_venv}"
    return 0
  fi
  echo "[venv] Creating ${target_venv}"
  if command -v uv >/dev/null 2>&1; then
    uv venv --python python3.11 "${target_venv}"
  else
    python3.11 -m venv "${target_venv}"
  fi
}

install_pkgs() {
  local venv_path="$1"
  shift
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "${venv_path}/bin/python" "$@"
  else
    "${venv_path}/bin/pip" install "$@"
  fi
}

# 1. Set up ONNX export virtual environment
create_venv "${ONNX_VENV}"
install_pkgs "${ONNX_VENV}" torch diffusers transformers accelerate safetensors onnx onnxscript

# 2. Set up RKNN Toolkit2 2.5.0 virtual environment
create_venv "${RKNN_VENV}"
if ! "${RKNN_VENV}/bin/python" -c "import rknn.api" >/dev/null 2>&1; then
  if [ ! -f "${RKNN_WHL}" ]; then
    echo "ERROR: RKNN wheel not found at ${RKNN_WHL}"
    exit 1
  fi
  install_pkgs "${RKNN_VENV}" "${RKNN_WHL}" numpy
fi

# 3. Verify required source directories and helper scripts
for req in "${SEG_SRC}" "${LCM_SRC}" "${EXPORT_SCRIPT}" "${CONVERT_SCRIPT}"; do
  if [ ! -e "${req}" ]; then
    echo "ERROR: Missing required path: ${req}"
    exit 1
  fi
done

# Ensure dynamo=False is set in export script if present
if grep -q "torch.onnx.export(" "${EXPORT_SCRIPT}" && ! grep -q "dynamo=False" "${EXPORT_SCRIPT}"; then
  "${ONNX_VENV}/bin/python" - <<PY
from pathlib import Path
p = Path("${EXPORT_SCRIPT}")
txt = p.read_text()
txt = txt.replace("do_constant_folding=True,\n        )", "do_constant_folding=True,\n            dynamo=False,\n        )")
p.write_text(txt)
PY
fi

# 4. Export ONNX models (opset 14 avoids Split shape-inference errors during fold_constant)
echo "[onnx] Exporting text_encoder, text_encoder_2, vae_decoder..."
"${ONNX_VENV}/bin/python" "${EXPORT_SCRIPT}" \
  --base-src "${SEG_SRC}" \
  --lcm-unet-src "${LCM_SRC}" \
  --dst "${ONNX_OUT}" \
  --height "${HEIGHT}" \
  --width "${WIDTH}" \
  --opset "${OPSET}" \
  --subs text_encoder text_encoder_2 vae_decoder

echo "[onnx] Exporting unet..."
"${ONNX_VENV}/bin/python" "${EXPORT_SCRIPT}" \
  --base-src "${SEG_SRC}" \
  --lcm-unet-src "${LCM_SRC}" \
  --dst "${ONNX_OUT}" \
  --height "${HEIGHT}" \
  --width "${WIDTH}" \
  --opset "${OPSET}" \
  --subs unet

# 5. Convert auxiliary submodels to RKNN (2.5.0)
echo "[rknn] Converting text_encoder..."
"${RKNN_VENV}/bin/python" "${CONVERT_SCRIPT}" \
  --src "${ONNX_OUT}" \
  --dst "${RKNN_OUT}" \
  --sub text_encoder \
  --input input_ids=1,77

echo "[rknn] Converting text_encoder_2..."
"${RKNN_VENV}/bin/python" "${CONVERT_SCRIPT}" \
  --src "${ONNX_OUT}" \
  --dst "${RKNN_OUT}" \
  --sub text_encoder_2 \
  --input input_ids=1,77

echo "[rknn] Converting vae_decoder..."
"${RKNN_VENV}/bin/python" "${CONVERT_SCRIPT}" \
  --src "${ONNX_OUT}" \
  --dst "${RKNN_OUT}" \
  --sub vae_decoder \
  --input "latent_sample=1,4,${LATENT_H},${LATENT_W}"

# 6. Attempt UNet RKNN build; fall back cleanly if rknn-toolkit2 2.5.0 segfaults on fuse_ops
mkdir -p "${RKNN_OUT}/unet"
echo "[rknn] Attempting unet conversion..."
set +e
"${RKNN_VENV}/bin/python" "${CONVERT_SCRIPT}" \
  --src "${ONNX_OUT}" \
  --dst "${RKNN_OUT}" \
  --sub unet \
  --input "sample=1,4,${LATENT_H},${LATENT_W}" \
  --input timestep=1 \
  --input encoder_hidden_states=1,77,2048 \
  --input text_embeds=1,1280 \
  --input time_ids=1,6
UNET_RC=$?
set -e

if [ "${UNET_RC}" -ne 0 ] || [ ! -s "${RKNN_OUT}/unet/model.rknn" ]; then
  echo "[warn] UNet build exited with code ${UNET_RC} (expected if 2.5.0 segfaults in fuse_ops)."
  if [ -f "${FALLBACK_RKNN}/unet/model.rknn" ]; then
    echo "[fallback] Copying unet/model.rknn and config.json from ${FALLBACK_RKNN}"
    cp "${FALLBACK_RKNN}/unet/model.rknn" "${RKNN_OUT}/unet/model.rknn"
    cp "${FALLBACK_RKNN}/unet/config.json" "${RKNN_OUT}/unet/config.json"
  else
    echo "ERROR: UNet build failed and fallback UNet not found at ${FALLBACK_RKNN}/unet/model.rknn"
    exit 1
  fi
fi

# 7. Copy configs, tokenizers, scheduler, and model_index.json from segmind-SSD-1B
mkdir -p "${RKNN_OUT}/text_encoder" "${RKNN_OUT}/text_encoder_2" "${RKNN_OUT}/vae_decoder"
cp "${SEG_SRC}/text_encoder/config.json" "${RKNN_OUT}/text_encoder/config.json"
cp "${SEG_SRC}/text_encoder_2/config.json" "${RKNN_OUT}/text_encoder_2/config.json"
cp "${SEG_SRC}/vae/config.json" "${RKNN_OUT}/vae_decoder/config.json"
cp "${SEG_SRC}/model_index.json" "${RKNN_OUT}/model_index.json"

rm -rf "${RKNN_OUT}/scheduler" "${RKNN_OUT}/tokenizer" "${RKNN_OUT}/tokenizer_2"
cp -r "${SEG_SRC}/scheduler" "${RKNN_OUT}/scheduler"
cp -r "${SEG_SRC}/tokenizer" "${RKNN_OUT}/tokenizer"
cp -r "${SEG_SRC}/tokenizer_2" "${RKNN_OUT}/tokenizer_2"

echo "[done] Assembled ${RKNN_OUT}"

