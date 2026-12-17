#!/usr/bin/env bash
set -euo pipefail

# --- Paths ---
BASE_DIR="/home/scot/3588-stuff"
SCRIPT_DIR="/home/scot/projects/scooter/scripts/imgen-model-convert"
SRC_DIR="${BASE_DIR}/src"
VENV_DIR="${BASE_DIR}/venvs"
ONNX_VENV="${VENV_DIR}/onnx-export"
RKNN_VENV="${VENV_DIR}/rknn-232"

RKNN_WHL="${BASE_DIR}/rknn-toolkit2/rknn-toolkit2/packages/arm64/rknn_toolkit2-2.3.2-cp311-cp311-manylinux_2_17_aarch64.manylinux2014_aarch64.whl"

SD15_SRC="${SRC_DIR}/sd1.5-photoreal"
ONNX_OUT="${SRC_DIR}/onnx-sd1.5-photoreal"
RKNN_OUT="${BASE_DIR}/rknn-models/SD1.5-photoreal-3588"

EXPORT_SCRIPT="${SCRIPT_DIR}/export_sd15_onnx.py"
CONVERT_SCRIPT="${SCRIPT_DIR}/convert_submodel.py"

HEIGHT=512
WIDTH=512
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

# 2. Set up RKNN Toolkit2 virtual environment
create_venv "${RKNN_VENV}"
if ! "${RKNN_VENV}/bin/python" -c "import rknn.api" >/dev/null 2>&1; then
  if [ ! -f "${RKNN_WHL}" ]; then
    echo "ERROR: RKNN wheel not found at ${RKNN_WHL}"
    exit 1
  fi
  install_pkgs "${RKNN_VENV}" "${RKNN_WHL}" numpy
fi

# 3. Verify required paths
for req in "${SD15_SRC}" "${EXPORT_SCRIPT}" "${CONVERT_SCRIPT}"; do
  if [ ! -e "${req}" ]; then
    echo "ERROR: Missing required path: ${req}"
    exit 1
  fi
done

# 4. Export ONNX models (opset 14)
echo "[onnx] Exporting SD 1.5 text_encoder, unet, vae_decoder..."
"${ONNX_VENV}/bin/python" "${EXPORT_SCRIPT}" \
  --base-src "${SD15_SRC}" \
  --dst "${ONNX_OUT}" \
  --height "${HEIGHT}" \
  --width "${WIDTH}" \
  --opset "${OPSET}"

# 5. Convert auxiliary submodels to RKNN (with single_core_mode=True)
echo "[rknn] Converting text_encoder..."
"${RKNN_VENV}/bin/python" "${CONVERT_SCRIPT}" \
  --src "${ONNX_OUT}" \
  --dst "${RKNN_OUT}" \
  --sub text_encoder \
  --input input_ids=1,77

echo "[rknn] Converting vae_decoder..."
"${RKNN_VENV}/bin/python" "${CONVERT_SCRIPT}" \
  --src "${ONNX_OUT}" \
  --dst "${RKNN_OUT}" \
  --sub vae_decoder \
  --input "latent_sample=1,4,${LATENT_H},${LATENT_W}"

echo "[rknn] Converting unet..."
"${RKNN_VENV}/bin/python" "${CONVERT_SCRIPT}" \
  --src "${ONNX_OUT}" \
  --dst "${RKNN_OUT}" \
  --sub unet \
  --input "sample=1,4,${LATENT_H},${LATENT_W}" \
  --input timestep=1 \
  --input encoder_hidden_states=1,77,768

# 6. Copy configs, tokenizers, scheduler, and model_index.json from SD 1.5 source
mkdir -p "${RKNN_OUT}/text_encoder" "${RKNN_OUT}/vae_decoder" "${RKNN_OUT}/unet"
if [ -d "${SD15_SRC}/text_encoder" ]; then
  cp "${SD15_SRC}/text_encoder/config.json" "${RKNN_OUT}/text_encoder/config.json" 2>/dev/null || true
fi
if [ -d "${SD15_SRC}/vae" ]; then
  cp "${SD15_SRC}/vae/config.json" "${RKNN_OUT}/vae_decoder/config.json" 2>/dev/null || true
fi
if [ -d "${SD15_SRC}/unet" ]; then
  cp "${SD15_SRC}/unet/config.json" "${RKNN_OUT}/unet/config.json" 2>/dev/null || true
fi
if [ -f "${SD15_SRC}/model_index.json" ]; then
  cp "${SD15_SRC}/model_index.json" "${RKNN_OUT}/model_index.json" 2>/dev/null || true
fi

rm -rf "${RKNN_OUT}/scheduler" "${RKNN_OUT}/tokenizer"
if [ -d "${SD15_SRC}/scheduler" ]; then
  cp -r "${SD15_SRC}/scheduler" "${RKNN_OUT}/scheduler"
fi
if [ -d "${SD15_SRC}/tokenizer" ]; then
  cp -r "${SD15_SRC}/tokenizer" "${RKNN_OUT}/tokenizer"
fi

echo "[done] Assembled SD 1.5 RKNN model at ${RKNN_OUT}"
