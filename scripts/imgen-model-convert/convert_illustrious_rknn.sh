#!/usr/bin/env bash
set -euo pipefail

# --- Paths ---
BASE_DIR="/home/scot/3588-stuff"
SCRIPT_DIR="/home/scot/projects/scooter/scripts/imgen-model-convert"
SRC_DIR="${BASE_DIR}/src"
VENV_DIR="${BASE_DIR}/venvs"
ONNX_VENV="${VENV_DIR}/onnx-export"
RKNN_VENV="${VENV_DIR}/rknn-232"

RKNN_WHL="${BASE_DIR}/rknn-toolkit2/rknn-toolkit2/packages/arm64/rknn_toolkit2-2.5.0-cp311-cp311-manylinux_2_17_aarch64.manylinux2014_aarch64.whl"

ILL_SRC="${SRC_DIR}/illustrious-xl"
ONNX_OUT="${SRC_DIR}/onnx-illustrious-xl"
RKNN_OUT="${BASE_DIR}/rknn-models/illustrious-xl-3588"
FALLBACK_RKNN="${BASE_DIR}/rknn-models/danielferr85-lcm-ssd-1b-rknn-2.3.2-rk3588"

EXPORT_SCRIPT="${SCRIPT_DIR}/export_illustrious_all_onnx.py"
CONVERT_SCRIPT="${SCRIPT_DIR}/convert_submodel.py"

HEIGHT=1024
WIDTH=1024
OPSET=17
LATENT_H=$((HEIGHT / 8))
LATENT_W=$((WIDTH / 8))

mkdir -p "${VENV_DIR}" "${ONNX_OUT}" "${RKNN_OUT}"

# 1. Export ONNX models if not already present
if [ ! -f "${ONNX_OUT}/vae_decoder/model.onnx" ]; then
  echo "[onnx] Exporting Illustrious pipeline to ONNX..."
  "${ONNX_VENV}/bin/python" "${EXPORT_SCRIPT}" \
    --dst "${ONNX_OUT}" \
    --diffusers-dst "${ILL_SRC}" \
    --height "${HEIGHT}" \
    --width "${WIDTH}" \
    --opset "${OPSET}"
else
  echo "[onnx] ONNX models already exist at ${ONNX_OUT}, skipping export."
fi

# 2. Convert auxiliary submodels to RKNN (2.5.0)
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

# 3. Attempt UNet RKNN build; fall back cleanly if rknn-toolkit2 2.5.0 segfaults on fuse_ops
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

# 4. Copy configs, tokenizers, scheduler, and model_index.json from illustrious-xl unpacked src
mkdir -p "${RKNN_OUT}/text_encoder" "${RKNN_OUT}/text_encoder_2" "${RKNN_OUT}/vae_decoder"
if [ -f "${ILL_SRC}/text_encoder/config.json" ]; then
  cp "${ILL_SRC}/text_encoder/config.json" "${RKNN_OUT}/text_encoder/config.json"
fi
if [ -f "${ILL_SRC}/text_encoder_2/config.json" ]; then
  cp "${ILL_SRC}/text_encoder_2/config.json" "${RKNN_OUT}/text_encoder_2/config.json"
fi
if [ -f "${ILL_SRC}/vae/config.json" ]; then
  cp "${ILL_SRC}/vae/config.json" "${RKNN_OUT}/vae_decoder/config.json"
fi
if [ -f "${ILL_SRC}/model_index.json" ]; then
  cp "${ILL_SRC}/model_index.json" "${RKNN_OUT}/model_index.json"
fi

rm -rf "${RKNN_OUT}/scheduler" "${RKNN_OUT}/tokenizer" "${RKNN_OUT}/tokenizer_2"
if [ -d "${ILL_SRC}/scheduler" ]; then
  cp -r "${ILL_SRC}/scheduler" "${RKNN_OUT}/scheduler"
fi
if [ -d "${ILL_SRC}/tokenizer" ]; then
  cp -r "${ILL_SRC}/tokenizer" "${RKNN_OUT}/tokenizer"
fi
if [ -d "${ILL_SRC}/tokenizer_2" ]; then
  cp -r "${ILL_SRC}/tokenizer_2" "${RKNN_OUT}/tokenizer_2"
fi

echo "[done] Assembled Illustrious RKNN model package at ${RKNN_OUT}"
