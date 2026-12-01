#!/usr/bin/env bash
set -u

BASE_DIR="/home/scot/3588-stuff"
SRC_DIR="${BASE_DIR}/src"
REPRO_DIR="/home/scot/projects/scooter/scripts/showcrash"
ONNX_VENV="${BASE_DIR}/venvs/onnx-export"
RKNN_VENV="${BASE_DIR}/venvs/rknn-250"

SEG_SRC="${SRC_DIR}/segmind-SSD-1B"
LCM_SRC="${SRC_DIR}/latent-consistency-lcm-ssd-1b"
EXPORT_SCRIPT="${REPRO_DIR}/export_ssd1b_lcm_onnx.py"
REPRO_SCRIPT="${REPRO_DIR}/repro_unet_segfault.py"

ONNX_OUT="${SRC_DIR}/onnx-lcm-ssd-1b"
UNET_ONNX="${ONNX_OUT}/unet/model.onnx"

LOG_DIR="/tmp/rockchip-bug-repro"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/unet_segfault_$(date +%Y%m%d_%H%M%S).log"

{
  echo "Date: $(date -Iseconds)"
  echo "Kernel: $(uname -a)"
  echo "RKNN venv pip packages:"
  if command -v uv >/dev/null 2>&1; then
    uv pip freeze --python "${RKNN_VENV}/bin/python" 2>&1 || true
  else
    "${RKNN_VENV}/bin/python" -m pip freeze 2>&1 || true
  fi
  echo ""

  if [ ! -f "${UNET_ONNX}" ]; then
    echo "Exporting static opset-14 UNet ONNX first..."
    "${ONNX_VENV}/bin/python" "${EXPORT_SCRIPT}" \
      --base-src "${SEG_SRC}" \
      --lcm-unet-src "${LCM_SRC}" \
      --dst "${ONNX_OUT}" \
      --height 1024 \
      --width 1024 \
      --opset 14 \
      --subs unet
  fi

  echo "Running UNet RKNN build reproduction..."
  "${RKNN_VENV}/bin/python" "${REPRO_SCRIPT}" \
    --onnx "${UNET_ONNX}" \
    --out "${LOG_DIR}/unet_test.rknn" \
    --target rk3588

  RC=$?
  echo ""
  echo "Exit code: ${RC}"
  if [ "${RC}" -gt 128 ]; then
    SIG=$((RC - 128))
    echo "Terminated by signal: ${SIG} (11 = SIGSEGV)"
  fi
} 2>&1 | tee "${LOG_FILE}"

echo "Saved reproduction log to: ${LOG_FILE}"

