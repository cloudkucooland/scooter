#!/usr/bin/env bash
set -euo pipefail

# --- Paths & Config ---
BASE_DIR="/home/scot/3588-stuff"
SCRIPT_DIR="/home/scot/projects/scooter/scripts/llm-convert"
SRC_DIR="${BASE_DIR}/src"
VENV_DIR="${BASE_DIR}/venvs"
RKLLM_VENV="${VENV_DIR}/rkllm-toolkit"
RKLLM_OUT="${BASE_DIR}/rkllm-models"

# Override RKLLM_WHL or PYTHON_BIN in your environment as needed for your wheel version
RKLLM_WHL="${RKLLM_WHL:-${BASE_DIR}/rknn-llm/rkllm-toolkit/packages/rkllm_toolkit-1.2.3-cp310-cp310-linux_x86_64.whl}"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"

CONVERT_SCRIPT="${SCRIPT_DIR}/convert_llm_rkllm.py"
TARGET_PLATFORM="rk3588"
QUANT_DTYPE="${QUANT_DTYPE:-w8a8}"
OPT_LEVEL="${OPT_LEVEL:-1}"
QDATA_JSON="${QDATA_JSON:-}"
MAX_CONTEXT=16384

if [ "$#" -lt 1 ]; then
  echo "Usage: $0 <hf_model_subdir_or_path> [<hf_model_subdir_or_path> ...]"
  echo "Example: $0 Qwen2.5-1.5B-Instruct"
  exit 1
fi

mkdir -p "${VENV_DIR}" "${RKLLM_OUT}"

create_venv() {
  local target_venv="$1"
  if [ -d "${target_venv}" ]; then
    echo "[venv] Reusing existing ${target_venv}"
    return 0
  fi
  echo "[venv] Creating ${target_venv} (${PYTHON_BIN})"
  if command -v uv >/dev/null 2>&1; then
    uv venv --python "${PYTHON_BIN}" "${target_venv}"
  else
    "${PYTHON_BIN}" -m venv "${target_venv}"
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

create_venv "${RKLLM_VENV}"

if ! "${RKLLM_VENV}/bin/python" -c "from rkllm.api import RKLLM" >/dev/null 2>&1; then
  if [ ! -f "${RKLLM_WHL}" ]; then
    echo "ERROR: RKLLM wheel not found at ${RKLLM_WHL}"
    echo "Set RKLLM_WHL=/path/to/rkllm_toolkit-*.whl and retry."
    exit 1
  fi
  install_pkgs "${RKLLM_VENV}" "${RKLLM_WHL}"
fi

if [ ! -f "${CONVERT_SCRIPT}" ]; then
  echo "ERROR: Missing converter script: ${CONVERT_SCRIPT}"
  exit 1
fi

for model_arg in "$@"; do
  if [ -d "${model_arg}" ]; then
    model_dir="${model_arg}"
  elif [ -d "${SRC_DIR}/${model_arg}" ]; then
    model_dir="${SRC_DIR}/${model_arg}"
  else
    echo "ERROR: Could not find model directory for '${model_arg}' (checked current path and ${SRC_DIR})"
    exit 1
  fi

  model_name="$(basename "${model_dir}")"
  out_file="${RKLLM_OUT}/${model_name}_${QUANT_DTYPE}_${TARGET_PLATFORM}.rkllm"

  echo "[rkllm] Converting ${model_dir} -> ${out_file}"
  cmd=(
    "${RKLLM_VENV}/bin/python" "${CONVERT_SCRIPT}"
    --model-dir "${model_dir}"
    --out-rkllm "${out_file}"
    --target-platform "${TARGET_PLATFORM}"
    --quantized-dtype "${QUANT_DTYPE}"
    --optimization-level "${OPT_LEVEL}"
    --max_context "${MAX_CONTEXT}"
  )

  if [ -n "${QDATA_JSON}" ]; then
    cmd+=(--qdata "${QDATA_JSON}")
  fi

  "${cmd[@]}"
done

echo "[done] RKLLM outputs in ${RKLLM_OUT}"

