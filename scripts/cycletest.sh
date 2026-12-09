#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MODELS_BASE="${MODELS_BASE:-/home/scot/3588-stuff/rknn-models}"
OUT_ROOT="${OUT_ROOT:-/export/data/3588-debugging/vae-sweep-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$OUT_ROOT"

BASE_MODEL="${BASE_MODEL:-${MODELS_BASE}/scooter-lcm-ssd-1b-3588}"
SEG_MODEL="${SEG_MODEL:-${MODELS_BASE}/scooter-segmind-ssd-1b-3588}"
DANIEL_VAE="${DANIEL_VAE:-${MODELS_BASE}/danielferr85-lcm-ssd-1b-rknn-2.3.2-rk3588/vae_decoder/model.rknn}"
STAGE_VAE="${STAGE_VAE:-${MODELS_BASE}/_stage-sdxl-vae-fp16-fix/vae_decoder/model.rknn}"
BASE_VAE="${BASE_VAE:-${BASE_MODEL}/vae_decoder/model.rknn}"

PROMPT_101="a detailed natural-light portrait of an elderly fisherman, realistic skin texture"
PROMPT_303="a colorful still life of flowers, fruit, and patterned fabric, intricate textures"

# Matrix entries: "label|model_dir|unet_override|vae_override|seed|prompt|clamp_max|scale_factor"
CASES=(
  "base_s101_unclamped|${BASE_MODEL}||${BASE_VAE}|101|${PROMPT_101}||"
  "base_s101_clamp10|${BASE_MODEL}||${BASE_VAE}|101|${PROMPT_101}|10.0|"
  "base_s101_clamp6|${BASE_MODEL}||${BASE_VAE}|101|${PROMPT_101}|6.0|"
  "base_s101_scale018215|${BASE_MODEL}||${BASE_VAE}|101|${PROMPT_101}||0.18215"
  "daniel_s101_unclamped|${BASE_MODEL}||${DANIEL_VAE}|101|${PROMPT_101}||"
  "daniel_s101_clamp8|${BASE_MODEL}||${DANIEL_VAE}|101|${PROMPT_101}|8.0|"
  "daniel_s101_scale018215|${BASE_MODEL}||${DANIEL_VAE}|101|${PROMPT_101}||0.18215"

  "base_s303_unclamped|${BASE_MODEL}||${BASE_VAE}|303|${PROMPT_303}||"
  "base_s303_clamp10|${BASE_MODEL}||${BASE_VAE}|303|${PROMPT_303}|10.0|"
  "base_s303_clamp6|${BASE_MODEL}||${BASE_VAE}|303|${PROMPT_303}|6.0|"
  "base_s303_scale018215|${BASE_MODEL}||${BASE_VAE}|303|${PROMPT_303}||0.18215"
  "daniel_s101_or_s303_unclamped|${BASE_MODEL}||${DANIEL_VAE}|303|${PROMPT_303}||"
  "daniel_s303_clamp8|${BASE_MODEL}||${DANIEL_VAE}|303|${PROMPT_303}|8.0|"
  "daniel_s303_scale018215|${BASE_MODEL}||${DANIEL_VAE}|303|${PROMPT_303}||0.18215"
)

if [[ -d "${SEG_MODEL}/unet" ]]; then
  CASES+=(
    "seg_unet_daniel_vae_s101_clamp8|${BASE_MODEL}|${SEG_MODEL}/unet/model.rknn|${DANIEL_VAE}|101|${PROMPT_101}|8.0|"
    "seg_unet_daniel_vae_s303_clamp8|${BASE_MODEL}|${SEG_MODEL}/unet/model.rknn|${DANIEL_VAE}|303|${PROMPT_303}|8.0|"
  )
fi

if [[ -f "${STAGE_VAE}" ]]; then
  CASES+=(
    "stage_vae_s101_clamp8|${BASE_MODEL}||${STAGE_VAE}|101|${PROMPT_101}|8.0|"
    "stage_vae_s303_clamp8|${BASE_MODEL}||${STAGE_VAE}|303|${PROMPT_303}|8.0|"
  )
fi

MANIFEST="${OUT_ROOT}/results.tsv"
printf "label\tseed\tclamp_max\tscale_factor\tstatus\tduration_s\toutput_dir\n" > "$MANIFEST"

for entry in "${CASES[@]}"; do
  IFS='|' read -r label model_dir unet_arg vae_arg seed prompt clamp_max scale_factor <<< "$entry"
  case_dir="${OUT_ROOT}/${label}"
  mkdir -p "$case_dir"

  cmd=("scooter" "--model" "$model_dir" "--imagine" "$prompt" "--seed" "$seed")
  if [[ -n "$unet_arg" ]]; then
    cmd+=("--unet-model" "$unet_arg")
  fi
  if [[ -n "$vae_arg" ]]; then
    cmd+=("--vae-model" "$vae_arg")
  fi

  env_args=()
  if [[ -n "$clamp_max" ]]; then
    env_args+=("RKNN_VAE_CLAMP_MAX=${clamp_max}")
  fi
  if [[ -n "$scale_factor" ]]; then
    env_args+=("RKNN_VAE_SCALE_FACTOR=${scale_factor}")
  fi

  echo "=== [$label] seed=$seed clamp=${clamp_max:-none} scale=${scale_factor:-default} ==="
  start_ts=$(date +%s)
  status="OK"
  if ! (cd "$case_dir" && env "${env_args[@]}" "${cmd[@]}" > "${case_dir}/run.log" 2>&1); then
    status="FAIL"
    echo "FAILED: $label (see ${case_dir}/run.log)"
  fi
  end_ts=$(date +%s)
  elapsed=$((end_ts - start_ts))

  printf "%s\t%s\t%s\t%s\t%s\t%d\t%s\n" \
    "$label" "$seed" "${clamp_max:-none}" "${scale_factor:-default}" "$status" "$elapsed" "$case_dir" >> "$MANIFEST"
done

echo "Done. Results written to $MANIFEST"

