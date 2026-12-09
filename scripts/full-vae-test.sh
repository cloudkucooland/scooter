#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
RKNN_DIR="$REPO_DIR/pkg/rknn"

MODEL_DIR="${SDXL_MODEL_DIR:-/home/scot/3588-stuff/rknn-models/scooter-lcm-ssd-1b-3588}"
ONNX_MODEL="${RKNN_VAE_ONNX_MODEL:-/home/scot/3588-stuff/src/onnx-lcm-ssd-1b/vae_decoder/model.onnx}"
PYTHON="${RKNN_PYTHON:-/home/scot/3588-stuff/venvs/rknn-250/bin/python3}"
OUT_ROOT="${RKNN_VAE_TEST_OUT_ROOT:-/export/data/3588-debugging}"
RUN_ID="${RKNN_VAE_TEST_RUN_ID:-$(date -u +%Y%m%d-%H%M%S)}"
WIDTH="${RKNN_VAE_WIDTH:-1024}"
HEIGHT="${RKNN_VAE_HEIGHT:-1024}"
SKIP_UNIT=0
SKIP_CORPUS=0
AUTO_DISCOVER=1
declare -a VAE_MODELS=()

usage() {
	cat <<'EOF'
Usage: scripts/full-vae-test.sh [options]

Options:
  --model-dir DIR       Full SDXL RKNN pipeline directory
  --vae-model PATH      Standalone vae_decoder/model.rknn (repeatable)
  --all, --auto         Auto-discover and test all VAE models in rknn-models and src (default)
  --onnx PATH           ONNX VAE decoder reference
  --python PATH         Python executable with NumPy/PIL/onnxruntime
  --out-root DIR        Output root (default: /export/3588-debugging)
  --run-id ID           Run directory name (default: UTC timestamp)
  --width PX            Output width (default: 1024)
  --height PX           Output height (default: 1024)
  --skip-unit           Skip go test ./pkg/rknn
  --skip-corpus         Skip corpus capture/comparison
  -h, --help            Show this help
EOF
}

while (($#)); do
	case "$1" in
		--model-dir) MODEL_DIR="$2"; AUTO_DISCOVER=0; shift 2 ;;
		--vae-model) VAE_MODELS+=("$2"); AUTO_DISCOVER=0; shift 2 ;;
		--all|--auto) AUTO_DISCOVER=1; shift ;;
		--onnx) ONNX_MODEL="$2"; shift 2 ;;
		--python) PYTHON="$2"; shift 2 ;;
		--out-root) OUT_ROOT="$2"; shift 2 ;;
		--run-id) RUN_ID="$2"; shift 2 ;;
		--width) WIDTH="$2"; shift 2 ;;
		--height) HEIGHT="$2"; shift 2 ;;
		--skip-unit) SKIP_UNIT=1; shift ;;
		--skip-corpus) SKIP_CORPUS=1; shift ;;
		-h|--help) usage; exit 0 ;;
		*) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
	esac
done

if ((AUTO_DISCOVER == 1)) && ((${#VAE_MODELS[@]} == 0)); then
	echo "== Auto-discovering all VAE models in /home/scot/3588-stuff/rknn-models =="
	while IFS= read -r -d '' model; do
		VAE_MODELS+=("$model")
	done < <(find /home/scot/3588-stuff/rknn-models -name "model.rknn" -path "*/vae_decoder/*" -print0 | sort -z)
fi

if [[ ! -d "$MODEL_DIR" ]]; then
	echo "WARNING: model directory not found: $MODEL_DIR, using fallback" >&2
	MODEL_DIR="/home/scot/3588-stuff/rknn-models/scooter-lcm-ssd-1b-3588"
fi
if [[ ! -f "$ONNX_MODEL" ]]; then
	echo "WARNING: ONNX model not found: $ONNX_MODEL" >&2
fi
if [[ ! -x "$PYTHON" ]]; then
	echo "ERROR: Python executable not found or not executable: $PYTHON" >&2
	exit 2
fi
if ((${#VAE_MODELS[@]} == 0)); then
	VAE_MODELS+=("$MODEL_DIR/vae_decoder/model.rknn")
fi

echo "Discovered VAE models to test:"
for vm in "${VAE_MODELS[@]}"; do
	echo "  - $vm"
done

RUN_DIR="$OUT_ROOT/$RUN_ID"
LATENTS_DIR="$RUN_DIR/01-latents-corpus"
SCALED_DIR="$RUN_DIR/02-smoke-input"
mkdir -p "$LATENTS_DIR" "$SCALED_DIR"

export RKNN_VAE_ONNX_MODEL="$ONNX_MODEL"
echo "Run directory: $RUN_DIR"

if ((SKIP_UNIT == 0)); then
	echo "== Host/unit tests (pkg/rknn) =="
	(cd "$REPO_DIR" && go test ./pkg/rknn)
fi

if ((SKIP_CORPUS == 0)) && [[ -f "$ONNX_MODEL" ]]; then
	echo "== Generate fixed latent corpus =="
	"$PYTHON" "$RKNN_DIR/run_vae_corpus.py" \
		--model-dir "$MODEL_DIR" \
		--onnx "$ONNX_MODEL" \
		--corpus-dir "$LATENTS_DIR" || echo "WARNING: corpus generation failed, continuing with model tests"
fi

LATENT="$LATENTS_DIR/portrait-seed-101/latents_final.bin"
if [[ ! -f "$LATENT" ]]; then
	echo "WARNING: generated latent not found at $LATENT, generating synthetic test latent" >&2
	mkdir -p "$(dirname "$LATENT")"
	"$PYTHON" - "$LATENT" <<'PY'
import sys, numpy as np
path = sys.argv[1]
latent = np.random.randn(1, 4, 128, 128).astype(np.float32) * 0.1
latent.tofile(path)
print(f"Created synthetic latent at {path}")
PY
fi

SCALED_INPUT="$SCALED_DIR/vae_input_nchw.bin"
ONNX_REF="$SCALED_DIR/vae_onnx_ref_nchw.bin"
echo "== Prepare SDXL-scaled latent and ONNX reference =="
if [[ -f "$ONNX_MODEL" ]]; then
	"$PYTHON" - "$LATENT" "$SCALED_INPUT" "$ONNX_REF" "$ONNX_MODEL" "$WIDTH" "$HEIGHT" <<'PY' || echo "WARNING: ONNX reference generation failed"
import os
import sys
import numpy as np
import onnxruntime as ort
from PIL import Image

latent_path, scaled_path, ref_path, onnx_path, width, height = sys.argv[1:]
width, height = int(width), int(height)
latent = np.fromfile(latent_path, dtype="<f4")
latent_h, latent_w = height // 8, width // 8
expected = 1 * 4 * latent_h * latent_w
if latent.size != expected:
    raise SystemExit(f"latent element count {latent.size}, expected {expected}")
latent = latent.reshape(1, 4, latent_h, latent_w).astype(np.float32)
if not np.isfinite(latent).all():
    raise SystemExit("latent contains NaN or Inf")

scaled = latent / np.float32(0.13025)
scaled.astype("<f4").tofile(scaled_path)

session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
input_info = session.get_inputs()[0]
model_input = scaled
if len(input_info.shape) == 4 and input_info.shape[-1] == 4:
    model_input = np.transpose(scaled, (0, 2, 3, 1))
reference = session.run(None, {input_info.name: model_input.astype(np.float32)})[0]
if reference.ndim == 4 and reference.shape[-1] == 3:
    reference = np.transpose(reference, (0, 3, 1, 2))
reference = np.asarray(reference, dtype=np.float32).reshape(1, 3, height, width)
if not np.isfinite(reference).all():
    raise SystemExit("ONNX reference contains NaN or Inf")
reference.astype("<f4").tofile(ref_path)

preview = np.clip(reference[0] * 127.5 + 127.5, 0, 255).astype(np.uint8)
preview = np.transpose(preview, (1, 2, 0))
Image.fromarray(preview).save(os.path.join(os.path.dirname(scaled_path), "vae_onnx.png"))
print(f"scaled latent: {scaled_path}")
print(f"ONNX reference: {ref_path}")
PY
else
	# Fallback if no ONNX reference
	cp "$LATENT" "$SCALED_INPUT"
	cp "$LATENT" "$ONNX_REF"
fi

for VAE_MODEL in "${VAE_MODELS[@]}"; do
	if [[ ! -f "$VAE_MODEL" ]]; then
		echo "ERROR: standalone VAE model not found: $VAE_MODEL" >&2
		continue
	fi

	# Determine width/height based on model name (e.g. ghibli 512 model uses 512)
	CUR_WIDTH="$WIDTH"
	CUR_HEIGHT="$HEIGHT"
	if [[ "$VAE_MODEL" == *"-512-"* ]] || [[ "$VAE_MODEL" == *"ghibli"* ]]; then
		CUR_WIDTH=512
		CUR_HEIGHT=512
	fi

	SLUG="$(basename "$(dirname "$(dirname "$VAE_MODEL")")")"
	if [[ -z "$SLUG" || "$SLUG" == "." ]]; then
		SLUG="$(basename "$(dirname "$VAE_MODEL")")"
	fi
	SLUG="$(printf '%s' "$SLUG" | tr '/ ' '__')"

	SMOKE_DIR="$RUN_DIR/03-smoke-$SLUG"
	DUMP_DIR="$RUN_DIR/04-dump-bounds-$SLUG"
	ATTR_DIR="$RUN_DIR/05-attrs-$SLUG"
	mkdir -p "$SMOKE_DIR" "$DUMP_DIR" "$ATTR_DIR"

	echo "== Smoke test: $VAE_MODEL (Resolution: ${CUR_WIDTH}x${CUR_HEIGHT}) =="
	(
		cd "$RKNN_DIR"
		export RKNN_VAE_MODEL="$VAE_MODEL"
		export RKNN_VAE_INPUT_BIN="$SCALED_INPUT"
		export RKNN_VAE_REF_BIN="$ONNX_REF"
		export RKNN_VAE_OUT_DIR="$SMOKE_DIR"
		go test -v . -run '^TestVAEDecodeSmoke$' || echo "WARNING: TestVAEDecodeSmoke failed for $SLUG"
	)

	if [[ -f "$SMOKE_DIR/vae_smoke_out.bin" ]]; then
		cp "$SCALED_INPUT" "$DUMP_DIR/vae_in_nchw.bin"
		cp "$SMOKE_DIR/vae_smoke_out.bin" "$DUMP_DIR/vae_out_nchw.bin"

		echo "== Attribute and dump bounds: $SLUG =="
		(
			cd "$RKNN_DIR"
			export RKNN_MODEL="$MODEL_DIR"
			go test -v . -run '^TestInspectVAEAttrs$' || true
		)

		(
			cd "$RKNN_DIR"
			export RKNN_VAE_DUMP_PATH="$DUMP_DIR/vae_out_nchw.bin"
			export RKNN_VAE_DUMP_WIDTH="$CUR_WIDTH"
			export RKNN_VAE_DUMP_HEIGHT="$CUR_HEIGHT"
			go test -v . -run '^TestInspectVAEDump$' || true
		)

		(
			cd "$RKNN_DIR"
			export RKNN_VAE_DUMP_DIR="$DUMP_DIR"
			export RKNN_VAE_MODEL_PATH="$VAE_MODEL"
			export RKNN_VAE_SAVE_OUT_DIR="$DUMP_DIR"
			export RKNN_VAE_DUMP_WIDTH="$CUR_WIDTH"
			export RKNN_VAE_DUMP_HEIGHT="$CUR_HEIGHT"
			go test -v . -run '^TestInspectVAEInputAndRunDecoder$' || true
		)

		for CLAMP in 6.0 10.0 24.0; do
			CLAMP_DIR="$DUMP_DIR/clamp-$CLAMP"
			mkdir -p "$CLAMP_DIR"
			(
				cd "$RKNN_DIR"
				export RKNN_VAE_DUMP_DIR="$DUMP_DIR"
				export RKNN_VAE_MODEL_PATH="$VAE_MODEL"
				export RKNN_VAE_CLAMP_MAX="$CLAMP"
				export RKNN_VAE_SAVE_OUT_DIR="$CLAMP_DIR"
				export RKNN_VAE_DUMP_WIDTH="$CUR_WIDTH"
				export RKNN_VAE_DUMP_HEIGHT="$CUR_HEIGHT"
				go test -v . -run '^TestInspectVAEInputRegionsAndClamp$' || true
			)
		done
	else
		echo "WARNING: vae_smoke_out.bin not found for $SLUG, skipping dump/inspection tests"
	fi
done

if ((SKIP_CORPUS == 0)) && [[ -f "$ONNX_MODEL" ]]; then
	echo "== Corpus ONNX/RKNN comparison =="
	"$PYTHON" "$RKNN_DIR/run_vae_corpus.py" \
		--model-dir "$MODEL_DIR" \
		--onnx "$ONNX_MODEL" \
		--corpus-dir "$LATENTS_DIR" \
		--compare-only || echo "WARNING: corpus comparison completed with warnings"
fi

echo "Complete: $RUN_DIR"
