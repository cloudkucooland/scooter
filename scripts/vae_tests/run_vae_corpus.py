#!/usr/bin/env python3
"""Capture a fixed SDXL latent corpus on RKNN and compare it with ONNX.

Full capture:
    python run_vae_corpus.py --model-dir /path/to/rknn-models \
        --onnx /path/to/vae_decoder/model.onnx --corpus-dir /export/data/3588-debugging/sdxl-vae-corpus

    Compare saved outputs without running the NPU again:
    python run_vae_corpus.py --model-dir unused --onnx /path/to/model.onnx \
        --corpus-dir /export/data/3588-debugging/sdxl-vae-corpus --compare-only --rknn-layout nchw
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path, help="complete RKNN SDXL pipeline directory")
    parser.add_argument("--onnx", required=True, type=Path, help="ONNX VAE decoder paired with the RKNN model")
    parser.add_argument("--corpus-dir", required=True, type=Path)
    parser.add_argument("--compare-only", action="store_true", help="skip NPU capture and compare an existing corpus")
    parser.add_argument(
        "--rknn-layout",
        choices=("auto", "nchw", "nhwc"),
        default="auto",
        help="raw RKNN output layout; auto reads case.json",
    )
    parser.add_argument("--reuse-references", action="store_true", help="reuse existing ONNX reference binaries")
    args = parser.parse_args()

    model_dir = args.model_dir.resolve()
    onnx_path = args.onnx.resolve()
    corpus_dir = args.corpus_dir.resolve()
    if not onnx_path.is_file():
        parser.error(f"ONNX model does not exist: {onnx_path}")
    if not args.compare_only:
        required = (
            "tokenizer/vocab.json",
            "tokenizer/merges.txt",
            "text_encoder/model.rknn",
            "text_encoder_2/model.rknn",
            "unet/model.rknn",
            "vae_decoder/model.rknn",
        )
        missing = [str(model_dir / relative) for relative in required if not (model_dir / relative).is_file()]
        if missing:
            parser.error("incomplete SDXL model directory; missing: " + ", ".join(missing))

        env = os.environ.copy()
        env["SDXL_MODEL_DIR"] = str(model_dir)
        env["SDXL_VAE_CORPUS_DIR"] = str(corpus_dir)
        subprocess.run(
            ["go", "test", "-v", ".", "-run", "^TestSDXLVAELatentCorpus$"],
            cwd=script_dir,
            env=env,
            check=True,
        )
    elif not corpus_dir.is_dir():
        parser.error(f"corpus directory does not exist: {corpus_dir}")

    compare_command = [
        sys.executable,
        str(script_dir / "compare_vae_corpus.py"),
        "--corpus-dir",
        str(corpus_dir),
        "--onnx",
        str(onnx_path),
        "--rknn-layout",
        args.rknn_layout,
    ]
    if args.reuse_references:
        compare_command.append("--reuse-references")
    subprocess.run(compare_command, check=True)


if __name__ == "__main__":
    main()
