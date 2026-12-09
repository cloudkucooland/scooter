#!/usr/bin/env python3
"""Compare saved SDXL RKNN VAE outputs against ONNX for a fixed latent corpus."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


def _nchw(array: np.ndarray, channel_count: int, label: str) -> np.ndarray:
    if array.ndim != 4:
        raise ValueError(f"{label} must be rank 4, got shape {array.shape}")
    if array.shape[1] == channel_count:
        return array
    if array.shape[-1] == channel_count:
        return np.transpose(array, (0, 3, 1, 2))
    raise ValueError(f"{label} has no {channel_count}-channel axis: {array.shape}")


def _layout_from_model_shape(shape: list, channels: int, label: str) -> str:
    if len(shape) != 4:
        raise ValueError(f"{label} must be rank 4, got shape {shape}")
    if shape[1] == channels:
        return "nchw"
    if shape[-1] == channels:
        return "nhwc"
    raise ValueError(f"cannot determine {label} layout from shape {shape}")


def _stats(got: np.ndarray, want: np.ndarray) -> dict:
    diff = got.astype(np.float64) - want.astype(np.float64)
    absolute = np.abs(diff)
    row_bias = diff.mean(axis=(0, 1, 3))
    col_bias = diff.mean(axis=(0, 1, 2))
    got_image = _to_uint8(got)
    want_image = _to_uint8(want)
    image_diff = got_image.astype(np.int16) - want_image.astype(np.int16)
    image_abs = np.abs(image_diff)
    return {
        "shape_nchw": list(got.shape),
        "max_abs": float(absolute.max()),
        "mean_abs": float(absolute.mean()),
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "got_clipped_percent": float(100 * np.mean((got < -1) | (got > 1))),
        "reference_clipped_percent": float(100 * np.mean((want < -1) | (want > 1))),
        "rgb_mean_abs": float(image_abs.mean()),
        "rgb_rmse": float(np.sqrt(np.mean(image_diff.astype(np.float64) ** 2))),
        "rgb_exact_match_percent": float(100 * np.mean(image_diff == 0)),
        "channel_bias": [float(x) for x in diff.mean(axis=(0, 2, 3))],
        "largest_row_biases": [
            {"row": int(y), "bias": float(row_bias[y])}
            for y in np.argsort(np.abs(row_bias))[-8:][::-1]
        ],
        "largest_column_biases": [
            {"column": int(x), "bias": float(col_bias[x])}
            for x in np.argsort(np.abs(col_bias))[-8:][::-1]
        ],
    }


def _to_uint8(image: np.ndarray) -> np.ndarray:
    return np.clip(np.floor(image.astype(np.float64) * 127.5 + 128.0), 0, 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", required=True, type=Path)
    parser.add_argument("--onnx", required=True, type=Path, help="ONNX VAE decoder paired with the RKNN model")
    parser.add_argument("--vae-scale", type=float, default=0.13025, help="SDXL latent scaling factor")
    parser.add_argument(
        "--rknn-layout",
        choices=("auto", "nchw", "nhwc"),
        default="auto",
        help="Layout used by vae_raw_out.bin (auto reads case.json)",
    )
    parser.add_argument(
        "--reuse-references",
        action="store_true",
        help="reuse existing vae_onnx_ref.bin files instead of rerunning ONNX",
    )
    args = parser.parse_args()

    if args.vae_scale <= 0:
        parser.error("--vae-scale must be positive")
    if not args.corpus_dir.is_dir():
        parser.error(f"corpus directory does not exist: {args.corpus_dir}")
    if not args.onnx.is_file():
        parser.error(f"ONNX model does not exist: {args.onnx}")

    session = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    model_input = session.get_inputs()[0]
    input_layout = _layout_from_model_shape(model_input.shape, 4, "ONNX input")
    model_output = session.get_outputs()[0]
    _layout_from_model_shape(model_output.shape, 3, "ONNX output")

    cases = sorted(path.parent for path in args.corpus_dir.glob("*/latents_final.bin"))
    if not cases:
        parser.error(f"no */latents_final.bin corpus entries found in {args.corpus_dir}")

    results = {}
    for case_dir in cases:
        latent_path = case_dir / "latents_final.bin"
        rknn_path = case_dir / "vae_raw_out.bin"
        if not rknn_path.is_file():
            raise FileNotFoundError(f"missing RKNN output for {case_dir}: {rknn_path}")

        latent = np.fromfile(latent_path, dtype="<f4")
        if latent.size % 4:
            raise ValueError(f"{latent_path}: {latent.size} values is not divisible into 4 channels")
        spatial_size = latent.size // 4
        side = int(np.sqrt(spatial_size))
        if side * side != spatial_size:
            raise ValueError(f"{latent_path}: expected square SDXL latent, got {latent.size} values")
        latent = latent.reshape(1, 4, side, side)
        if not np.isfinite(latent).all():
            raise ValueError(f"{latent_path}: contains non-finite values")

        inverse_scale = np.float32(1.0) / np.float32(args.vae_scale)
        vae_input = latent * inverse_scale
        if input_layout == "nhwc":
            vae_input = np.transpose(vae_input, (0, 2, 3, 1))
        reference_path = case_dir / "vae_onnx_ref.bin"
        if args.reuse_references and reference_path.is_file():
            reference = np.fromfile(reference_path, dtype="<f4").reshape(1, 3, side * 8, side * 8)
        else:
            reference = session.run(None, {model_input.name: vae_input.astype(np.float32)})[0]
            reference = _nchw(reference, 3, "ONNX output")
            reference.astype("<f4").tofile(reference_path)

        raw_rknn = np.fromfile(rknn_path, dtype="<f4")
        expected = int(np.prod(reference.shape))
        if raw_rknn.size != expected:
            raise ValueError(f"{rknn_path}: {raw_rknn.size} values, expected {expected}")
        metadata_path = case_dir / "case.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
        rknn_layout = args.rknn_layout
        if rknn_layout == "auto":
            rknn_layout = metadata.get("rknn_output_layout")
            if rknn_layout not in ("nchw", "nhwc"):
                raise ValueError(f"{metadata_path} must specify rknn_output_layout when --rknn-layout=auto")
        if rknn_layout == "nhwc":
            got = raw_rknn.reshape(reference.shape[0], reference.shape[2], reference.shape[3], 3)
            got = np.transpose(got, (0, 3, 1, 2))
        else:
            got = raw_rknn.reshape(reference.shape)
        if not np.isfinite(got).all():
            raise ValueError(f"{rknn_path}: contains non-finite values")

        preview = np.transpose(_to_uint8(reference[0]), (1, 2, 0))
        Image.fromarray(preview).save(case_dir / "vae_onnx.png")
        results[case_dir.name] = {"metadata": metadata, **_stats(got, reference)}
        print(
            f"{case_dir.name}: max_abs={results[case_dir.name]['max_abs']:.6f} "
            f"mean_abs={results[case_dir.name]['mean_abs']:.6f} "
            f"rmse={results[case_dir.name]['rmse']:.6f} "
            f"clipped={results[case_dir.name]['got_clipped_percent']:.3f}% "
            f"rgb_mae={results[case_dir.name]['rgb_mean_abs']:.3f}"
        )

    report_path = args.corpus_dir / "corpus_metrics.json"
    report = {
        "onnx_model": str(args.onnx.resolve()),
        "vae_scale_factor": args.vae_scale,
        "rknn_layout": args.rknn_layout,
        "cases": results,
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote ONNX references and metrics to {report_path}")


if __name__ == "__main__":
    main()
