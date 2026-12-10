#!/usr/bin/env python3
"""Compare saved RKNN SDXL text tensors with the exported source ONNX encoders."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


TEXT_ENCODERS = {
    "clip1": {
        "model": "text_encoder",
        "output": "penultimate_hidden_state",
        "filename": "clip1_penultimate_hidden.bin",
        "width": 768,
    },
    "clip2": {
        "model": "text_encoder_2",
        "output": "penultimate_hidden_state",
        "filename": "clip2_penultimate_hidden.bin",
        "width": 1280,
    },
}


def load_f32(path: Path, expected_count: int) -> np.ndarray:
    values = np.fromfile(path, dtype="<f4")
    if values.size != expected_count:
        raise ValueError(f"{path}: got {values.size} float32 values, expected {expected_count}")
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: contains non-finite values")
    return values


def stats(values: np.ndarray) -> dict:
    return {
        "count": int(values.size),
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean(dtype=np.float64)),
        "std": float(values.std(dtype=np.float64)),
    }


def compare(
    got: np.ndarray,
    reference: np.ndarray,
    width: int,
    got_name: str = "rknn",
    reference_name: str = "source_onnx",
) -> dict:
    if got.shape != reference.shape:
        raise ValueError(f"shape mismatch: RKNN {got.shape}, source ONNX {reference.shape}")
    residual = got.astype(np.float64) - reference.astype(np.float64)
    absolute = np.abs(residual)
    max_index = int(np.argmax(absolute))
    return {
        "count": int(got.size),
        "max_abs": float(absolute[max_index]),
        "max_abs_flat_index": max_index,
        "max_abs_token": max_index // width,
        "max_abs_channel": max_index % width,
        "p99_abs": float(np.quantile(absolute, 0.99)),
        "count_abs_gt_0_1": int(np.count_nonzero(absolute > 0.1)),
        "mean_abs": float(absolute.mean()),
        "rmse": float(np.sqrt(np.mean(np.square(residual)))),
        got_name: stats(got),
        reference_name: stats(reference),
    }


def apply_clip1_overrides(hidden: np.ndarray, report: dict) -> np.ndarray:
    scale = float(report.get("clip1_scale") or 1.0)
    max_abs = float(report.get("clip1_max_abs") or 0.0)
    values = hidden * np.float32(scale)
    if max_abs > 0:
        values = np.clip(values, -max_abs, max_abs)
    return values


def build_conditioning(hidden1: np.ndarray, hidden2: np.ndarray) -> np.ndarray:
    return np.concatenate(
        [hidden1.reshape(77, 768), hidden2.reshape(77, 1280)], axis=1
    ).astype(np.float32, copy=False)


def validate_token_ids(ids1: np.ndarray, ids2: np.ndarray, eos_id: int, pad_id2: int) -> bool:
    first = ids1.reshape(-1)
    second = ids2.reshape(-1)
    eos1 = np.flatnonzero(first[1:] == eos_id)
    eos2 = np.flatnonzero(second[1:] == eos_id)
    if first.size != 77 or second.size != 77 or not eos1.size or not eos2.size:
        raise ValueError("token IDs must contain 77 entries with an EOS after BOS")
    eos1, eos2 = int(eos1[0] + 1), int(eos2[0] + 1)
    if eos1 != eos2 or not np.array_equal(first[: eos1 + 1], second[: eos2 + 1]):
        raise ValueError("encoder token IDs differ before or at EOS")
    if not np.all(first[eos1 + 1 :] == eos_id):
        raise ValueError("encoder 1 padding is not EOS")
    if not np.all(second[eos2 + 1 :] == pad_id2):
        raise ValueError("encoder 2 padding is not pad ID 0")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx-dir", type=Path, required=True)
    parser.add_argument("--rknn-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--pytorch-source-dir",
        type=Path,
        help="Checkpoint directory used to generate any pytorch_*.bin reference tensors",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "onnx_dir": str(args.onnx_dir),
        "rknn_dir": str(args.rknn_dir),
        "pytorch_source_dir": str(args.pytorch_source_dir) if args.pytorch_source_dir else None,
        "onnx_models": {},
        "cases": {},
    }
    tokenizer_validation_path = args.output_dir / "source_tokenizer_validation.json"
    if tokenizer_validation_path.is_file():
        result["source_tokenizer_validation"] = json.loads(
            tokenizer_validation_path.read_text()
        )
    sessions = {}
    for key, spec in TEXT_ENCODERS.items():
        model_path = args.onnx_dir / spec["model"] / "model.onnx"
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        sessions[key] = ort.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"]
        )
        result["onnx_models"][key] = {
            "path": str(model_path),
            "sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            "input": sessions[key].get_inputs()[0].name,
            "output": spec["output"],
        }

    for role in ("positive", "negative"):
        case_dir = args.rknn_dir / role
        out_case_dir = args.output_dir / role
        out_case_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = case_dir / "tokenizer_and_stats.json"
        metadata = json.loads(metadata_path.read_text())
        ids1 = np.asarray(metadata["text_encoder_token_ids"], dtype=np.int64).reshape(1, 77)
        ids2 = np.asarray(metadata["text_encoder_2_token_ids"], dtype=np.int64).reshape(1, 77)
        active_tokens_match = validate_token_ids(ids1, ids2, eos_id=49407, pad_id2=0)

        source = {}
        case_result = {
            "prompt": metadata["prompt"],
            "active_token_ids_match": active_tokens_match,
            "clip1_scale": metadata.get("clip1_scale"),
            "clip1_max_abs": metadata.get("clip1_max_abs"),
            "outputs": {},
        }
        for key, spec in TEXT_ENCODERS.items():
            input_ids = ids1 if key == "clip1" else ids2
            session = sessions[key]
            output = session.run(
                [spec["output"]],
                {session.get_inputs()[0].name: input_ids},
            )[0]
            values = np.asarray(output, dtype=np.float32).reshape(-1)
            if not np.isfinite(values).all():
                raise ValueError(f"{role}/{key}: source ONNX output contains non-finite values")
            source[key] = values
            np.asarray(values, dtype="<f4").tofile(
                out_case_dir / f"source_{spec['filename']}"
            )
            rknn = load_f32(case_dir / spec["filename"], values.size)
            output_comparison = {
                "rknn_vs_source_onnx": compare(rknn, values, spec["width"])
            }
            pytorch_path = out_case_dir / f"pytorch_{spec['filename']}"
            if pytorch_path.is_file():
                pytorch = load_f32(pytorch_path, values.size)
                output_comparison["pytorch_vs_source_onnx"] = compare(
                    pytorch,
                    values,
                    spec["width"],
                    got_name="source_pytorch",
                )
                output_comparison["rknn_vs_source_pytorch"] = compare(
                    rknn,
                    pytorch,
                    spec["width"],
                    reference_name="source_pytorch",
                )
                source[key + "_pytorch"] = pytorch
            case_result["outputs"][key] = output_comparison

        pooled = sessions["clip2"].run(
            ["text_embeds"],
            {sessions["clip2"].get_inputs()[0].name: ids2},
        )[0]
        pooled = np.asarray(pooled, dtype=np.float32).reshape(-1)
        if pooled.size != 1280 or not np.isfinite(pooled).all():
            raise ValueError(f"{role}: invalid source ONNX pooled embedding output")
        np.asarray(pooled, dtype="<f4").tofile(out_case_dir / "source_pooled_embeds.bin")
        rknn_pooled = load_f32(case_dir / "pooled_embeds.bin", pooled.size)
        pooled_comparison = {
            "rknn_vs_source_onnx": compare(rknn_pooled, pooled, 1280)
        }
        pytorch_pooled_path = out_case_dir / "pytorch_pooled_embeds.bin"
        if pytorch_pooled_path.is_file():
            pytorch_pooled = load_f32(pytorch_pooled_path, pooled.size)
            pooled_comparison["pytorch_vs_source_onnx"] = compare(
                pytorch_pooled, pooled, 1280, got_name="source_pytorch"
            )
            pooled_comparison["rknn_vs_source_pytorch"] = compare(
                rknn_pooled, pytorch_pooled, 1280, reference_name="source_pytorch"
            )
        case_result["outputs"]["pooled_embeds"] = pooled_comparison

        source_clip1 = apply_clip1_overrides(source["clip1"], metadata)
        source_conditioning = build_conditioning(source_clip1, source["clip2"])
        rknn_conditioning = load_f32(case_dir / "conditioning_embeds.bin", source_conditioning.size)
        np.asarray(source_conditioning, dtype="<f4").tofile(
            out_case_dir / "source_conditioning_embeds.bin"
        )
        conditioning_comparison = {
            "rknn_vs_source_onnx": compare(
                rknn_conditioning, source_conditioning.reshape(-1), 2048
            )
        }
        if "clip1_pytorch" in source and "clip2_pytorch" in source:
            pytorch_conditioning = build_conditioning(
                apply_clip1_overrides(source["clip1_pytorch"], metadata),
                source["clip2_pytorch"],
            ).reshape(-1)
            conditioning_comparison["rknn_vs_source_pytorch"] = compare(
                rknn_conditioning,
                pytorch_conditioning,
                2048,
                reference_name="source_pytorch",
            )
            conditioning_comparison["pytorch_vs_source_onnx"] = compare(
                pytorch_conditioning,
                source_conditioning.reshape(-1),
                2048,
                got_name="source_pytorch",
            )
        case_result["outputs"]["conditioning_embeds"] = conditioning_comparison
        result["cases"][role] = case_result

    report_path = args.output_dir / "source_vs_rknn_text_report.json"
    report_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"saved report: {report_path}")


if __name__ == "__main__":
    main()
