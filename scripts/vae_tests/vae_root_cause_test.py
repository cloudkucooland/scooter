#!/usr/bin/env python3
"""Compare PyTorch, ONNX CPU, and optionally RKNN VAE outputs on identical latents."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np


DEFAULT_CASES = (
    "real",
    "zero",
    "channel-constant",
    "impulse-row-63",
    "impulse-row-64",
    "impulse-top",
    "impulse-bottom",
)


def _layout_from_shape(shape: list, channels: int, label: str) -> str:
    if len(shape) != 4:
        raise ValueError(f"{label} must be rank 4, got {shape}")
    if shape[1] == channels:
        return "nchw"
    if shape[-1] == channels:
        return "nhwc"
    raise ValueError(f"cannot determine {label} layout from shape {shape}")


def _to_nchw(array: np.ndarray, channels: int, label: str, layout: str | None = None) -> np.ndarray:
    if array.ndim == 3:
        array = array[np.newaxis, ...]
    if array.ndim != 4 or array.shape[0] != 1:
        raise ValueError(f"{label} must have shape [1,C,H,W] or [1,H,W,C], got {array.shape}")
    if layout == "nhwc":
        array = np.transpose(array, (0, 3, 1, 2))
    elif layout is None:
        layout = _layout_from_shape(list(array.shape), channels, label)
        if layout == "nhwc":
            array = np.transpose(array, (0, 3, 1, 2))
    elif layout != "nchw":
        raise ValueError(f"unsupported {label} layout {layout!r}")
    return np.ascontiguousarray(array, dtype=np.float32)


def _sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<f4").tobytes()).hexdigest()


def _build_cases(names: list[str], input_path: Path | None, height: int, width: int) -> dict[str, np.ndarray]:
    cases: dict[str, np.ndarray] = {}
    allowed = set(DEFAULT_CASES)
    unknown = sorted(set(names) - allowed)
    if unknown:
        raise ValueError(f"unknown case(s): {', '.join(unknown)}")
    if "real" in names:
        if input_path is None:
            raise ValueError("--input-bin is required when the real case is selected")
        real = np.fromfile(input_path, dtype="<f4")
        expected = 4 * height * width
        if real.size != expected:
            raise ValueError(f"{input_path}: contains {real.size} float32 values; expected {expected}")
        cases["real"] = real.reshape(1, 4, height, width)

    if "zero" in names:
        cases["zero"] = np.zeros((1, 4, height, width), dtype=np.float32)
    if "channel-constant" in names:
        cases["channel-constant"] = np.broadcast_to(
            np.array([-0.75, -0.25, 0.25, 0.75], dtype=np.float32).reshape(1, 4, 1, 1),
            (1, 4, height, width),
        ).copy()

    impulse_rows = {
        "impulse-row-63": min(63, height - 1),
        "impulse-row-64": min(64, height - 1),
        "impulse-top": 0,
        "impulse-bottom": height - 1,
    }
    for name, row in impulse_rows.items():
        if name in names:
            impulse = np.zeros((1, 4, height, width), dtype=np.float32)
            impulse[0, 0, row, width // 2] = 1.0
            cases[name] = impulse
    return cases


def _stats(got: np.ndarray, want: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
    if got.shape != want.shape:
        raise ValueError(f"tensor shape mismatch: got {got.shape}, want {want.shape}")
    diff = got.astype(np.float64) - want.astype(np.float64)
    abs_diff = np.abs(diff)
    row_bias = diff.mean(axis=(0, 1, 3))
    col_bias = diff.mean(axis=(0, 1, 2))
    result = {
        "shape_nchw": list(got.shape),
        "max_abs": float(abs_diff.max()),
        "mean_abs": float(abs_diff.mean()),
        "rmse": float(np.sqrt(np.mean(diff * diff))),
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
    return result, row_bias, col_bias


def _save_float32(path: Path, array: np.ndarray) -> None:
    np.ascontiguousarray(array, dtype="<f4").tofile(path)


def _save_residual_map(path: Path, row_bias: np.ndarray, col_bias: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("axis", "index", "mean_signed_residual"))
        writer.writerows(("row", index, value) for index, value in enumerate(row_bias))
        writer.writerows(("column", index, value) for index, value in enumerate(col_bias))


def _run_go_rknn(model_path: Path, input_path: Path, output_dir: Path, output_shape: list) -> np.ndarray:
    env = os.environ.copy()
    env.update(
        {
            "RKNN_VAE_MODEL": str(model_path),
            "RKNN_VAE_INPUT_BIN": str(input_path),
            "RKNN_VAE_OUT_DIR": str(output_dir),
        }
    )
    result = subprocess.run(
        ["go", "test", "-count=1", "-v", ".", "-run", "^TestVAEDecodeSmoke$"],
        cwd=Path(__file__).resolve().parent,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Go RKNN smoke test failed (exit {result.returncode}):\n{result.stdout}\n{result.stderr}"
        )
    layout_match = re.search(r"OUT\[0\].*?fmt=(NCHW|NHWC)", result.stdout)
    if layout_match is None:
        raise RuntimeError(f"could not determine RKNN output layout from Go test output:\n{result.stdout}")
    raw_path = output_dir / "vae_smoke_out.bin"
    if not raw_path.is_file():
        raise FileNotFoundError(f"Go RKNN smoke test did not produce {raw_path}")
    values = np.fromfile(raw_path, dtype="<f4")
    if any(not isinstance(dim, int) for dim in output_shape):
        raise ValueError(f"ONNX output dimensions must be static for RKNN comparison: {output_shape}")
    values = values.reshape(output_shape)
    return _to_nchw(values, 3, "RKNN output", layout_match.group(1).lower())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", required=True, type=Path, help="ONNX VAE decoder model")
    parser.add_argument(
        "--vae-dir",
        required=True,
        type=Path,
        help="Local Diffusers VAE directory used to export this ONNX model",
    )
    parser.add_argument("--input-bin", type=Path, help="Exact float32 NCHW input saved by TestVAEDecodeSmoke")
    parser.add_argument("--rknn-model", type=Path, help="Optional RKNN model for hardware comparison via Go runtime")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--reuse-cpu-references",
        action="store_true",
        help="reuse matching PyTorch/ONNX outputs already saved in --output-dir",
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        default=list(DEFAULT_CASES),
        choices=DEFAULT_CASES,
        help="Input cases to run; 'real' uses --input-bin",
    )
    parser.add_argument("--cpu-mae-tolerance", type=float, default=1e-4)
    parser.add_argument("--cpu-max-tolerance", type=float, default=1e-2)
    args = parser.parse_args()

    if not args.onnx.is_file():
        parser.error(f"ONNX model not found: {args.onnx}")
    if not args.vae_dir.is_dir():
        parser.error(f"VAE directory not found: {args.vae_dir}")
    if args.input_bin is not None and not args.input_bin.is_file():
        parser.error(f"input binary not found: {args.input_bin}")
    if not args.cases:
        parser.error("select at least one case")
    if args.cpu_mae_tolerance < 0 or args.cpu_max_tolerance < 0:
        parser.error("CPU tolerances must be non-negative")
    if "real" in args.cases and args.input_bin is None:
        parser.error("--input-bin is required when 'real' is selected")

    try:
        import onnxruntime as ort
    except ImportError as exc:
        parser.error(f"ONNX Runtime is required: {exc}")
    if args.reuse_cpu_references:
        report_path = args.output_dir / "root_cause_metrics.json"
        if not report_path.is_file():
            parser.error(f"--reuse-cpu-references requires an existing report: {report_path}")
        previous_report = json.loads(report_path.read_text(encoding="utf-8"))
        if previous_report.get("onnx_model") != str(args.onnx.resolve()):
            parser.error("existing CPU outputs were generated from a different ONNX model")
        if previous_report.get("vae_checkpoint") != str(args.vae_dir.resolve()):
            parser.error("existing CPU outputs were generated from a different VAE checkpoint path")
        previous_cases = previous_report.get("cases", {})
    else:
        previous_report = None
        previous_cases = {}
        try:
            import safetensors.torch
            import torch
            from diffusers import AutoencoderKL
        except ImportError as exc:
            parser.error(f"PyTorch and Diffusers are required: {exc}")

    session = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    if len(session.get_inputs()) != 1 or len(session.get_outputs()) != 1:
        parser.error("expected an ONNX decoder with exactly one input and one output")
    model_input = session.get_inputs()[0]
    model_output = session.get_outputs()[0]
    input_layout = _layout_from_shape(model_input.shape, 4, "ONNX input")
    input_shape = list(model_input.shape)
    if any(not isinstance(dim, int) for dim in input_shape):
        parser.error(f"ONNX input dimensions must be static for this harness: {input_shape}")
    if input_layout == "nchw":
        batch, channels, height, width = input_shape
    else:
        batch, height, width, channels = input_shape
    if batch != 1 or channels != 4:
        parser.error(f"expected a batch-1, four-channel VAE input, got {input_shape}")

    cases = _build_cases(args.cases, args.input_bin, height, width)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if not args.reuse_cpu_references:
        try:
            vae = AutoencoderKL.from_pretrained(
                str(args.vae_dir),
                local_files_only=True,
                torch_dtype=torch.float32,
            )
        except Exception as exc:
            parser.error(f"could not load local VAE checkpoint {args.vae_dir}: {exc}")
        vae.eval()

    if args.rknn_model is not None:
        if not args.rknn_model.is_file():
            parser.error(f"RKNN model not found: {args.rknn_model}")

    summary = {
        "onnx_model": str(args.onnx.resolve()),
        "vae_checkpoint": str(args.vae_dir.resolve()),
        "rknn_model": str(args.rknn_model.resolve()) if args.rknn_model else None,
        "input_contract": {
            "name": model_input.name,
            "shape": input_shape,
            "layout": input_layout,
            "scaling_applied_by_harness": False,
        },
        "output_contract": {"name": model_output.name, "shape": model_output.shape},
        "cases": {},
    }
    print(f"ONNX input: {model_input.name} {input_shape} ({input_layout}); no latent scaling is applied")
    print(f"PyTorch checkpoint: {args.vae_dir}")

    for case_name, latent_nchw in cases.items():
        case_dir = args.output_dir / case_name
        case_dir.mkdir(parents=True, exist_ok=True)
        _save_float32(case_dir / "input_nchw.bin", latent_nchw)
        input_hash = _sha256(latent_nchw)
        print(f"\n[{case_name}] input_sha256={input_hash}")

        if previous_report is not None:
            previous_case = previous_cases.get(case_name)
            if previous_case is None or previous_case.get("input_sha256") != input_hash:
                parser.error(f"no matching saved CPU outputs for case {case_name}")
            cpu_outputs = {}
            for backend in ("pytorch", "onnx_cpu"):
                saved_path = case_dir / f"{backend}_nchw.bin"
                output_shape = previous_case["outputs"][backend]["shape"]
                saved_values = np.fromfile(saved_path, dtype="<f4")
                if saved_values.size != int(np.prod(output_shape)):
                    parser.error(f"saved {backend} output has unexpected size: {saved_path}")
                cpu_outputs[backend] = saved_values.reshape(output_shape)
            torch_out, onnx_out = cpu_outputs["pytorch"], cpu_outputs["onnx_cpu"]
        else:
            torch_in = torch.from_numpy(latent_nchw.copy())
            with torch.inference_mode():
                torch_out = vae.decode(torch_in, return_dict=False)[0].cpu().numpy()
            torch_out = _to_nchw(torch_out, 3, "PyTorch output")

            onnx_in = latent_nchw if input_layout == "nchw" else np.transpose(latent_nchw, (0, 2, 3, 1))
            onnx_raw = session.run([model_output.name], {model_input.name: onnx_in})[0]
            onnx_out = _to_nchw(onnx_raw, 3, "ONNX output")

        outputs = {"pytorch": torch_out, "onnx_cpu": onnx_out}
        if args.rknn_model is not None:
            outputs["rknn"] = _run_go_rknn(
                args.rknn_model,
                case_dir / "input_nchw.bin",
                case_dir / "rknn",
                list(model_output.shape),
            )

        case_result: dict = {
            "input_sha256": input_hash,
            "input_min": float(latent_nchw.min()),
            "input_max": float(latent_nchw.max()),
            "outputs": {},
            "comparisons": {},
        }
        for backend, output in outputs.items():
            if not np.isfinite(output).all():
                raise ValueError(f"{backend} output for {case_name} contains non-finite values")
            output_path = case_dir / f"{backend}_nchw.bin"
            _save_float32(output_path, output)
            case_result["outputs"][backend] = {
                "path": str(output_path),
                "shape": list(output.shape),
                "min": float(output.min()),
                "max": float(output.max()),
                "sha256": _sha256(output),
            }

        comparisons = [("pytorch", "onnx_cpu")]
        if "rknn" in outputs:
            comparisons.extend((("rknn", "onnx_cpu"), ("rknn", "pytorch")))
        for got_name, ref_name in comparisons:
            stats, row_bias, col_bias = _stats(outputs[got_name], outputs[ref_name])
            map_path = case_dir / f"residual_{got_name}_minus_{ref_name}.csv"
            _save_residual_map(map_path, row_bias, col_bias)
            stats["row_column_map"] = str(map_path)
            key = f"{got_name}_minus_{ref_name}"
            case_result["comparisons"][key] = stats
            print(
                f"  {key}: mean_abs={stats['mean_abs']:.6g} "
                f"max_abs={stats['max_abs']:.6g} rmse={stats['rmse']:.6g}"
            )
        summary["cases"][case_name] = case_result

    cpu_gate_passed = all(
        metrics["comparisons"]["pytorch_minus_onnx_cpu"]["mean_abs"] <= args.cpu_mae_tolerance
        and metrics["comparisons"]["pytorch_minus_onnx_cpu"]["max_abs"] <= args.cpu_max_tolerance
        for metrics in summary["cases"].values()
    )
    summary["cpu_reference_gate"] = {
        "passed": cpu_gate_passed,
        "mean_abs_tolerance": args.cpu_mae_tolerance,
        "max_abs_tolerance": args.cpu_max_tolerance,
    }
    report_path = args.output_dir / "root_cause_metrics.json"
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nCPU reference gate: {'PASS' if cpu_gate_passed else 'FAIL'}")
    print(f"Wrote {report_path}")
    return 0 if cpu_gate_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
