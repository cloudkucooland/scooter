#!/usr/bin/env python3
"""Replay a Scooter LCM scheduler trace through Diffusers with the same noise."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from diffusers import LCMScheduler
import diffusers.schedulers.scheduling_lcm as lcm_module


def load_tensor(path: Path, elements: int) -> np.ndarray:
    tensor = np.fromfile(path, dtype="<f4")
    if tensor.size != elements:
        raise ValueError(f"{path} has {tensor.size} values; expected {elements}")
    return tensor


def tensor_metrics(actual: np.ndarray, expected: np.ndarray) -> dict:
    delta = actual.astype(np.float64) - expected.astype(np.float64)
    abs_delta = np.abs(delta)
    max_index = int(abs_delta.argmax())
    return {
        "mae": float(abs_delta.mean()),
        "rmse": float(np.sqrt(np.mean(delta * delta))),
        "max_abs": float(abs_delta[max_index]),
        "max_abs_index": max_index,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-dir", required=True, type=Path)
    parser.add_argument("--scheduler-config", required=True, type=Path)
    parser.add_argument("--max-abs-threshold", type=float, default=1e-4)
    args = parser.parse_args()

    with args.scheduler_config.open(encoding="utf-8") as file:
        config = json.load(file)
    scheduler = LCMScheduler.from_config(config)
    metadata_files = sorted(args.trace_dir.glob("step-*.json"))
    if not metadata_files:
        raise FileNotFoundError(f"no step metadata found in {args.trace_dir}")

    metadata = [json.loads(path.read_text(encoding="utf-8")) for path in metadata_files]
    steps = metadata[0]["steps"]
    if len(metadata) != steps:
        raise ValueError(f"trace has {len(metadata)} steps; metadata declares {steps}")
    scheduler.set_timesteps(steps)
    reference_timesteps = scheduler.timesteps.tolist()

    active_noise = None

    def replay_noise(shape, generator=None, device=None, dtype=None):
        if active_noise is None:
            raise RuntimeError("Diffusers requested noise for a step without a captured noise tensor")
        if int(np.prod(shape)) != active_noise.size:
            raise ValueError(f"noise tensor has {active_noise.size} values; requested shape is {tuple(shape)}")
        return torch.from_numpy(active_noise.copy()).reshape(shape).to(
            device=device or torch.device("cpu"), dtype=dtype or torch.float32
        )

    lcm_module.randn_tensor = replay_noise
    step_reports = []
    for expected_step, info in enumerate(metadata):
        if info["step"] != expected_step:
            raise ValueError(f"step metadata order mismatch: got {info['step']}, expected {expected_step}")
        if info["timestep"] != reference_timesteps[expected_step]:
            raise ValueError(
                f"step {expected_step} timestep mismatch: Scooter={info['timestep']} "
                f"Diffusers={reference_timesteps[expected_step]}"
            )

        prefix = args.trace_dir / f"step-{expected_step:02d}"
        elements = info["elements"]
        sample = load_tensor(prefix.with_name(prefix.name + "_sample.bin"), elements)
        model_output = load_tensor(prefix.with_name(prefix.name + "_model_output.bin"), elements)
        scooter_next = load_tensor(prefix.with_name(prefix.name + "_next_sample.bin"), elements)
        noise = load_tensor(prefix.with_name(prefix.name + "_noise.bin"), elements) if info["noise_used"] else None
        if info["noise_used"] != (expected_step < steps - 1):
            raise ValueError(f"step {expected_step} has inconsistent noise_used metadata")

        active_noise = noise
        output = scheduler.step(
            torch.from_numpy(model_output.copy()),
            info["timestep"],
            torch.from_numpy(sample.copy()),
        )
        active_noise = None

        source_next = output.prev_sample.detach().cpu().numpy().reshape(-1)
        source_path = prefix.with_name(prefix.name + "_source_next_sample.bin")
        source_next.astype("<f4").tofile(source_path)
        step_reports.append(
            {
                "step": expected_step,
                "timestep": info["timestep"],
                **tensor_metrics(scooter_next, source_next),
            }
        )

    max_abs = max(step["max_abs"] for step in step_reports)
    report = {
        "diffusers_version": __import__("diffusers").__version__,
        "scheduler_config": str(args.scheduler_config),
        "steps": steps,
        "timesteps": reference_timesteps,
        "max_abs_threshold": args.max_abs_threshold,
        "max_abs": max_abs,
        "passed": max_abs <= args.max_abs_threshold,
        "per_step": step_reports,
    }
    report_path = args.trace_dir / "source_scheduler_comparison.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(f"scheduler parity exceeded threshold; report: {report_path}")


if __name__ == "__main__":
    main()
