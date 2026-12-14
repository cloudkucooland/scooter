#!/usr/bin/env python3
"""Compare one captured RKNN SDXL UNet result with a local Diffusers checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from diffusers import UNet2DConditionModel


def load_tensor(dump_dir: Path, name: str, shape: tuple[int, ...], dtype: str) -> torch.Tensor:
    path = dump_dir / f"{name}.f32"
    values = np.fromfile(path, dtype="<f4")
    expected = int(np.prod(shape))
    if values.size != expected:
        raise ValueError(f"{path}: {values.size} values, expected {expected} for shape {shape}")
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: contains non-finite values")
    if dtype == "FLOAT16":
        values = values.astype(np.float16).astype(np.float32)
    elif dtype != "FLOAT32":
        raise ValueError(f"unsupported RKNN input dtype {dtype!r} for {name}")
    return torch.from_numpy(values.reshape(shape).copy())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-unet", type=Path, required=True, help="Local Diffusers UNet checkpoint directory")
    parser.add_argument("--dump-dir", type=Path, required=True, help="RKNN_UNET_DUMP_DIR from one scooter run")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")

    metadata = json.loads((args.dump_dir / "metadata.json").read_text())
    height, width = metadata["latent_height"], metadata["latent_width"]
    model = UNet2DConditionModel.from_pretrained(
        args.source_unet,
        torch_dtype=torch.float32,
        local_files_only=True,
    ).eval()
    torch.set_num_threads(args.threads)

    dtype_by_name = metadata["input_types"]
    sample = load_tensor(args.dump_dir, "sample_nchw", (1, 4, height, width), dtype_by_name["sample"])
    hidden = load_tensor(
        args.dump_dir, "encoder_hidden_states", (1, 77, model.config.cross_attention_dim),
        dtype_by_name["encoder_hidden_states"],
    )
    pooled_width = model.config.projection_class_embeddings_input_dim
    pooled_width -= model.config.addition_time_embed_dim * 6
    pooled = load_tensor(args.dump_dir, "text_embeds", (1, pooled_width), dtype_by_name["text_embeds"])
    time_ids = load_tensor(args.dump_dir, "time_ids", (1, 6), dtype_by_name["time_ids"])
    timestep = torch.tensor([metadata["timestep"]], dtype=torch.float32)
    timestep_cond = None
    if metadata["has_timestep_cond"]:
        timestep_cond = load_tensor(
            args.dump_dir,
            "timestep_cond",
            (1, model.config.time_cond_proj_dim),
            dtype_by_name["timestep_cond"],
        )
    elif model.config.time_cond_proj_dim is not None:
        raise ValueError("checkpoint requires timestep_cond, but the RKNN dump has none")

    with torch.inference_mode():
        reference = model(
            sample=sample,
            timestep=timestep,
            encoder_hidden_states=hidden,
            timestep_cond=timestep_cond,
            added_cond_kwargs={"text_embeds": pooled, "time_ids": time_ids},
            return_dict=False,
        )[0].float().cpu().numpy()

    rknn = np.fromfile(args.dump_dir / "rknn_output_nchw.f32", dtype="<f4")
    if rknn.size != reference.size:
        raise ValueError(f"RKNN output has {rknn.size} values, reference has {reference.size}")
    rknn = rknn.reshape(reference.shape)
    if not np.isfinite(rknn).all() or not np.isfinite(reference).all():
        raise ValueError("RKNN or PyTorch output contains non-finite values")

    delta = rknn - reference
    denom = float(np.linalg.norm(reference.ravel()) * np.linalg.norm(rknn.ravel()))
    cosine = float(np.dot(reference.ravel(), rknn.ravel()) / denom) if denom else float("nan")
    metrics = {
        "source_unet": str(args.source_unet),
        "rknn_model": metadata["unet_model_path"],
        "step": metadata["step"],
        "timestep": metadata["timestep"],
        "elements": int(reference.size),
        "reference_mean": float(reference.mean()),
        "rknn_mean": float(rknn.mean()),
        "mae": float(np.mean(np.abs(delta))),
        "rmse": float(np.sqrt(np.mean(np.square(delta)))),
        "max_abs_error": float(np.max(np.abs(delta))),
        "cosine_similarity": cosine,
    }
    (args.dump_dir / "comparison.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
