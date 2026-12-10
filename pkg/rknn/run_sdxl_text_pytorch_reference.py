#!/usr/bin/env python3
"""Run source SSD-1B CLIP encoders on saved RKNN tokenizer IDs."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer


CASES = ("positive", "negative")
ENCODERS = (
    ("clip1", "text_encoder", CLIPTextModel, 768),
    ("clip2", "text_encoder_2", CLIPTextModelWithProjection, 1280),
)


def save_tensor(path: Path, values: np.ndarray, expected_shape: tuple[int, ...]) -> None:
    if values.shape != expected_shape:
        raise ValueError(f"{path}: got shape {values.shape}, expected {expected_shape}")
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: contains non-finite values")
    values.astype("<f4", copy=False).tofile(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--diagnostics-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")

    output_dir = args.output_dir or args.diagnostics_dir / "source-vs-rknn"
    torch.set_num_threads(args.threads)
    tokenizers = {
        "clip1": CLIPTokenizer.from_pretrained(
            args.source_dir / "tokenizer", local_files_only=True
        ),
        "clip2": CLIPTokenizer.from_pretrained(
            args.source_dir / "tokenizer_2", local_files_only=True
        ),
    }
    tokenizer_validation = {}
    for role in CASES:
        case_dir = args.diagnostics_dir / role
        metadata = json.loads((case_dir / "tokenizer_and_stats.json").read_text())
        tokenizer_validation[role] = {}
        for key, token_key in (
            ("clip1", "text_encoder_token_ids"),
            ("clip2", "text_encoder_2_token_ids"),
        ):
            tokenizer = tokenizers[key]
            source_ids = tokenizer(
                metadata["prompt"],
                padding="max_length",
                max_length=77,
                truncation=True,
                return_tensors="pt",
            ).input_ids[0].tolist()
            rknn_ids = metadata[token_key]
            if source_ids != rknn_ids:
                mismatches = [
                    (i, source_id, rknn_id)
                    for i, (source_id, rknn_id) in enumerate(zip(source_ids, rknn_ids))
                    if source_id != rknn_id
                ]
                raise ValueError(f"{role}/{key}: source and RKNN token IDs differ: {mismatches[:10]}")
            tokenizer_validation[role][key] = {
                "match": True,
                "pad_token_id": int(tokenizer.pad_token_id),
            }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "source_tokenizer_validation.json").write_text(
        json.dumps(
            {
                "source_dir": str(args.source_dir),
                "cases": tokenizer_validation,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"source and RKNN token IDs match: {output_dir / 'source_tokenizer_validation.json'}", flush=True)

    for key, submodel, model_class, width in ENCODERS:
        model_path = args.source_dir / submodel
        model = model_class.from_pretrained(
            model_path,
            torch_dtype=torch.float32,
            local_files_only=True,
        ).eval()
        for role in CASES:
            case_dir = args.diagnostics_dir / role
            metadata = json.loads((case_dir / "tokenizer_and_stats.json").read_text())
            token_key = "text_encoder_token_ids" if key == "clip1" else "text_encoder_2_token_ids"
            input_ids = torch.tensor([metadata[token_key]], dtype=torch.long)
            with torch.inference_mode():
                outputs = model(input_ids, output_hidden_states=True)
                hidden = outputs.hidden_states[-2].squeeze(0).cpu().numpy()
                path = output_dir / role / f"pytorch_{key}_penultimate_hidden.bin"
                path.parent.mkdir(parents=True, exist_ok=True)
                save_tensor(path, hidden, (77, width))
                print(f"{role} {key} hidden saved: {path}", flush=True)

                if key == "clip2":
                    pooled = outputs.text_embeds.squeeze(0).cpu().numpy()
                    pooled_path = output_dir / role / "pytorch_pooled_embeds.bin"
                    save_tensor(pooled_path, pooled, (1280,))
                    print(f"{role} pooled embeddings saved: {pooled_path}", flush=True)
        del model
        gc.collect()


if __name__ == "__main__":
    main()
