#!/usr/bin/env python3
import argparse
from pathlib import Path
from rkllm.api import RKLLM


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert a Hugging Face LLM to .rkllm format.")
    parser.add_argument("--model-dir", type=Path, required=True, help="Path to local Hugging Face model directory")
    parser.add_argument("--out-rkllm", type=Path, required=True, help="Output .rkllm file path")
    parser.add_argument("--target-platform", default="rk3588", help="Target Rockchip platform (default: rk3588)")
    parser.add_argument(
        "--quantized-dtype",
        default="w8a8",
        help="Quantization dtype for rkllm.build (e.g., w8a8, w4a16)",
    )
    parser.add_argument("--optimization-level", type=int, default=1, help="RKLLM optimization level (default: 1)")
    parser.add_argument("--no-quantize", action="store_true", help="Disable quantization during build")
    parser.add_argument(
        "--qdata",
        type=Path,
        default=None,
        help="Optional calibration JSON path (e.g., data_quant.json)",
    )
    parser.add_argument("--num-npu-core", type=int, default=3, help="Number of NPU cores to target (default: 3)")
    parser.add_argument("--max-context", type=int, default=16384, help="Maximum context length during RKLLM build (up to 16384, multiple of 32)",
)
    args = parser.parse_args()

    if not args.model_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {args.model_dir}")

    args.out_rkllm.parent.mkdir(parents=True, exist_ok=True)

    llm = RKLLM()
    try:
        ret = llm.load_huggingface(model=str(args.model_dir))
        if ret != 0:
            raise RuntimeError(f"load_huggingface failed with code {ret}")

        build_kwargs = {
            "do_quantization": not args.no_quantize,
            "optimization_level": args.optimization_level,
            "quantized_dtype": args.quantized_dtype,
            "target_platform": args.target_platform,
            "num_npu_core": args.num_npu_core,
            "max_context": args.max_context,
        }
        if args.qdata is not None:
            build_kwargs["qdata_path"] = str(args.qdata)

        ret = llm.build(**build_kwargs)
        if ret != 0:
            raise RuntimeError(f"llm.build failed with code {ret}")

        ret = llm.export_rkllm(str(args.out_rkllm))
        if ret != 0:
            raise RuntimeError(f"export_rkllm failed with code {ret}")

        print(f"Exported {args.out_rkllm}")
    finally:
        llm.release()


if __name__ == "__main__":
    main()

