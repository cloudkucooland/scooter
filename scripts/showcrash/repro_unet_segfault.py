#!/usr/bin/env python3
import argparse
import os
import platform
import sys
import traceback

import onnx
from rknn.api import RKNN


def print_env_info(onnx_path: str) -> None:
    print("=== Environment & Model Info ===", flush=True)
    print(f"Python: {sys.version.replace(os.linesep, ' ')}", flush=True)
    print(f"Platform: {platform.platform()} ({platform.machine()})", flush=True)
    print(f"ONNX file: {onnx_path} (exists={os.path.exists(onnx_path)})", flush=True)
    if os.path.exists(onnx_path):
        size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
        model = onnx.load(onnx_path, load_external_data=False)
        opsets = [(imp.domain or "ai.onnx", imp.version) for imp in model.opset_import]
        print(f"ONNX size: {size_mb:.2f} MiB | opsets: {opsets}", flush=True)
        inputs = []
        for inp in model.graph.input:
            dims = [
                d.dim_value if d.dim_value > 0 else d.dim_param
                for d in inp.type.tensor_type.shape.dim
            ]
            inputs.append(f"{inp.name}:{dims}")
        print(f"ONNX inputs: {', '.join(inputs)}", flush=True)

    try:
        import rknn

        ver = getattr(rknn, "__version__", "unknown")
        print(f"rknn module version attr: {ver}", flush=True)
    except Exception as exc:
        print(f"Could not read rknn version attr: {exc}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Minimal reproduction for RKNN-Toolkit2 2.5.0 UNet fuse_ops segfault."
    )
    parser.add_argument("--onnx", required=True, help="Path to UNet ONNX model")
    parser.add_argument("--out", required=True, help="Output path for .rknn model")
    parser.add_argument(
        "--target", default="rk3588", help="Target platform (default: rk3588)"
    )
    parser.add_argument(
        "--quantize",
        action="store_true",
        help="Enable quantization during build (default: False / fp16)",
    )
    args = parser.parse_args()

    print_env_info(args.onnx)

    rknn = RKNN(verbose=True)
    try:
        print("\n=== Step 1: rknn.config ===", flush=True)
        ret = rknn.config(
            target_platform=args.target,
        )
        print(f"rknn.config returned: {ret}", flush=True)
        if ret != 0:
            return 1

        print("\n=== Step 2: rknn.load_onnx ===", flush=True)
        ret = rknn.load_onnx(model=args.onnx)
        print(f"rknn.load_onnx returned: {ret}", flush=True)
        if ret != 0:
            return 1

        print("\n=== Step 3: rknn.build (expected crash during fuse_ops) ===", flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        ret = rknn.build(do_quantization=args.quantize)
        print(f"rknn.build returned: {ret}", flush=True)
        if ret != 0:
            return 1

        print("\n=== Step 4: rknn.export_rknn ===", flush=True)
        ret = rknn.export_rknn(args.out)
        print(f"rknn.export_rknn returned: {ret}", flush=True)
        if ret != 0:
            return 1

        print("Build succeeded without crash.", flush=True)
        return 0
    except Exception:
        print("\n=== Python Exception ===", flush=True)
        traceback.print_exc()
        return 1
    finally:
        try:
            rknn.release()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())

