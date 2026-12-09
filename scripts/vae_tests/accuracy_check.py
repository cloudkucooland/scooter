import argparse
from pathlib import Path
import numpy as np
from rknn.api import RKNN


def parse_shape(spec: str) -> list[int]:
    return [int(x) for x in spec.split(",")]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run RKNN accuracy_analysis comparing an ONNX model against a built RKNN model."
    )
    parser.add_argument(
        "--onnx",
        required=True,
        help="Path to source ONNX model (e.g. .../vae_decoder/model.onnx)",
    )
    parser.add_argument(
        "--rknn",
        default="",
        help="Optional path to an existing .rknn model (loaded via load_rknn if --skip-build is set)",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Load --rknn directly with load_rknn() instead of building from --onnx",
    )
    parser.add_argument(
        "--input-bin",
        required=True,
        help="Path to raw float32 NCHW input binary (e.g. /export/data/3588-debugging/vae_input_nchw.bin)",
    )
    parser.add_argument(
        "--input-shape",
        default="1,4,128,128",
        help="Input tensor shape in NCHW order (default: 1,4,128,128)",
    )
    parser.add_argument(
        "--input-name",
        default="latent_sample",
        help="ONNX input tensor name (default: latent_sample)",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Directory for accuracy_analysis output files",
    )
    parser.add_argument(
        "--target",
        default="rk3588",
        help="RKNN target platform (default: rk3588)",
    )
    parser.add_argument(
        "--opt-level",
        type=int,
        default=2,
        help="RKNN optimization_level used during build (default: 2)",
    )
    args = parser.parse_args()

    shape = parse_shape(args.input_shape)
    expected_elems = int(np.prod(shape))

    raw = np.fromfile(args.input_bin, dtype="<f4")
    if raw.size != expected_elems:
        raise ValueError(
            f"Input binary {args.input_bin} has {raw.size} float32 elements, expected {expected_elems} for shape {shape}"
        )
    input_nchw = raw.reshape(shape)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npy_input = out_dir / "input_nchw.npy"
    np.save(npy_input, input_nchw)

    rknn = RKNN(verbose=True)
    try:
        ret = rknn.config(target_platform=args.target, optimization_level=args.opt_level)
        if ret != 0:
            raise RuntimeError(f"rknn.config failed: {ret}")

        if args.skip_build:
            if not args.rknn:
                raise ValueError("--rknn is required when --skip-build is set")
            ret = rknn.load_rknn(path=args.rknn)
            if ret != 0:
                raise RuntimeError(f"rknn.load_rknn failed: {ret}")
        else:
            ret = rknn.load_onnx(
                model=args.onnx,
                inputs=[args.input_name],
                input_size_list=[shape],
            )
            if ret != 0:
                raise RuntimeError(f"rknn.load_onnx failed: {ret}")

            ret = rknn.build(do_quantization=False)
            if ret != 0:
                raise RuntimeError(f"rknn.build failed: {ret}")

        ret = rknn.accuracy_analysis(
            inputs=[str(npy_input)],
            output_dir=str(out_dir),
        )
        if ret != 0:
            raise RuntimeError(f"rknn.accuracy_analysis failed: {ret}")

        print(f"accuracy_analysis finished; artifacts written to {out_dir}")
    finally:
        rknn.release()


if __name__ == "__main__":
    main()

