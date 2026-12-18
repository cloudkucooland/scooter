import argparse
from pathlib import Path
from rknn.api import RKNN


def parse_shape(spec: str) -> list[int]:
    return [int(x) for x in spec.split(",")]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True, help="Source ONNX model directory")
    parser.add_argument("--dst", required=True, help="Output RKNN model directory")
    parser.add_argument("--sub", required=True, choices=["text_encoder", "text_encoder_2", "unet", "vae_decoder", "vae_encoder"])
    parser.add_argument(
        "--input",
        action="append",
        default=[],
        help="name=d0,d1,d2,... (repeatable, in ONNX input order)",
    )
    args = parser.parse_args()

    src_onnx = Path(args.src) / args.sub / "model.onnx"
    out_dir = Path(args.dst) / args.sub
    out_dir.mkdir(parents=True, exist_ok=True)
    out_rknn = out_dir / "model.rknn"

    input_names: list[str] = []
    input_shapes: list[list[int]] = []
    for item in args.input:
        name, shape_str = item.split("=", 1)
        input_names.append(name)
        input_shapes.append(parse_shape(shape_str))

    rknn = RKNN(verbose=True)
    try:
        ret = rknn.config(target_platform="rk3588", optimization_level=3, single_core_mode=True)
        # ret = rknn.config(target_platform="rk3588", optimization_level=3, single_core_mode=False)
        if ret != 0:
            raise RuntimeError(f"rknn.config failed: {ret}")

        load_kwargs = {}
        if input_names:
            load_kwargs["inputs"] = input_names
            load_kwargs["input_size_list"] = input_shapes

        ret = rknn.load_onnx(model=str(src_onnx), **load_kwargs)
        if ret != 0:
            raise RuntimeError(f"rknn.load_onnx failed: {ret}")

        ret = rknn.build(do_quantization=False)
        if ret != 0:
            raise RuntimeError(f"rknn.build failed: {ret}")

        ret = rknn.export_rknn(str(out_rknn))
        if ret != 0:
            raise RuntimeError(f"rknn.export_rknn failed: {ret}")

        print(f"Exported {out_rknn}")
    finally:
        rknn.release()


if __name__ == "__main__":
    main()

