import argparse
from pathlib import Path
import torch
from diffusers import AutoencoderKL
import onnx

class VaeDecoderWrapper(torch.nn.Module):
    def __init__(self, vae: AutoencoderKL):
        super().__init__()
        self.vae = vae

    def forward(self, latent_sample: torch.Tensor) -> torch.Tensor:
        return self.vae.decode(latent_sample, return_dict=False)[0]


def inspect_onnx(path: Path) -> None:
    model = onnx.load(str(path), load_external_data=False)
    inputs = [
        (
            inp.name,
            [d.dim_param if d.dim_param else d.dim_value for d in inp.type.tensor_type.shape.dim],
        )
        for inp in model.graph.input
    ]
    print(f"  Inputs for {path}: {inputs}")


def export_submodel(
    module: torch.nn.Module,
    dummy_args: tuple[torch.Tensor, ...],
    input_names: list[str],
    output_names: list[str],
    out_onnx: Path,
    opset: int,
) -> None:
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    module.eval()
    with torch.no_grad():
        torch.onnx.export(
            module,
            dummy_args,
            str(out_onnx),
            input_names=input_names,
            output_names=output_names,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
    inspect_onnx(out_onnx)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export sdxl-vae-fp16-fix to ONNX.")
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=Path("/home/scot/3588-stuff/src/sdxl-vae-fp16-fix/sdxl_vae.safetensors"),
        help="Path to VAE safetensors checkpoint or directory",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=Path("/home/scot/3588-stuff/src/onnx-sdxl-vae-fp16-fix"),
        help="Output ONNX staging directory",
    )
    parser.add_argument(
        "--diffusers-dst",
        type=Path,
        default=Path("/home/scot/3588-stuff/src/diff-sdxl-vae-fp16-fix"),
        help="Output unpacked diffusers VAE model directory",
    )
    parser.add_argument("--height", type=int, default=1024, help="Target image height (e.g., 1024)")
    parser.add_argument("--width", type=int, default=1024, help="Target image width (e.g., 1024)")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    parser.add_argument(
        "--subs",
        nargs="+",
        default=["vae_decoder"],
        choices=["vae_decoder"],
        help="Submodels to export",
    )
    args = parser.parse_args()

    dtype = torch.float32
    latent_h = args.height // 8
    latent_w = args.width // 8

    print(f"Loading AutoencoderKL from {args.ckpt}...")
    if args.ckpt.is_dir():
        vae = AutoencoderKL.from_pretrained(str(args.ckpt), torch_dtype=dtype)
    else:
        vae = AutoencoderKL.from_single_file(str(args.ckpt), torch_dtype=dtype)

    if args.diffusers_dst:
        print(f"Saving unpacked diffusers VAE to {args.diffusers_dst}...")
        args.diffusers_dst.mkdir(parents=True, exist_ok=True)
        vae.save_pretrained(str(args.diffusers_dst))

    if "vae_decoder" in args.subs:
        print("Exporting vae_decoder...")
        vae_dec = VaeDecoderWrapper(vae)
        latent_in = torch.randn((1, 4, latent_h, latent_w), dtype=dtype)
        export_submodel(
            vae_dec,
            (latent_in,),
            ["latent_sample"],
            ["sample"],
            args.dst / "vae_decoder" / "model.onnx",
            args.opset,
        )

    print("Done exporting SDXL VAE-fp16-fix to ONNX.")


if __name__ == "__main__":
    main()
