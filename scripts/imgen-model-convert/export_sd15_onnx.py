import argparse
from pathlib import Path
import torch
from diffusers import StableDiffusionPipeline, AutoencoderKL, UNet2DConditionModel
from transformers import CLIPTextModel
import onnx


class TextEncoderWrapper(torch.nn.Module):
    def __init__(self, text_encoder: CLIPTextModel):
        super().__init__()
        self.text_encoder = text_encoder

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.text_encoder(input_ids, output_hidden_states=False)[0]


class UnetWrapper(torch.nn.Module):
    def __init__(self, unet: UNet2DConditionModel):
        super().__init__()
        self.unet = unet

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        out = self.unet(
            sample=sample,
            timestep=timestep,
            encoder_hidden_states=encoder_hidden_states,
            return_dict=False,
        )
        return out[0]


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
    parser = argparse.ArgumentParser(description="Export SD 1.5 pipeline to ONNX.")
    parser.add_argument(
        "--base-src",
        type=Path,
        required=True,
        help="Path to SD 1.5 Diffusers directory or safetensors checkpoint",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        required=True,
        help="Output ONNX staging directory",
    )
    parser.add_argument("--height", type=int, default=512, help="Target image height (e.g., 512)")
    parser.add_argument("--width", type=int, default=512, help="Target image width (e.g., 512)")
    parser.add_argument("--opset", type=int, default=14, help="ONNX opset version")
    parser.add_argument(
        "--subs",
        nargs="+",
        default=["text_encoder", "unet", "vae_decoder"],
        choices=["text_encoder", "unet", "vae_decoder"],
        help="Submodels to export",
    )
    args = parser.parse_args()

    dtype = torch.float32
    latent_h = args.height // 8
    latent_w = args.width // 8

    print(f"Loading SD 1.5 pipeline from {args.base_src}...")
    if args.base_src.is_file() or str(args.base_src).endswith(".safetensors") or str(args.base_src).endswith(".ckpt"):
        pipe = StableDiffusionPipeline.from_single_file(
            str(args.base_src),
            torch_dtype=dtype,
            safety_checker=None,
        )
    else:
        pipe = StableDiffusionPipeline.from_pretrained(
            str(args.base_src),
            torch_dtype=dtype,
            safety_checker=None,
        )

    if "text_encoder" in args.subs:
        print("[1/3] Exporting text_encoder...")
        te = TextEncoderWrapper(pipe.text_encoder)
        dummy_ids = torch.ones((1, 77), dtype=torch.int64)
        export_submodel(
            te,
            (dummy_ids,),
            ["input_ids"],
            ["last_hidden_state"],
            args.dst / "text_encoder" / "model.onnx",
            args.opset,
        )

    if "unet" in args.subs:
        print("[2/3] Exporting unet...")
        unet = UnetWrapper(pipe.unet)
        sample = torch.randn((1, 4, latent_h, latent_w), dtype=dtype)
        timestep = torch.tensor([1.0], dtype=dtype)
        encoder_hidden_states = torch.randn((1, 77, 768), dtype=dtype)
        export_submodel(
            unet,
            (sample, timestep, encoder_hidden_states),
            ["sample", "timestep", "encoder_hidden_states"],
            ["out_sample"],
            args.dst / "unet" / "model.onnx",
            args.opset,
        )

    if "vae_decoder" in args.subs:
        print("[3/3] Exporting vae_decoder...")
        vae_dec = VaeDecoderWrapper(pipe.vae)
        latent_in = torch.randn((1, 4, latent_h, latent_w), dtype=dtype)
        export_submodel(
            vae_dec,
            (latent_in,),
            ["latent_sample"],
            ["sample"],
            args.dst / "vae_decoder" / "model.onnx",
            args.opset,
        )

    print("Done exporting SD 1.5 to ONNX.")


if __name__ == "__main__":
    main()
