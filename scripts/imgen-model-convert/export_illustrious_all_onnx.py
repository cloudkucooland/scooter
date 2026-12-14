import argparse
from pathlib import Path
import torch
from diffusers import StableDiffusionXLPipeline, AutoencoderKL, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTextModelWithProjection
import onnx

class TextEncoder1Wrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        outputs = self.model(input_ids, output_hidden_states=True)
        return outputs.hidden_states[-2]


class TextEncoder2Wrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        outputs = self.model(input_ids, output_hidden_states=True)
        return outputs.text_embeds, outputs.hidden_states[-2]


class UnetWrapper(torch.nn.Module):
    """Wraps SDXL/Illustrious UNet with explicit positional/tensor args for static ONNX export."""
    def __init__(self, unet: UNet2DConditionModel):
        super().__init__()
        self.unet = unet

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        text_embeds: torch.Tensor,
        time_ids: torch.Tensor,
    ) -> torch.Tensor:
        added_cond_kwargs = {
            "text_embeds": text_embeds,
            "time_ids": time_ids,
        }
        out = self.unet(
            sample=sample,
            timestep=timestep,
            encoder_hidden_states=encoder_hidden_states,
            added_cond_kwargs=added_cond_kwargs,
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
    parser = argparse.ArgumentParser(description="Export Illustrious full pipeline to ONNX.")
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=Path("/home/scot/3588-stuff/src/Illustrious-VAE/Illustrioius-17.fp16.safetensors"),
        help="Path to Illustrious monolithic safetensors checkpoint",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=Path("/home/scot/3588-stuff/src/onnx-illustrious-xl"),
        help="Output ONNX staging directory",
    )
    parser.add_argument(
        "--diffusers-dst",
        type=Path,
        default=Path("/home/scot/3588-stuff/src/illustrious-xl"),
        help="Output unpacked diffusers model directory",
    )
    parser.add_argument("--height", type=int, default=1024, help="Target image height (e.g., 1024)")
    parser.add_argument("--width", type=int, default=1024, help="Target image width (e.g., 1024)")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    parser.add_argument(
        "--subs",
        nargs="+",
        default=["text_encoder", "text_encoder_2", "unet", "vae_decoder"],
        choices=["text_encoder", "text_encoder_2", "unet", "vae_decoder"],
        help="Submodels to export",
    )
    args = parser.parse_args()

    dtype = torch.float32
    latent_h = args.height // 8
    latent_w = args.width // 8

    print(f"Loading StableDiffusionXLPipeline from {args.ckpt}...")
    pipe = StableDiffusionXLPipeline.from_single_file(
        str(args.ckpt),
        torch_dtype=dtype,
        safety_checker=None,
    )

    # Optionally save unpacked diffusers pipeline components
    if args.diffusers_dst:
        print(f"Saving unpacked diffusers pipeline to {args.diffusers_dst}...")
        pipe.save_pretrained(str(args.diffusers_dst))

    if "text_encoder" in args.subs:
        print("[1/4] Exporting text_encoder...")
        te1 = TextEncoder1Wrapper(pipe.text_encoder)
        dummy_ids1 = torch.ones((1, 77), dtype=torch.int64)
        export_submodel(
            te1,
            (dummy_ids1,),
            ["input_ids"],
            ["penultimate_hidden_state"],
            args.dst / "text_encoder" / "model.onnx",
            args.opset,
        )

    if "text_encoder_2" in args.subs:
        print("[2/4] Exporting text_encoder_2...")
        te2 = TextEncoder2Wrapper(pipe.text_encoder_2)
        dummy_ids2 = torch.ones((1, 77), dtype=torch.int64)
        export_submodel(
            te2,
            (dummy_ids2,),
            ["input_ids"],
            ["text_embeds", "penultimate_hidden_state"],
            args.dst / "text_encoder_2" / "model.onnx",
            args.opset,
        )

    if "unet" in args.subs:
        print("[3/4] Exporting unet...")
        unet_raw = pipe.unet
        unet = UnetWrapper(unet_raw)

        cross_dim = unet_raw.config.cross_attention_dim
        sample = torch.randn((1, 4, latent_h, latent_w), dtype=dtype)
        timestep = torch.tensor([1.0], dtype=dtype)
        encoder_hidden_states = torch.randn((1, 77, cross_dim), dtype=dtype)
        text_embeds = torch.randn((1, 1280), dtype=dtype)
        time_ids = torch.tensor(
            [[float(args.height), float(args.width), 0.0, 0.0, float(args.height), float(args.width)]],
            dtype=dtype,
        )

        expected_add_dim = unet_raw.config.addition_time_embed_dim
        if expected_add_dim is not None and unet_raw.add_embedding is not None:
            in_feat = unet_raw.add_embedding.linear_1.in_features
            pooled_needed = in_feat - expected_add_dim * 6
            if pooled_needed > 0:
                text_embeds = torch.randn((1, pooled_needed), dtype=dtype)

        export_submodel(
            unet,
            (sample, timestep, encoder_hidden_states, text_embeds, time_ids),
            ["sample", "timestep", "encoder_hidden_states", "text_embeds", "time_ids"],
            ["out_sample"],
            args.dst / "unet" / "model.onnx",
            args.opset,
        )

    if "vae_decoder" in args.subs:
        print("[4/4] Exporting vae_decoder...")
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

    print("Done exporting Illustrious full pipeline to ONNX.")


if __name__ == "__main__":
    main()
