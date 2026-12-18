import argparse
from pathlib import Path
import torch
from diffusers import AutoencoderKL, UNet2DConditionModel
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
    """Wraps SDXL/SSD-1B UNet with explicit positional/tensor args for static ONNX export."""
    def __init__(self, unet: UNet2DConditionModel):
        super().__init__()
        self.unet = unet

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep_cond: torch.Tensor,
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
            timestep_cond=timestep_cond,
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


class VaeEncoderWrapper(torch.nn.Module):
    def __init__(self, vae: AutoencoderKL):
        super().__init__()
        self.vae = vae

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        return self.vae.encode(sample).latent_dist.mean * self.vae.config.scaling_factor


def inspect_onnx(path: Path) -> list[tuple[str, list[int | str]]]:
    model = onnx.load(str(path), load_external_data=False)
    inputs = [
        (
            inp.name,
            [d.dim_param if d.dim_param else d.dim_value for d in inp.type.tensor_type.shape.dim],
        )
        for inp in model.graph.input
    ]
    print(f"  Inputs for {path}: {inputs}")
    return inputs


def export_submodel(
    module: torch.nn.Module,
    dummy_args: tuple[torch.Tensor, ...],
    input_names: list[str],
    output_names: list[str],
    out_onnx: Path,
    opset: int,
) -> list[tuple[str, list[int | str]]]:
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
    return inspect_onnx(out_onnx)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SSD-1B + LCM-SSD-1B submodels to ONNX.")
    parser.add_argument(
        "--base-src",
        type=Path,
        default=Path("/home/scot/3588-stuff/src/segmind-SSD-1B"),
        help="Path to downloaded segmind/SSD-1B Diffusers directory",
    )
    parser.add_argument(
        "--lcm-unet-src",
        type=Path,
        default=Path("/home/scot/3588-stuff/src/latent-consistency-lcm-ssd-1b"),
        help="Path to downloaded latent-consistency/lcm-ssd-1b directory",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=Path("/home/scot/3588-stuff/onnx-lcm-ssd-1b"),
        help="Output ONNX staging directory",
    )
    parser.add_argument("--height", type=int, default=1024, help="Target image height (e.g., 1024)")
    parser.add_argument("--width", type=int, default=1024, help="Target image width (e.g., 1024)")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    parser.add_argument(
        "--subs",
        nargs="+",
        default=["text_encoder", "text_encoder_2", "unet", "vae_decoder", "vae_encoder"],
        choices=["text_encoder", "text_encoder_2", "unet", "vae_decoder", "vae_encoder"],
        help="Submodels to export",
    )
    args = parser.parse_args()

    dtype = torch.float32
    latent_h = args.height // 8
    latent_w = args.width // 8

    if "text_encoder" in args.subs:
        print("[1/4] Exporting text_encoder...")
        te1_raw = CLIPTextModel.from_pretrained(args.base_src / "text_encoder", torch_dtype=dtype)
        te1 = TextEncoder1Wrapper(te1_raw)
        dummy_ids1 = torch.ones((1, 77), dtype=torch.int64)
        export_submodel(
            te1,
            (dummy_ids1,),
            ["input_ids"],
            ["penultimate_hidden_state"],
            args.dst / "text_encoder" / "model.onnx",
            args.opset,
        )
        del te1, te1_raw

    if "text_encoder_2" in args.subs:
        print("[2/4] Exporting text_encoder_2...")
        te2_raw = CLIPTextModelWithProjection.from_pretrained(
            args.base_src / "text_encoder_2", torch_dtype=dtype
        )
        te2 = TextEncoder2Wrapper(te2_raw)
        dummy_ids2 = torch.ones((1, 77), dtype=torch.int64)
        export_submodel(
            te2,
            (dummy_ids2,),
            ["input_ids"],
            ["text_embeds", "penultimate_hidden_state"],
            args.dst / "text_encoder_2" / "model.onnx",
            args.opset,
        )
        del te2, te2_raw

    if "unet" in args.subs:
        print("[3/4] Exporting LCM unet...")
        # Load UNet from lcm-ssd-1b directory (falls back if loaded directly)
        unet_raw = UNet2DConditionModel.from_pretrained(args.lcm_unet_src, torch_dtype=dtype)
        unet = UnetWrapper(unet_raw)

        # SDXL/SSD-1B cross-attention dim is 2048 (768 from TE1 + 1280 from TE2)
        cross_dim = unet_raw.config.cross_attention_dim
        timestep_cond_dim = unet_raw.config.time_cond_proj_dim
        if timestep_cond_dim is None or timestep_cond_dim <= 0:
            raise ValueError(
                f"LCM UNet config must declare a positive time_cond_proj_dim; got {timestep_cond_dim!r}"
            )
        # Pooled projection dim is typically 1280 for SDXL/SSD-1B
        proj_dim = unet_raw.config.projection_class_embeddings_input_dim or 2816

        sample = torch.randn((1, 4, latent_h, latent_w), dtype=dtype)
        timestep = torch.tensor([1.0], dtype=dtype)
        encoder_hidden_states = torch.randn((1, 77, cross_dim), dtype=dtype)
        timestep_cond = torch.randn((1, timestep_cond_dim), dtype=dtype)
        text_embeds = torch.randn((1, 1280), dtype=dtype)
        time_ids = torch.tensor(
            [[float(args.height), float(args.width), 0.0, 0.0, float(args.height), float(args.width)]],
            dtype=dtype,
        )

        # Infer exact expected added_cond_kwargs["text_embeds"] size if needed
        expected_add_dim = unet_raw.config.addition_time_embed_dim
        if expected_add_dim is not None and unet_raw.add_embedding is not None:
            in_feat = unet_raw.add_embedding.linear_1.in_features
            pooled_needed = in_feat - expected_add_dim * 6
            if pooled_needed > 0:
                text_embeds = torch.randn((1, pooled_needed), dtype=dtype)

        onnx_inputs = export_submodel(
            unet,
            (sample, timestep, encoder_hidden_states, timestep_cond, text_embeds, time_ids),
            ["sample", "timestep", "encoder_hidden_states", "timestep_cond", "text_embeds", "time_ids"],
            ["out_sample"],
            args.dst / "unet" / "model.onnx",
            args.opset,
        )
        expected_names = [
            "sample", "timestep", "encoder_hidden_states", "timestep_cond", "text_embeds", "time_ids"
        ]
        if [name for name, _ in onnx_inputs] != expected_names:
            raise RuntimeError(f"LCM ONNX inputs {onnx_inputs!r} do not match {expected_names!r}")
        timestep_shape = dict(onnx_inputs)["timestep_cond"]
        if timestep_shape != [1, timestep_cond_dim]:
            raise RuntimeError(
                f"LCM timestep_cond ONNX shape {timestep_shape!r} != [1, {timestep_cond_dim}]"
            )
        (args.dst / "unet" / "config.json").write_text(
            (args.lcm_unet_src / "config.json").read_text()
        )
        del unet, unet_raw

    if "vae_decoder" in args.subs:
        print("Exporting vae_decoder...")
        vae_raw = AutoencoderKL.from_pretrained(args.base_src / "vae", torch_dtype=dtype)
        vae_dec = VaeDecoderWrapper(vae_raw)
        latent_in = torch.randn((1, 4, latent_h, latent_w), dtype=dtype)
        export_submodel(
            vae_dec,
            (latent_in,),
            ["latent_sample"],
            ["sample"],
            args.dst / "vae_decoder" / "model.onnx",
            args.opset,
        )

    if "vae_encoder" in args.subs:
        print("Exporting vae_encoder...")
        if 'vae_raw' not in locals():
            vae_raw = AutoencoderKL.from_pretrained(args.base_src / "vae", torch_dtype=dtype)
        vae_enc = VaeEncoderWrapper(vae_raw)
        sample_in = torch.randn((1, 3, args.height, args.width), dtype=dtype)
        export_submodel(
            vae_enc,
            (sample_in,),
            ["sample"],
            ["latent_sample"],
            args.dst / "vae_encoder" / "model.onnx",
            args.opset,
        )
        del vae_raw, vae_enc

    print("Done.")


if __name__ == "__main__":
    main()

