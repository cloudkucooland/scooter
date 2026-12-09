import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image

latent_path = "/export/data/3588-debugging/sdxl_diag/latents_final.bin"
out_path = "/export/data/3588-debugging/sdxl_diag/ref_vae_decoded.png"
ref_bin_path = "/export/data/3588-debugging/sdxl_diag/pytorch_vae_ref_nchw.bin"

# SDXL latent grid for 1024x1024 is 1x4x128x128
latents = np.fromfile(latent_path, dtype=np.float32).reshape(1, 4, 128, 128)

vae = AutoencoderKL.from_pretrained(
    "madebyollin/sdxl-vae-fp16-fix",
    torch_dtype=torch.float32,
)
vae.eval()

scale_factor = float(getattr(vae.config, "scaling_factor", 0.13025))
with torch.no_grad():
    x = torch.from_numpy(latents) / scale_factor
    decoded = vae.decode(x).sample

decoded.cpu().numpy().astype(np.float32).tofile(ref_bin_path)
print("Wrote binary", ref_bin_path)

rgb = (
    (decoded[0].permute(1, 2, 0).clamp(-1.0, 1.0) + 1.0) * 127.5
).to(torch.uint8).cpu().numpy()

Image.fromarray(rgb, mode="RGB").save(out_path)
print("Wrote", out_path)

