import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image

H, W = 1024, 1024  # adjust to your model's resolution
latents = np.fromfile("/export/data/3588-debugging/sdxl_diag/latents_final.bin", dtype=np.float32).reshape(1, 4, H // 8, W // 8)

# 1. Decode RKNN UNet's latents using a clean FP32 reference SDXL VAE
vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float32)
with torch.no_grad():
    img_tensor = vae.decode(torch.from_numpy(latents) / vae.config.scaling_factor).sample

img = ((img_tensor[0].permute(1, 2, 0).clamp(-1, 1) + 1.0) * 127.5).numpy().astype(np.uint8)
Image.fromarray(img).save("/export/data/3588-debugging/sdxl_diag/ref_vae_from_rknn_latents.png")
print("Saved ref_vae_from_rknn_latents.png")

