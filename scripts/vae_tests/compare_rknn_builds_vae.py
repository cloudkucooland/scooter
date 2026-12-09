from pathlib import Path
import numpy as np

glitch_path = Path("/export/data/3588-debugging/vae-root-cause-test/cpu-real/real/rknn_nchw.bin")
clean_path = Path("/export/data/3588-debugging/vae-compare-danielferr85/vae_smoke_out.bin")
onnx_path = Path("/export/data/3588-debugging/vae-root-cause-test/cpu-real/real/onnx_cpu_nchw.bin")

for p in (glitch_path, clean_path, onnx_path):
    if not p.is_file():
        raise FileNotFoundError(f"Missing expected file: {p}")

g = np.fromfile(glitch_path, dtype="<f4").reshape(1, 3, 1024, 1024)
c = np.fromfile(clean_path, dtype="<f4").reshape(1, 3, 1024, 1024)
o = np.fromfile(onnx_path, dtype="<f4").reshape(1, 3, 1024, 1024)

diff = np.abs(g - c)
signed_diff = g - c

print("=== Global Diff: glitching (2.5.0) vs. danielferr85 (2.3.2) ===")
print(f"mean_abs={diff.mean():.6f}, rmse={np.sqrt((signed_diff ** 2).mean()):.6f}, max_abs={diff.max():.6f}")
for ch in range(3):
    ch_abs = diff[0, ch]
    ch_signed = signed_diff[0, ch]
    idx = np.unravel_index(np.argmax(ch_abs), ch_abs.shape)
    print(
        f"  c={ch}: mean_abs={ch_abs.mean():.6f}, bias={ch_signed.mean():+.6f}, "
        f"max_abs={ch_abs.max():.6f} at (y={idx[0]}, x={idx[1]}) "
        f"[glitch={g[0, ch, idx[0], idx[1]]:+.5f}, clean={c[0, ch, idx[0], idx[1]]:+.5f}]"
    )

print("\n=== Top-Left Region Check (y=0..32, x=0..128) ===")
tl_abs = diff[:, :, :32, :128]
tl_signed = signed_diff[:, :, :32, :128]
print(f"top-left (32x128): mean_abs={tl_abs.mean():.6f}, max_abs={tl_abs.max():.6f} (global mean_abs={diff.mean():.6f})")

# Check row-by-row mean_abs in top 32 rows for top-left x=0..128 vs full width x=0..1024
row_tl_mae = diff[0, :, :32, :128].mean(axis=(0, 2))
row_full_mae = diff[0, :, :32, :].mean(axis=(0, 2))
top_tl_rows = np.argsort(row_tl_mae)[::-1][:8]
print("Highest top-left (x<128) diff rows in y=0..31:")
for y in top_tl_rows:
    print(
        f"  y={y:2d}: tl_mae={row_tl_mae[y]:.6f}, full_row_mae={row_full_mae[y]:.6f}, "
        f"tl_signed_mean={tl_signed[:, :, y, :].mean():+.6f}"
    )

# Also check if top-left glitch appears when scaling/clamping to uint8 like image export
def to_u8(arr):
    # Standard [-1, 1] -> [0, 255] mapping; adjust if pipeline uses another scale
    return np.clip((arr * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)

u8_diff = np.abs(to_u8(g).astype(np.int16) - to_u8(c).astype(np.int16))
tl_u8 = u8_diff[0, :, :32, :128]
print(f"\nSimulated [-1,1]->[0..255] uint8 diff in top-left (32x128): mean={tl_u8.mean():.2f}, max={tl_u8.max()}")

