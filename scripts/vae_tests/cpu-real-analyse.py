from pathlib import Path
import numpy as np

base = Path("/export/data/3588-debugging/vae-root-cause-test/cpu-real/real")
shape = (1, 3, 1024, 1024)

pt = np.fromfile(base / "pytorch_nchw.bin", dtype="<f4").reshape(shape)
onnx = np.fromfile(base / "onnx_cpu_nchw.bin", dtype="<f4").reshape(shape)
rknn = np.fromfile(base / "rknn_nchw.bin", dtype="<f4").reshape(shape)

diff = pt - onnx
abs_diff = np.abs(diff)

flat_idx = int(np.argmax(abs_diff))

_, c_max, y_max, x_max = np.unravel_index(flat_idx, shape)
print(
    f"Max |pt - onnx| = {abs_diff[0, c_max, y_max, x_max]:.6f} "
    f"at c={c_max}, y={y_max}, x={x_max}"
)
print(
    f"  pt={pt[0, c_max, y_max, x_max]:.6f}, "
    f"onnx={onnx[0, c_max, y_max, x_max]:.6f}, "
    f"rknn={rknn[0, c_max, y_max, x_max]:.6f}"
)

# Top 10 largest point-wise |pt - onnx| locations
top_indices = np.argpartition(abs_diff.ravel(), -10)[-10:]
top_indices = top_indices[np.argsort(abs_diff.ravel()[top_indices])[::-1]]
print("\nTop 10 |pt - onnx| points (c, y, x):")
for idx in top_indices:
    _, c, y, x = np.unravel_index(int(idx), shape)
    print(f"  (c={c}, y={y:4d}, x={x:4d}): |diff|={abs_diff[0, c, y, x]:.6f} | pt={pt[0, c, y, x]:.6f} | onnx={onnx[0, c, y, x]:.6f}")

# Row mean_abs profile summary (averaged across channels and x)
row_mae = abs_diff[0].mean(axis=(0, 2))
top_rows = np.argsort(row_mae)[::-1][:10]
print("\nTop 10 rows by |pt - onnx| MAE:")
for y in top_rows:
    print(f"  row y={int(y):4d}: mae={row_mae[y]:.6f}, bias={diff[0, :, y, :].mean():+.6f}")
