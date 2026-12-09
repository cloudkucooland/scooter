from pathlib import Path
import numpy as np

base = Path("/export/data/3588-debugging/vae-root-cause-test/cpu-real/real")
shape = (1, 3, 1024, 1024)

onnx = np.fromfile(base / "onnx_cpu_nchw.bin", dtype="<f4").reshape(shape)[0]
pt = np.fromfile(base / "pytorch_nchw.bin", dtype="<f4").reshape(shape)[0]
rknn = np.fromfile(base / "rknn_nchw.bin", dtype="<f4").reshape(shape)[0]

for name, arr in [("onnx_cpu", onnx), ("pytorch", pt), ("rknn", rknn)]:
    r203 = arr[:, 203, :]
    r331 = arr[:, 331, :]
    d = r331 - r203
    print(f"=== {name}: row 331 minus row 203 ===")
    print(f"  overall: max_abs={np.abs(d).max():.6f}, mean_abs={np.abs(d).mean():.6f}, bias={d.mean():+.6f}")
    for c in range(3):
        print(
            f"  c={c}: max_abs={np.abs(d[c]).max():.6f}, "
            f"mean_abs={np.abs(d[c]).mean():.6f}, bias={d[c].mean():+.6f}"
        )
    print(
        f"  at x=1019..1020: r203={r203[:, 1019:1021].tolist()}, "
        f"r331={r331[:, 1019:1021].tolist()}"
    )

# Check if row 331 is closer to row 203 or to adjacent rows like 330/332
print("\n=== onnx_cpu neighbor check around row 331 ===")
for y_ref in (203, 330, 332):
    delta = onnx[:, 331, :] - onnx[:, y_ref, :]
    print(
        f"  onnx row 331 - row {y_ref:3d}: "
        f"max_abs={np.abs(delta).max():.6f}, mean_abs={np.abs(delta).mean():.6f}"
    )
