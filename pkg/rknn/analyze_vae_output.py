#!/usr/bin/env python3
"""
Analyze VAE output binary against reference binary (per-channel and per-row DC bias analysis).
Useful for diagnosing horizontal banding, striping, and DC offset spikes on NPU hardware.
"""

import argparse
from pathlib import Path
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze VAE output vs reference binary.")
    parser.add_argument("--got", required=True, help="Path to RKNN output float32 NCHW binary")
    parser.add_argument("--want", required=True, help="Path to ONNX reference float32 NCHW binary")
    parser.add_argument("--channels", type=int, default=3, help="Number of channels (default: 3)")
    parser.add_argument("--height", type=int, default=1024, help="Image height (default: 1024)")
    parser.add_argument("--width", type=int, default=1024, help="Image width (default: 1024)")
    args = parser.parse_args()

    got = np.fromfile(args.got, dtype="<f4")
    want = np.fromfile(args.want, dtype="<f4")

    expected_elems = args.channels * args.height * args.width
    if got.size != expected_elems or want.size != expected_elems:
        raise ValueError(
            f"Size mismatch: got {got.size}, want {want.size}, expected {expected_elems} for {args.channels}x{args.height}x{args.width}"
        )

    diff = got - want
    abs_diff = np.abs(diff)

    max_abs = np.max(abs_diff)
    mean_abs = np.mean(abs_diff)
    rmse = np.sqrt(np.mean(diff ** 2))

    print(f"Overall Stats: count={got.size} max_abs={max_abs:.6f} mean_abs={mean_abs:.6f} rmse={rmse:.6f}")

    plane = args.height * args.width
    for c in range(args.channels):
        c_got = got[c * plane : (c + 1) * plane]
        c_want = want[c * plane : (c + 1) * plane]
        c_diff = c_got - c_want
        c_abs = np.abs(c_diff)
        c_bias = np.mean(c_diff)
        c_mean_abs = np.mean(c_abs)
        c_rmse = np.sqrt(np.mean(c_diff ** 2))
        print(f"Channel c={c}: bias={c_bias:+.6f} max_abs={np.max(c_abs):.6f} mean_abs={c_mean_abs:.6f} rmse={c_rmse:.6f}")

    print("\nTop Row DC Bias Spikes (per row across all channels):")
    for y in range(args.height):
        row_biases = []
        for c in range(args.channels):
            row_slice = diff[c * plane + y * args.width : c * plane + (y + 1) * args.width]
            row_biases.append(np.mean(row_slice))
        avg_row_bias = np.mean(row_biases)
        if abs(avg_row_bias) > 0.05:  # threshold for significant DC bias spike
            print(f"  Row y={y:4d}: avg_bias={avg_row_bias:+.6f}")


if __name__ == "__main__":
    main()
