#!/usr/bin/env python3
"""
Upstream Bug Reproduction & Diagnostic Tool for RKNN VAE Decoder NPU vs. Simulator Divergence.
Runs NPU hardware inference, compares against ONNX reference, computes per-row DC bias spikes,
and generates a structured error report suitable for Rockchip / RKNN Toolkit2 bug reports.
"""

import argparse
from pathlib import Path
import numpy as np
from rknn.api import RKNN


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce NPU VAE banding bug and generate bug report.")
    parser.add_argument(
        "--rknn",
        default="/home/scot/3588-stuff/rknn-models/scooter-lcm-ssd-1b-3588/vae_decoder/model.rknn",
        help="Path to built .rknn model",
    )
    parser.add_argument(
        "--input-bin",
        default="/export/data/3588-debugging/vae_input_nchw.bin",
        help="Path to input float32 NCHW binary",
    )
    parser.add_argument(
        "--ref-bin",
        default="/export/data/3588-debugging/vae_onnx_ref_nchw.bin",
        help="Path to ONNX reference float32 NCHW binary",
    )
    parser.add_argument(
        "--target",
        default="rk3588",
        help="Target platform (default: rk3588)",
    )
    args = parser.parse_args()

    print(f"=== RKNN NPU Bug Reproduction Tool ===")
    print(f"Model: {args.rknn}")
    print(f"Input: {args.input_bin}")
    print(f"Reference: {args.ref_bin}")

    # Load input
    input_data = np.fromfile(args.input_bin, dtype="<f4")
    print(f"Loaded input tensor: {input_data.size} elements")

    rknn = RKNN(verbose=False)
    try:
        print(f"Loading RKNN model...")
        ret = rknn.load_rknn(args.rknn)
        if ret != 0:
            raise RuntimeError(f"load_rknn failed: {ret}")

        print(f"Initializing runtime for target {args.target}...")
        ret = rknn.init_runtime(target=args.target, core_mask=RKNN.NPU_CORE_0_1_2)
        if ret != 0:
            raise RuntimeError(f"init_runtime failed: {ret}")

        print(f"Running inference on NPU...")
        # VAE decoder expects NCHW or NHWC depending on model. Let's pass input as list of numpy arrays.
        # Reshape input to (1, 4, 128, 128)
        input_nchw = input_data.reshape(1, 4, 128, 128)
        outputs = rknn.inference(inputs=[input_nchw])
        if not outputs:
            raise RuntimeError("rknn.inference returned no outputs")

        got = outputs[0].flatten().astype(np.float32)
        print(f"Inference complete. Output shape: {outputs[0].shape}, elements: {got.size}")

        # Load reference
        want = np.fromfile(args.ref_bin, dtype="<f4")
        if got.size != want.size:
            raise ValueError(f"Size mismatch: got {got.size}, want {want.size}")

        diff = got - want
        abs_diff = np.abs(diff)

        max_abs = np.max(abs_diff)
        mean_abs = np.mean(abs_diff)
        rmse = np.sqrt(np.mean(diff ** 2))

        print(f"\n--- Bug Report Statistics ---")
        print(f"Max Absolute Error: {max_abs:.6f}")
        print(f"Mean Absolute Error: {mean_abs:.6f}")
        print(f"RMSE: {rmse:.6f}")

        channels, height, width = 3, 1024, 1024
        plane = height * width
        for c in range(channels):
            c_diff = diff[c * plane : (c + 1) * plane]
            c_bias = np.mean(c_diff)
            print(f"Channel c={c} bias: {c_bias:+.6f}")

        print("\nTop Row DC Bias Spikes (Banding Signature):")
        spikes = []
        for y in range(height):
            row_biases = [np.mean(diff[c * plane + y * width : c * plane + (y + 1) * width]) for c in range(channels)]
            avg_row_bias = np.mean(row_biases)
            if abs(avg_row_bias) > 0.08:
                spikes.append((y, avg_row_bias))

        # Sort by magnitude of bias
        spikes.sort(key=lambda x: abs(x[1]), reverse=True)
        for y, bias in spikes[:10]:
            print(f"  Row y={y:4d}: bias={bias:+.6f}")

    finally:
        rknn.release()


if __name__ == "__main__":
    main()
