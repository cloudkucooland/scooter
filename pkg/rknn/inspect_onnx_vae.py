#!/usr/bin/env python3
"""
Inspect ONNX VAE decoder model structure, node types, GroupNorm patterns, and Conv padding attributes.
"""

import argparse
from pathlib import Path
import onnx


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect ONNX VAE decoder graph.")
    parser.add_argument(
        "--onnx",
        default="/home/scot/3588-stuff/src/onnx-lcm-ssd-1b/vae_decoder/model.onnx",
        help="Path to ONNX model",
    )
    args = parser.parse_args()

    model = onnx.load(args.onnx)
    graph = model.graph

    print(f"Model IR version: {model.ir_version}")
    print(f"Producer name: {model.producer_name}")
    print(f"Inputs: {[i.name for i in graph.input]}")
    print(f"Outputs: {[o.name for o in graph.output]}")
    print(f"Total nodes: {len(graph.node)}")

    op_counts = {}
    conv_pads = []
    norm_nodes = []

    for node in graph.node:
        op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1
        if node.op_type == "Conv":
            pads = [attr.ints for attr in node.attribute if attr.name == "pads"]
            if pads:
                conv_pads.append((node.name, pads[0]))
        if "norm" in node.name.lower() or "group" in node.name.lower() or node.op_type in ["BatchNormalization", "InstanceNormalization"]:
            norm_nodes.append((node.name, node.op_type))

    print("\nOp Type Counts:")
    for op, count in sorted(op_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"  {op}: {count}")

    print(f"\nNormalization / Group related nodes (total {len(norm_nodes)}):")
    for name, op in norm_nodes[:20]:
        print(f"  {name} ({op})")

    print(f"\nConvolution nodes with padding attributes (sample of {min(10, len(conv_pads))}/{len(conv_pads)}):")
    for name, pads in conv_pads[:10]:
        print(f"  {name}: pads={pads}")


if __name__ == "__main__":
    main()
