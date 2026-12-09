#!/usr/bin/env python3
"""Compare PyTorch and ONNX CPU at corresponding VAE decoder boundaries."""

import argparse
import json
from pathlib import Path
import re

import numpy as np


def _node_map(graph) -> dict[str, object]:
    return {output: node for node in graph.node for output in node.output}


def _find_node(graph, name: str):
    return next((node for node in graph.node if node.name == name), None)


def _numpy_output(output) -> np.ndarray:
    if isinstance(output, (tuple, list)):
        output = output[0]
    return output.detach().cpu().numpy()


def _stats(pt: np.ndarray, onnx: np.ndarray) -> dict:
    if pt.shape != onnx.shape:
        raise ValueError(f"boundary shape mismatch: PyTorch {pt.shape}, ONNX {onnx.shape}")
    delta = pt.astype(np.float64) - onnx.astype(np.float64)
    absolute = np.abs(delta)
    peak = np.unravel_index(int(np.argmax(absolute)), absolute.shape)
    return {
        "shape": list(pt.shape),
        "pytorch_min": float(pt.min()),
        "pytorch_max": float(pt.max()),
        "onnx_min": float(onnx.min()),
        "onnx_max": float(onnx.max()),
        "mean_abs": float(absolute.mean()),
        "rmse": float(np.sqrt(np.mean(delta * delta))),
        "p99_abs": float(np.percentile(absolute, 99)),
        "max_abs": float(absolute[peak]),
        "max_abs_index": [int(i) for i in peak],
        "fraction_abs_gt_1e-4": float(np.mean(absolute > 1e-4)),
        "fraction_abs_gt_1e-2": float(np.mean(absolute > 1e-2)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", required=True, type=Path)
    parser.add_argument("--vae-dir", required=True, type=Path)
    parser.add_argument("--input-bin", required=True, type=Path, help="NCHW float32 tensor")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--stop-at-first", action="store_true", help="stop after first boundary over tolerance")
    parser.add_argument(
        "--detail-up-block",
        type=int,
        choices=(0, 1, 2, 3),
        help="also compare each residual output and the first residual's norm1/norm2",
    )
    parser.add_argument("--save-diffs", action="store_true", help="save full-size per-boundary difference arrays")
    parser.add_argument("--mae-tolerance", type=float, default=1e-4)
    parser.add_argument("--max-tolerance", type=float, default=1e-2)
    args = parser.parse_args()

    for path in (args.onnx, args.input_bin):
        if not path.is_file():
            parser.error(f"file not found: {path}")
    if not args.vae_dir.is_dir():
        parser.error(f"VAE directory not found: {args.vae_dir}")
    if args.mae_tolerance < 0 or args.max_tolerance < 0:
        parser.error("tolerances must be non-negative")

    try:
        import onnx
        import onnxruntime as ort
        import safetensors.torch
        import torch
        from diffusers import AutoencoderKL
    except ImportError as exc:
        parser.error(f"PyTorch, ONNX Runtime, ONNX, and Diffusers are required: {exc}")

    onnx_model = onnx.load(str(args.onnx), load_external_data=False)
    graph = onnx_model.graph
    node_by_output = _node_map(graph)
    producer_order = {output: index for index, node in enumerate(graph.node) for output in node.output}
    probes: dict[str, list[tuple[str, int]]] = {}
    torch_keys: dict[str, str] = {}

    def add_probe(key: str, tensor_name: str, torch_key: str) -> None:
        if tensor_name not in node_by_output and tensor_name not in {i.name for i in graph.input}:
            raise ValueError(f"ONNX tensor for {key} not found: {tensor_name}")
        probes.setdefault(tensor_name, []).append((key, producer_order.get(tensor_name, -1)))
        torch_keys[key] = torch_key

    def onnx_scope(module_name: str) -> str:
        return "/decoder/" + re.sub(r"\.(?=[A-Za-z_])", "/", module_name)

    def add_group_norm_probe(module_name: str, module, captures: dict, hooks: list) -> None:
        scope = onnx_scope(module_name)
        norm_node = _find_node(graph, scope + "/InstanceNormalization")
        if norm_node is None:
            raise ValueError(f"ONNX InstanceNormalization not found for PyTorch GroupNorm {module_name}")
        reshape_node = node_by_output.get(norm_node.input[0])
        if reshape_node is None or reshape_node.op_type != "Reshape":
            raise ValueError(f"ONNX GroupNorm reshape not found for {module_name}")
        affine_node = _find_node(graph, scope + "/Add")
        if affine_node is None:
            raise ValueError(f"ONNX GroupNorm affine Add not found for {module_name}")

        input_key = module_name + ".input"
        output_key = module_name + ".output"
        add_probe(input_key, reshape_node.input[0], input_key)
        add_probe(output_key, affine_node.output[0], output_key)

        def norm_hook(_module, inputs, output, input_key=input_key, output_key=output_key):
            captures[input_key] = _numpy_output(inputs[0])
            captures[output_key] = _numpy_output(output)

        hooks.append(module.register_forward_hook(norm_hook))

    for node in graph.node:
        if node.name == "/decoder/conv_in/Conv":
            add_probe("decoder.conv_in", node.output[0], "decoder.conv_in")
        elif node.name == "/decoder/conv_out/Conv":
            add_probe("decoder.conv_out", node.output[0], "decoder.conv_out")

    vae = AutoencoderKL.from_pretrained(
        str(args.vae_dir),
        local_files_only=True,
        torch_dtype=torch.float32,
    )
    vae.eval()

    hooks = []
    captures: dict[str, np.ndarray] = {}
    detailed_upsample_conv = None
    for module_name, module in vae.decoder.named_modules():
        if module_name in ("conv_in", "conv_out"):
            key = "decoder." + module_name

            def conv_hook(_module, _inputs, output, key=key):
                captures[key] = _numpy_output(output)

            hooks.append(module.register_forward_hook(conv_hook))

        if (
            module_name in ("mid_block.resnets.0.norm1", "mid_block.resnets.1.norm1", "conv_norm_out")
            or (
                args.detail_up_block is not None
                and module_name.startswith(f"up_blocks.{args.detail_up_block}.resnets.0.")
                and module_name.rsplit(".", 1)[-1] in ("norm1", "norm2")
            )
        ) and isinstance(module, torch.nn.GroupNorm):
            add_group_norm_probe(module_name, module, captures, hooks)

        if module.__class__.__name__ == "ResnetBlock2D" and (
            module_name in ("mid_block.resnets.0", "mid_block.resnets.1")
            or (
                args.detail_up_block is not None
                and re.fullmatch(
                    rf"up_blocks\.{args.detail_up_block}\.resnets\.\d+",
                    module_name,
                )
            )
        ):
            scope = onnx_scope(module_name)
            final_node = _find_node(graph, scope + "/Div")
            if final_node is None:
                raise ValueError(f"ONNX final Div not found for PyTorch ResnetBlock2D {module_name}")
            key = module_name + ".output"
            add_probe(key, final_node.output[0], key)

            def resnet_hook(_module, _inputs, output, key=key):
                captures[key] = _numpy_output(output)

            hooks.append(module.register_forward_hook(resnet_hook))

        if module.__class__.__name__ == "UpDecoderBlock2D":
            block_index = int(module_name.rsplit(".", 1)[1])
            if block_index < 3:
                node_name = f"/decoder/{module_name}/upsamplers.0/conv/Conv"
            else:
                node_name = f"/decoder/{module_name}/resnets.2/Div"
            final_node = _find_node(graph, node_name)
            if final_node is None:
                raise ValueError(f"ONNX up-block output not found for {module_name}")
            key = module_name + ".output"
            add_probe(key, final_node.output[0], key)

            def up_block_hook(_module, _inputs, output, key=key):
                captures[key] = _numpy_output(output)

            hooks.append(module.register_forward_hook(up_block_hook))

        if (
            args.detail_up_block is not None
            and module_name == f"up_blocks.{args.detail_up_block}.upsamplers.0.conv"
            and isinstance(module, torch.nn.Conv2d)
        ):
            scope = f"/decoder/up_blocks.{args.detail_up_block}/upsamplers.0"
            resize_node = _find_node(graph, scope + "/Resize")
            if resize_node is None:
                raise ValueError(f"ONNX Resize not found for {module_name}")
            key = f"up_blocks.{args.detail_up_block}.upsampler.input"
            add_probe(key, resize_node.output[0], key)

            def upsample_input_hook(_module, inputs, key=key):
                captures[key] = _numpy_output(inputs[0])

            hooks.append(module.register_forward_pre_hook(upsample_input_hook))
            detailed_upsample_conv = module

            def upsample_output_hook(_module, _inputs, output, key=f"up_blocks.{args.detail_up_block}.upsampler.output"):
                captures[key] = _numpy_output(output)

            hooks.append(module.register_forward_hook(upsample_output_hook))

        if module.__class__.__name__ == "Attention" and module_name.startswith("mid_block."):
            scope = onnx_scope(module_name)
            final_node = _find_node(graph, scope + "/Div_1")
            if final_node is None:
                raise ValueError(f"ONNX final attention Div not found for {module_name}")
            key = module_name + ".output"
            add_probe(key, final_node.output[0], key)

            def attention_hook(_module, _inputs, output, key=key):
                captures[key] = _numpy_output(output)

            hooks.append(module.register_forward_hook(attention_hook))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    latent = np.fromfile(args.input_bin, dtype="<f4")
    expected = 4 * 128 * 128
    if latent.size != expected:
        parser.error(f"{args.input_bin}: expected {expected} floats, found {latent.size}")
    latent = latent.reshape(1, 4, 128, 128)
    try:
        with torch.inference_mode():
            vae.decode(torch.from_numpy(latent.copy()), return_dict=False)
    finally:
        for hook in hooks:
            hook.remove()

    missing = sorted(set(torch_keys.values()) - captures.keys())
    if missing:
        raise RuntimeError(f"PyTorch hooks did not capture expected boundaries: {missing}")

    probe_model = onnx.ModelProto()
    probe_model.CopyFrom(onnx_model)
    existing_outputs = {output.name for output in graph.output}
    for tensor_name in probes:
        if tensor_name in existing_outputs:
            continue
        value_info = onnx.ValueInfoProto()
        value_info.name = tensor_name
        value_info.type.tensor_type.elem_type = onnx.TensorProto.FLOAT
        probe_model.graph.output.append(value_info)

    session = ort.InferenceSession(probe_model.SerializeToString(), providers=["CPUExecutionProvider"])
    onnx_input = session.get_inputs()[0]
    if onnx_input.shape != [1, 4, 128, 128]:
        parser.error(f"expected ONNX NCHW input [1,4,128,128], got {onnx_input.shape}")
    output_names = list(probes)
    onnx_outputs = session.run(output_names, {onnx_input.name: latent})

    ordered = sorted(
        ((tensor_name, key, index) for tensor_name, entries in probes.items() for key, index in entries),
        key=lambda item: item[2],
    )
    results = []
    onnx_by_name = dict(zip(output_names, onnx_outputs))
    for tensor_name, key, node_index in ordered:
        pt = captures[torch_keys[key]]
        onnx_value = np.asarray(onnx_by_name[tensor_name])
        metrics = _stats(pt, onnx_value)
        metrics["boundary"] = key
        metrics["onnx_tensor"] = tensor_name
        metrics["graph_node_index"] = node_index
        results.append(metrics)
        print(
            f"{key:55s} MAE={metrics['mean_abs']:.7g} "
            f"P99={metrics['p99_abs']:.7g} max={metrics['max_abs']:.7g} "
            f"frac>|1e-2|={metrics['fraction_abs_gt_1e-2']:.3%}"
        )
        if args.save_diffs:
            save_path = args.output_dir / (key.replace(".", "_") + "_diff.npy")
            np.save(save_path, pt.astype(np.float32) - onnx_value.astype(np.float32))
        if args.stop_at_first and (
            metrics["mean_abs"] > args.mae_tolerance or metrics["max_abs"] > args.max_tolerance
        ):
            break

    operator_checks = {}
    if args.detail_up_block is not None:
        scope = f"/decoder/up_blocks.{args.detail_up_block}/upsamplers.0"
        resize_node = _find_node(graph, scope + "/Resize")
        conv_node = _find_node(graph, scope + "/conv/Conv")
        if resize_node is None or conv_node is None or detailed_upsample_conv is None:
            raise RuntimeError(f"could not resolve PyTorch/ONNX upsampler operators for block {args.detail_up_block}")
        onnx_resize = np.asarray(onnx_by_name[resize_node.output[0]])
        onnx_conv = np.asarray(onnx_by_name[conv_node.output[0]])
        with torch.inference_mode():
            pt_conv_on_onnx_input = _numpy_output(
                detailed_upsample_conv(torch.from_numpy(np.ascontiguousarray(onnx_resize)))
            )
        conv_stats = _stats(pt_conv_on_onnx_input, onnx_conv)
        operator_checks["pytorch_conv_on_onnx_resize_input"] = conv_stats
        weight_by_name = {init.name: init for init in graph.initializer}
        onnx_weight = onnx.numpy_helper.to_array(weight_by_name[conv_node.input[1]])
        pt_weight = detailed_upsample_conv.weight.detach().cpu().numpy()
        weight_delta = np.abs(pt_weight.astype(np.float64) - onnx_weight.astype(np.float64))
        weight_stats = {
            "shape": list(pt_weight.shape),
            "mean_abs": float(weight_delta.mean()),
            "max_abs": float(weight_delta.max()),
        }
        if len(conv_node.input) > 2 and conv_node.input[2]:
            onnx_bias = onnx.numpy_helper.to_array(weight_by_name[conv_node.input[2]])
            pt_bias = detailed_upsample_conv.bias.detach().cpu().numpy()
            bias_delta = np.abs(pt_bias.astype(np.float64) - onnx_bias.astype(np.float64))
            weight_stats["bias_mean_abs"] = float(bias_delta.mean())
            weight_stats["bias_max_abs"] = float(bias_delta.max())
        operator_checks["convolution_weights"] = weight_stats
        print(
            f"up_blocks.{args.detail_up_block} upsample Conv on identical ONNX Resize input: "
            f"MAE={conv_stats['mean_abs']:.7g} max={conv_stats['max_abs']:.7g}"
        )
        print(f"  Conv weight check: mean_abs={weight_stats['mean_abs']:.7g} max={weight_stats['max_abs']:.7g}")

    failed = [
        result
        for result in results
        if result["mean_abs"] > args.mae_tolerance or result["max_abs"] > args.max_tolerance
    ]
    report = {
        "onnx_model": str(args.onnx.resolve()),
        "vae_checkpoint": str(args.vae_dir.resolve()),
        "input_sha256": __import__("hashlib").sha256(latent.astype("<f4").tobytes()).hexdigest(),
        "tolerances": {"mean_abs": args.mae_tolerance, "max_abs": args.max_tolerance},
        "first_divergence": failed[0]["boundary"] if failed else None,
        "operator_checks": operator_checks,
        "boundaries": results,
    }
    report_path = args.output_dir / "cpu_decoder_boundaries.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nFirst boundary over tolerance: {report['first_divergence'] or 'none'}")
    print(f"Wrote {report_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
