from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
import onnxruntime as ort
import torch
import safetensors.torch  # ensure submodule is bound before diffusers loads safetensors
from diffusers import AutoencoderKL

onnx_path = Path("/home/scot/3588-stuff/src/onnx-lcm-ssd-1b/vae_decoder/model.onnx")
vae_dir = Path("/home/scot/3588-stuff/src/segmind-SSD-1B/vae")
real_bin = Path("/export/data/3588-debugging/vae-root-cause-test/cpu-real/real/input_nchw.bin")

model = onnx.load(str(onnx_path))
graph = model.graph

const_arrays = {}
for node in graph.node:
    if node.op_type == "Constant":
        for attr in node.attribute:
            if attr.name == "value" and attr.type == onnx.AttributeProto.TENSOR:
                const_arrays[node.output[0]] = numpy_helper.to_array(attr.t)

init_arrays = {init.name: numpy_helper.to_array(init) for init in graph.initializer}

def get_tensor_arr(name):
    if name in const_arrays:
        return const_arrays[name]
    if name in init_arrays:
        return init_arrays[name]
    return None

target_norm_name = "/decoder/mid_block/resnets.0/norm1/InstanceNormalization"
norm_node = next((n for n in graph.node if n.name == target_norm_name), None)
if norm_node is None:
    raise RuntimeError(f"Node not found: {target_norm_name}")

reshape_in_name = norm_node.input[0]
scale_name = norm_node.input[1]
bias_name = norm_node.input[2]
norm_out_name = norm_node.output[0]

reshape_node = next((n for n in graph.node if reshape_in_name in n.output), None)
print("=== ONNX Graph Details for mid_block/resnets.0/norm1 ===")
print("InstanceNormalization inputs:", list(norm_node.input))
print("InstanceNormalization outputs:", list(norm_node.output))
print("InstanceNormalization attrs:", {a.name: (a.f if a.type == onnx.AttributeProto.FLOAT else a.i) for a in norm_node.attribute})

if reshape_node is not None:
    target_shape_arr = get_tensor_arr(reshape_node.input[1]) if len(reshape_node.input) > 1 else None
    print(f"Preceding node: {reshape_node.name} ({reshape_node.op_type}), inputs={list(reshape_node.input)}")
    if target_shape_arr is not None:
        print("  Reshape target shape:", target_shape_arr.tolist())
    print("  Reshape input tensor name:", reshape_node.input[0])

for label, tname in [("scale (Constant_1)", scale_name), ("bias (Constant_2)", bias_name)]:
    arr = get_tensor_arr(tname)
    if arr is not None:
        print(f"  {label}: name={tname}, shape={arr.shape}, dtype={arr.dtype}, min={arr.min():.6g}, max={arr.max():.6g}, first8={arr.ravel()[:8].tolist()}")
    else:
        print(f"  {label}: name={tname} (not a static Constant/Initializer)")

# Run ONNX Runtime with intermediate outputs for reshape input, reshape output, and norm output
probe_model = onnx.ModelProto()
probe_model.CopyFrom(model)
existing_out_names = {o.name for o in probe_model.graph.output}
for name in [reshape_node.input[0] if reshape_node else None, reshape_in_name, norm_out_name]:
    if name and name not in existing_out_names:
        vi = onnx.ValueInfoProto()
        vi.name = name
        vi.type.tensor_type.elem_type = TensorProto.FLOAT
        probe_model.graph.output.append(vi)
        existing_out_names.add(name)

sess = ort.InferenceSession(probe_model.SerializeToString(), providers=["CPUExecutionProvider"])
onnx_in_name = sess.get_inputs()[0].name
onnx_in_shape = list(sess.get_inputs()[0].shape)

latent = np.fromfile(real_bin, dtype="<f4").reshape(1, 4, 128, 128)
onnx_feed = latent if onnx_in_shape[1] == 4 else np.transpose(latent, (0, 2, 3, 1))

want_names = [n for n in [reshape_node.input[0] if reshape_node else None, reshape_in_name, norm_out_name, sess.get_outputs()[0].name] if n]
got_map = dict(zip(want_names, sess.run(want_names, {onnx_in_name: onnx_feed})))

# Run PyTorch up through vae.decoder.mid_block.resnets[0].norm1
vae = AutoencoderKL.from_pretrained(str(vae_dir), local_files_only=True, torch_dtype=torch.float32)
vae.eval()
pt_norm = vae.decoder.mid_block.resnets[0].norm1

captured = {}
def hook_fn(_module, inp, out):
    captured["in"] = inp[0].detach().cpu().numpy()
    captured["out"] = out.detach().cpu().numpy()

handle = pt_norm.register_forward_hook(hook_fn)
try:
    with torch.inference_mode():
        vae.decode(torch.from_numpy(latent.copy()), return_dict=False)
finally:
    handle.remove()

pt_norm_in = captured["in"]
pt_norm_out = captured["out"]
onnx_norm_out = got_map[norm_out_name]

print("\n=== PyTorch vs ONNX Runtime at mid_block/resnets.0/norm1 ===")
print(f"PyTorch norm1 weight: shape={pt_norm.weight.shape}, dtype={pt_norm.weight.dtype}, min={pt_norm.weight.min().item():.6g}, max={pt_norm.weight.max().item():.6g}, first8={pt_norm.weight.detach().cpu().numpy()[:8].tolist()}")
print(f"PyTorch norm1 bias:   shape={pt_norm.bias.shape}, dtype={pt_norm.bias.dtype}, min={pt_norm.bias.min().item():.6g}, max={pt_norm.bias.max().item():.6g}, first8={pt_norm.bias.detach().cpu().numpy()[:8].tolist()}")
print(f"PyTorch norm1 eps={pt_norm.eps}, num_groups={pt_norm.num_groups}, num_channels={pt_norm.num_channels}")
print(f"PyTorch norm1 in shape={pt_norm_in.shape}, out shape={pt_norm_out.shape}, out range=[{pt_norm_out.min():.6g}, {pt_norm_out.max():.6g}]")
print(f"ONNX    norm1 out shape={onnx_norm_out.shape}, out range=[{onnx_norm_out.min():.6g}, {onnx_norm_out.max():.6g}]")

# Compare aligned shapes if both are [1, C, H, W]
if pt_norm_out.shape == onnx_norm_out.shape:
    diff = np.abs(pt_norm_out - onnx_norm_out)
    print(f"Direct shape match |pt - onnx| norm1 out: mean_abs={diff.mean():.6g}, max_abs={diff.max():.6g}")
elif onnx_norm_out.ndim == 4 and onnx_norm_out.shape[0] == 1:
    # Check if channels/groups are packed in dim 1, e.g., [1, G, C//G, H, W] or [1, G*C//G, H, W]
    print("Note: ONNX InstanceNormalization output shape differs from [1, C, H, W] because GroupNorm is lowered via Reshape/InstanceNormalization.")
    reshaped_onnx = onnx_norm_out.reshape(pt_norm_out.shape)
    diff = np.abs(pt_norm_out - reshaped_onnx)
    print(f"Reshaped to {pt_norm_out.shape}: mean_abs={diff.mean():.6g}, max_abs={diff.max():.6g}")
