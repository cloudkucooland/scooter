from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
import onnxruntime as ort
import safetensors.torch
import torch
from diffusers import AutoencoderKL

onnx_path = Path("/home/scot/3588-stuff/src/onnx-lcm-ssd-1b/vae_decoder/model.onnx")
vae_dir = Path("/home/scot/3588-stuff/src/segmind-SSD-1B/vae")
real_bin = Path("/export/data/3588-debugging/vae-root-cause-test/cpu-real/real/input_nchw.bin")

model = onnx.load(str(onnx_path))
graph = model.graph

norm_out_name = "/decoder/mid_block/resnets.0/norm1/InstanceNormalization_output_0"
norm_node = next(n for n in graph.node if norm_out_name in n.output)
eps = next(a.f for a in norm_node.attribute if a.name == "epsilon")

# Trace immediate downstream consumers of InstanceNormalization_output_0
consumers = [n for n in graph.node if norm_out_name in n.input]
print("=== Downstream consumers of norm1 InstanceNormalization_output_0 ===")
for n in consumers:
    print(f"  {n.name} ({n.op_type}) inputs={list(n.input)} outputs={list(n.output)}")

# Probe ONNX Runtime for norm_out_name and downstream nodes up to 3 hops
probe = onnx.ModelProto()
probe.CopyFrom(model)
existing = {o.name for o in probe.graph.output}

probe_names = [norm_out_name]
frontier = [norm_out_name]
for _ in range(3):
    next_frontier = []
    for n in graph.node:
        if any(inp in frontier for inp in n.input):
            for out in n.output:
                if out not in existing and out not in probe_names:
                    probe_names.append(out)
                    next_frontier.append(out)
    frontier = next_frontier

for name in probe_names:
    if name not in existing:
        vi = onnx.ValueInfoProto()
        vi.name = name
        vi.type.tensor_type.elem_type = TensorProto.FLOAT
        probe.graph.output.append(vi)

sess = ort.InferenceSession(probe.SerializeToString(), providers=["CPUExecutionProvider"])
in_info = sess.get_inputs()[0]
latent = np.fromfile(real_bin, dtype="<f4").reshape(1, 4, 128, 128)
onnx_feed = latent if list(in_info.shape)[1] == 4 else np.transpose(latent, (0, 2, 3, 1))
got = dict(zip(probe_names, sess.run(probe_names, {in_info.name: onnx_feed})))

onnx_pre_affine = got[norm_out_name]  # expected (1, 32, 262144)

# Run PyTorch up to mid_block.resnets[0].norm1 and capture input + full output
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

pt_in = captured["in"].astype(np.float64)        # (1, 512, 128, 128)
pt_out_full = captured["out"].astype(np.float64) # (1, 512, 128, 128)

# Compute unscaled group-normalized output from pt_in using exact GroupNorm grouping
# PyTorch GroupNorm reshapes (N, num_groups, C // num_groups, H, W) and normalizes over (2, 3, 4)
n, c, h, w = pt_in.shape
g = pt_norm.num_groups
pt_grouped = pt_in.reshape(n, g, (c // g) * h * w)
mean = pt_grouped.mean(axis=2, keepdims=True)
var = pt_grouped.var(axis=2, ddof=0, keepdims=True)
pt_pre_affine_grouped = ((pt_grouped - mean) / np.sqrt(var + float(eps))).astype(np.float32)

# Also check if ONNX's [0, 32, -1] reshape matches grouped or flat channel order
onnx_g = onnx_pre_affine.astype(np.float64)
d_grouped = np.abs(pt_pre_affine_grouped.astype(np.float64) - onnx_g)
print("\n=== Pre-Affine Normalization (1, 32, 262144) ===")
print(f"ONNX pre-affine range: [{onnx_g.min():.6g}, {onnx_g.max():.6g}]")
print(f"PT   pre-affine range: [{pt_pre_affine_grouped.min():.6g}, {pt_pre_affine_grouped.max():.6g}]")
print(f"|PT_grouped - ONNX_norm1|: mean_abs={d_grouped.mean():.6g}, max_abs={d_grouped.max():.6g}")

# Reconstruct PyTorch affine output from pt_pre_affine_grouped to verify formula
weight = pt_norm.weight.detach().cpu().numpy().astype(np.float64).reshape(1, g, c // g, 1)
bias = pt_norm.bias.detach().cpu().numpy().astype(np.float64).reshape(1, g, c // g, 1)
pt_rebuilt = (
    pt_pre_affine_grouped.astype(np.float64).reshape(n, g, c // g, h * w) * weight + bias
).reshape(n, c, h, w)
d_rebuild = np.abs(pt_out_full - pt_rebuilt)
print(f"|PT_hook_out - PT_rebuilt|: mean_abs={d_rebuild.mean():.6g}, max_abs={d_rebuild.max():.6g}")

# Print shapes and ranges of probed downstream ONNX tensors
print("\n=== Probed downstream ONNX tensors ===")
for name in probe_names[1:]:
    arr = got[name]
    print(f"  {name}: shape={arr.shape}, dtype={arr.dtype}, min={arr.min():.6g}, max={arr.max():.6g}")
