from collections import Counter
from pathlib import Path
import onnx
from onnx import numpy_helper

onnx_path = Path("/home/scot/3588-stuff/src/onnx-lcm-ssd-1b/vae_decoder/model.onnx")
model = onnx.load(str(onnx_path), load_external_data=False)
graph = model.graph

op_counts = Counter(node.op_type for node in graph.node)
print("Normalization / reduction / reshape op counts:")
for op in (
    "GroupNormalization",
    "InstanceNormalization",
    "BatchNormalization",
    "LayerNormalization",
    "ReduceMean",
    "Reshape",
    "Transpose",
    "Resize",
    "Conv",
):
    if op_counts[op]:
        print(f"  {op}: {op_counts[op]}")

norm_nodes = [
    n for n in graph.node
    if n.op_type in ("GroupNormalization", "InstanceNormalization", "BatchNormalization", "LayerNormalization")
]
print(f"\nExplicit norm nodes found: {len(norm_nodes)}")
for node in norm_nodes[:15]:
    attrs = {}
    for a in node.attribute:
        if a.type == onnx.AttributeProto.FLOAT:
            attrs[a.name] = round(a.f, 10)
        elif a.type == onnx.AttributeProto.INT:
            attrs[a.name] = a.i
        elif a.type == onnx.AttributeProto.INTS:
            attrs[a.name] = list(a.ints)
    print(f"  name={node.name!r} op={node.op_type} inputs={list(node.input)} attrs={attrs}")

# Check tensor element dtypes on graph inputs/outputs and initializers
inits = {init.name: init for init in graph.initializer}
dtype_counts = Counter(onnx.TensorProto.DataType.Name(init.data_type) for init in graph.initializer)
print("\nInitializer data types:", dict(dtype_counts))

# Sample epsilon / scale initializers if present
eps_like = [name for name in inits if "eps" in name.lower() or "norm" in name.lower()]
print(f"Norm/eps-related initializers ({len(eps_like)} total); first 10:")
for name in eps_like[:10]:
    arr = numpy_helper.to_array(inits[name])
    print(f"  {name}: shape={arr.shape}, dtype={arr.dtype}, min={arr.min():.6g}, max={arr.max():.6g}")
