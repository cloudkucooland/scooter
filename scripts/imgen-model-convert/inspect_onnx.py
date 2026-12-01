import onnx
from pathlib import Path

src_dir = Path("/home/scot/3588-stuff/src/Ghibli-Diffusion-ONNX")

for sub in ["text_encoder", "unet", "vae_decoder"]:
    onnx_path = src_dir / sub / "model.onnx"
    if not onnx_path.exists():
        print(f"{sub}: missing {onnx_path}")
        continue
    model = onnx.load(str(onnx_path), load_external_data=False)
    print(f"=== {sub}/model.onnx ===")
    for inp in model.graph.input:
        dims = [
            d.dim_param if d.dim_param else d.dim_value
            for d in inp.type.tensor_type.shape.dim
        ]
        elem_type = inp.type.tensor_type.elem_type
        print(f"  input  name={inp.name!r} elem_type={elem_type} dims={dims}")
    for out in model.graph.output:
        dims = [
            d.dim_param if d.dim_param else d.dim_value
            for d in out.type.tensor_type.shape.dim
        ]
        print(f"  output name={out.name!r} dims={dims}")

