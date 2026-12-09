import os
import sys
import numpy as np
import onnxruntime as ort

DEFAULT_ONNX = "/home/scot/3588-stuff/src/onnx-vae-fix/vae_decoder/model.onnx"
DEFAULT_IN = "/export/data/3588-debugging/vae_input_nchw.bin"
DEFAULT_OUT = "/export/data/3588-debugging/vae_onnx_ref_nchw.bin"


def main() -> int:
    onnx_path = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("RKNN_VAE_ONNX_MODEL", DEFAULT_ONNX)
    in_bin = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("RKNN_VAE_INPUT_BIN", DEFAULT_IN)
    out_bin = sys.argv[3] if len(sys.argv) > 3 else os.environ.get("RKNN_VAE_REF_BIN", DEFAULT_OUT)

    if not os.path.isfile(in_bin):
        print(f"error: input binary not found: {in_bin}", file=sys.stderr)
        return 1

    raw = np.fromfile(in_bin, dtype="<f4")
    expected_in = 1 * 4 * 128 * 128
    if raw.size != expected_in:
        print(f"error: input float32 count {raw.size} != {expected_in}", file=sys.stderr)
        return 1

    nchw = raw.reshape(1, 4, 128, 128)
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    inp = sess.get_inputs()[0]
    in_name = inp.name
    in_shape = inp.shape

    if len(in_shape) == 4 and in_shape[-1] == 4:
        feed = np.transpose(nchw, (0, 2, 3, 1)).astype(np.float32)
    else:
        feed = nchw.astype(np.float32)

    out = sess.run(None, {in_name: feed})[0]
    if out.ndim == 4 and out.shape[-1] == 3:
        out_nchw = np.transpose(out, (0, 3, 1, 2)).astype(np.float32)
    else:
        out_nchw = out.reshape(1, 3, 1024, 1024).astype(np.float32)

    out_dir = os.path.dirname(os.path.abspath(out_bin))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    out_nchw.astype("<f4").tofile(out_bin)
    print(f"wrote {out_nchw.size} float32 values to {out_bin} from {onnx_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

