package rknn

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

func rknnFmtName(f uint32) string {
	switch f {
	case RKNN_TENSOR_NCHW:
		return "NCHW"
	case RKNN_TENSOR_NHWC:
		return "NHWC"
	case RKNN_TENSOR_NC1HWC2:
		return "NC1HWC2"
	case RKNN_TENSOR_UNDEFINED:
		return "UNDEFINED"
	default:
		return fmt.Sprintf("FMT(%d)", f)
	}
}

func rknnTypeName(tp uint32) string {
	switch tp {
	case RKNN_TENSOR_FLOAT32:
		return "FLOAT32"
	case RKNN_TENSOR_FLOAT16:
		return "FLOAT16"
	case RKNN_TENSOR_INT8:
		return "INT8"
	case RKNN_TENSOR_UINT8:
		return "UINT8"
	case RKNN_TENSOR_INT16:
		return "INT16"
	case RKNN_TENSOR_UINT16:
		return "UINT16"
	case RKNN_TENSOR_INT32:
		return "INT32"
	case RKNN_TENSOR_UINT32:
		return "UINT32"
	case RKNN_TENSOR_INT64:
		return "INT64"
	case RKNN_TENSOR_BOOL:
		return "BOOL"
	default:
		return fmt.Sprintf("TYPE(%d)", tp)
	}
}

func formatTensorAttrSummary(kind string, a TensorAttr) string {
	name := normalizedTensorName(a)
	dims := make([]uint32, a.NDims)
	if a.NDims > RKNN_MAX_DIMS {
		dims = a.Dims[:]
	} else {
		copy(dims, a.Dims[:a.NDims])
	}
	return fmt.Sprintf(
		"%s[%d] name=%q fmt=%s(%d) type=%s(%d) ndims=%d dims=%v nelems=%d size=%d size_with_pad=%d w_stride=%d h_stride=%d scale=%g zp=%d",
		kind, a.Index, name, rknnFmtName(a.Fmt), a.Fmt, rknnTypeName(a.Type), a.Type,
		a.NDims, dims, a.NElems, a.Size, a.SizeWithPad, a.WStride, a.HStride, a.Scale, a.Zp,
	)
}

// TestInspectVAEAttrs queries and prints input/output TensorAttr details for
// vae_decoder/model.rknn on the RK3588 NPU.
//
// Usage:
//
//	RKNN_MODEL=/home/scot/3588-stuff/rknn-models/scooter-lcm-ssd-1b-3588 go test ./pkg/rknn -run TestInspectVAEAttrs -v
func TestInspectVAEAttrs(t *testing.T) {
	modelDir := os.Getenv("RKNN_MODEL")
	if modelDir == "" {
		t.Skip("set RKNN_MODEL to inspect vae_decoder TensorAttr values")
	}
	modelPath := filepath.Join(modelDir, "vae_decoder", "model.rknn")
	if _, err := os.Stat(modelPath); err != nil {
		t.Fatalf("stat %s: %v", modelPath, err)
	}
	if err := LoadLibrary(); err != nil {
		t.Fatalf("LoadLibrary: %v", err)
	}

	ctx := &RKNNContext{}
	if err := ctx.Init(modelPath); err != nil {
		t.Fatalf("Init(%s): %v", modelPath, err)
	}
	defer func() { _ = ctx.Close() }()

	if err := ctx.SetCoreMask(RKNN_NPU_CORE_0_1_2); err != nil {
		t.Fatalf("SetCoreMask: %v", err)
	}

	inAttrs, outAttrs, err := ctx.QueryIO()
	if err != nil {
		t.Fatalf("QueryIO: %v", err)
	}
	if len(inAttrs) != 1 {
		t.Errorf("VAE input count = %d, want 1", len(inAttrs))
	}
	if len(outAttrs) != 1 {
		t.Errorf("VAE output count = %d, want 1", len(outAttrs))
	}
	for _, a := range inAttrs {
		if a.NDims != 4 {
			t.Errorf("VAE input %q has NDims=%d, want 4", normalizedTensorName(a), a.NDims)
		}
	}
	for _, a := range outAttrs {
		if a.NDims != 4 {
			t.Errorf("VAE output %q has NDims=%d, want 4", normalizedTensorName(a), a.NDims)
		}
	}

	fmt.Printf("model=%s\n", modelPath)
	for _, a := range inAttrs {
		fmt.Println(formatTensorAttrSummary("input", a))
	}
	for _, a := range outAttrs {
		fmt.Println(formatTensorAttrSummary("output", a))
	}
}
