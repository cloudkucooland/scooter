package rknn

import (
	"fmt"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"
	"unsafe"
)

const defaultVAESmokeModel = "/home/scot/3588-stuff/rknn-models/vae-opt0/vae_decoder/model.rknn"

func vaeEnvFloat(t *testing.T, name string, defaultValue float64) float64 {
	t.Helper()
	raw := os.Getenv(name)
	if raw == "" {
		return defaultValue
	}
	value, err := strconv.ParseFloat(raw, 64)
	if err != nil || math.IsNaN(value) || math.IsInf(value, 0) || value < 0 {
		t.Fatalf("invalid %s=%q: want a non-negative finite number", name, raw)
	}
	return value
}

func vaeEnvInt(t *testing.T, name string, defaultValue int) int {
	t.Helper()
	raw := os.Getenv(name)
	if raw == "" {
		return defaultValue
	}
	value, err := strconv.Atoi(raw)
	if err != nil || value < 0 {
		t.Fatalf("invalid %s=%q: want a non-negative integer", name, raw)
	}
	return value
}

type DiffStats struct {
	Count   int
	MaxAbs  float64
	MeanAbs float64
	RMSE    float64
}

func ComputeDiffStats(got, want []float32) (DiffStats, error) {
	if len(got) != len(want) {
		return DiffStats{}, fmt.Errorf("length mismatch: got %d, want %d", len(got), len(want))
	}
	if len(got) == 0 {
		return DiffStats{}, nil
	}
	var sumAbs, sumSq, maxAbs float64
	for i := range got {
		d := math.Abs(float64(got[i]) - float64(want[i]))
		if d > maxAbs {
			maxAbs = d
		}
		sumAbs += d
		sumSq += d * d
	}
	n := float64(len(got))
	return DiffStats{
		Count:   len(got),
		MaxAbs:  maxAbs,
		MeanAbs: sumAbs / n,
		RMSE:    math.Sqrt(sumSq / n),
	}, nil
}

func TestVAEDecodeSmoke(t *testing.T) {
	modelPath := os.Getenv("RKNN_VAE_MODEL")
	if modelPath == "" {
		modelPath = defaultVAESmokeModel
	}
	if _, err := os.Stat(modelPath); err != nil {
		t.Skipf("skipping VAE smoke test; model not found at %s: %v", modelPath, err)
	}

	ctx := &RKNNContext{}
	if err := ctx.Init(modelPath); err != nil {
		t.Fatalf("ctx.Init(%s): %v", modelPath, err)
	}
	defer func() { _ = ctx.Close() }()

	if err := ctx.SetCoreMask(RKNN_NPU_CORE_0_1_2); err != nil {
		t.Fatalf("ctx.SetCoreMask: %v", err)
	}

	ins, outs, err := ctx.QueryIO()
	if err != nil {
		t.Fatalf("ctx.QueryIO: %v", err)
	}
	for i, a := range ins {
		t.Logf("IN [%d] name=%q dims=%s fmt=%s type=%s nElems=%d size=%d sizeWithPad=%d",
			i, normalizedTensorName(a), formatDims(a), tensorFmtName(a.Fmt),
			tensorTypeName(a.Type), a.NElems, a.Size, a.SizeWithPad)
	}
	for i, a := range outs {
		t.Logf("OUT[%d] name=%q dims=%s fmt=%s type=%s nElems=%d size=%d sizeWithPad=%d hStride=%d wStride=%d",
			i, normalizedTensorName(a), formatDims(a), tensorFmtName(a.Fmt),
			tensorTypeName(a.Type), a.NElems, a.Size, a.SizeWithPad, a.HStride, a.WStride)
	}
	if len(ins) == 0 || len(outs) == 0 {
		t.Fatalf("unexpected I/O counts: inputs=%d outputs=%d", len(ins), len(outs))
	}

	latentH, latentW := 128, 128
	if ins[0].NDims == 4 {
		if ins[0].Fmt == RKNN_TENSOR_NHWC {
			latentH, latentW = int(ins[0].Dims[1]), int(ins[0].Dims[2])
		} else {
			latentH, latentW = int(ins[0].Dims[2]), int(ins[0].Dims[3])
		}
	}
	elems := int(1 * 4 * latentH * latentW)

	var inputData []float32
	if binPath := os.Getenv("RKNN_VAE_INPUT_BIN"); binPath != "" {
		inputData, err = LoadFloat32Bin(binPath)
		if err != nil {
			t.Fatalf("LoadFloat32Bin(%s): %v", binPath, err)
		}
		if len(inputData) != elems {
			t.Fatalf("input tensor length %d != %d", len(inputData), elems)
		}
		if ins[0].Fmt == RKNN_TENSOR_NHWC {
			inputData = nchwToNHWC4(inputData, latentH, latentW)
		}
	} else {
		nchw := make([]float32, elems)
		for i := range nchw {
			nchw[i] = float32((i%1024)-512) / 2048.0
		}
		if ins[0].Fmt == RKNN_TENSOR_NHWC {
			inputData = nchwToNHWC4(nchw, latentH, latentW)
		} else {
			inputData = nchw
		}
	}

	if saveIn := os.Getenv("RKNN_VAE_SAVE_INPUT_BIN"); saveIn != "" {
		nchwToSave := inputData
		if ins[0].Fmt == RKNN_TENSOR_NHWC {
			nchwToSave = nhwcToNCHW4(inputData, latentH, latentW)
		}
		if err := SaveFloat32Bin(saveIn, nchwToSave); err != nil {
			t.Fatalf("SaveFloat32Bin(%s): %v", saveIn, err)
		}
		t.Logf("saved NCHW input tensor to %s", saveIn)
	}

	bufs, err := allocIOBuffersFromAttrs(ctx, ins, outs, map[int]uint64{0: uint64(len(inputData))})
	if err != nil {
		t.Fatalf("allocIOBuffersFromAttrs: %v", err)
	}
	defer bufs.free()

	if err := copyTensorFloat32ToMem(bufs.inMems[0], bufs.inputsAttr[0], inputData); err != nil {
		t.Fatalf("copyTensorFloat32ToMem: %v", err)
	}

	start := time.Now()
	if err := bufs.runOnly(); err != nil {
		t.Fatalf("bufs.runOnly: %v", err)
	}
	elapsed := time.Since(start)

	rawOut, err := tensorMemToFloat32(bufs.outMems[0], bufs.outputsAttr[0])
	if err != nil {
		t.Fatalf("tensorMemToFloat32: %v", err)
	}

	outChannels, outHeight, outWidth := 3, 1024, 1024
	outAttr := bufs.outputsAttr[0]
	if outAttr.NDims == 4 {
		if outAttr.Fmt == RKNN_TENSOR_NHWC {
			outHeight, outWidth, outChannels = int(outAttr.Dims[1]), int(outAttr.Dims[2]), int(outAttr.Dims[3])
		} else {
			outChannels, outHeight, outWidth = int(outAttr.Dims[1]), int(outAttr.Dims[2]), int(outAttr.Dims[3])
		}
	}
	expectedOutElems := outChannels * outHeight * outWidth
	if len(rawOut) != expectedOutElems {
		t.Fatalf("VAE output length %d, want %d (%dx%dx%d)", len(rawOut), expectedOutElems, outChannels, outHeight, outWidth)
	}
	stats := ComputeTensorStats(rawOut)
	t.Logf("vae_decoder run elapsed=%s stats=%s", elapsed, stats.String())

	if stats.NaNCount > 0 || stats.InfCount > 0 {
		t.Fatalf("non-finite values in VAE output: %s", stats.String())
	}

	if refPath := os.Getenv("RKNN_VAE_REF_BIN"); refPath != "" {
		refOut, err := LoadFloat32Bin(refPath)
		if err != nil {
			t.Fatalf("LoadFloat32Bin(%s): %v", refPath, err)
		}
		if len(refOut) != len(rawOut) {
			t.Fatalf("reference length %d != RKNN output length %d", len(refOut), len(rawOut))
		}
		refStats := ComputeTensorStats(refOut)
		if refStats.NaNCount != 0 || refStats.InfCount != 0 {
			t.Fatalf("non-finite values in ONNX reference: %s", refStats.String())
		}
		diff, err := ComputeDiffStats(rawOut, refOut)
		if err != nil {
			t.Fatalf("ComputeDiffStats: %v", err)
		}
		t.Logf("vs ONNX ref (%s): count=%d max_abs=%.6f mean_abs=%.6f rmse=%.6f",
			refPath, diff.Count, diff.MaxAbs, diff.MeanAbs, diff.RMSE)
		LogChannelAndRowDiff(t, rawOut, refOut, outChannels, outHeight, outWidth)

		maxMeanAbs := vaeEnvFloat(t, "RKNN_VAE_MAX_MEAN_ABS", 0.12)
		maxRMSE := vaeEnvFloat(t, "RKNN_VAE_MAX_RMSE", 0.14)
		maxAbs := vaeEnvFloat(t, "RKNN_VAE_MAX_ABS", 1.0)
		if diff.MeanAbs > maxMeanAbs {
			t.Errorf("RKNN mean absolute error %.6f exceeds RKNN_VAE_MAX_MEAN_ABS %.6f", diff.MeanAbs, maxMeanAbs)
		}
		if diff.RMSE > maxRMSE {
			t.Errorf("RKNN RMSE %.6f exceeds RKNN_VAE_MAX_RMSE %.6f", diff.RMSE, maxRMSE)
		}
		if diff.MaxAbs > maxAbs {
			t.Errorf("RKNN max absolute error %.6f exceeds RKNN_VAE_MAX_ABS %.6f", diff.MaxAbs, maxAbs)
		}
	}

	outDir := os.Getenv("RKNN_VAE_OUT_DIR")
	if outDir != "" {
		if err := os.MkdirAll(outDir, 0o755); err != nil {
			t.Fatalf("MkdirAll(%s): %v", outDir, err)
		}
		if err := SaveFloat32Bin(filepath.Join(outDir, "vae_smoke_out.bin"), rawOut); err != nil {
			t.Fatalf("SaveFloat32Bin: %v", err)
		}

		attr := bufs.outputsAttr[0]
		if attr.SizeWithPad > attr.Size {
			t.Logf("WARN: output SizeWithPad (%d) > Size (%d)", attr.SizeWithPad, attr.Size)
			switch attr.Type {
			case RKNN_TENSOR_FLOAT16:
				paddedU16 := unsafe.Slice((*uint16)(bufs.outMems[0].VirtAddr), bufs.outMems[0].Size/2)
				paddedF32 := make([]float32, len(paddedU16))
				for i, v := range paddedU16 {
					paddedF32[i] = float16ToFloat32(v)
				}
				_ = SaveFloat32Bin(filepath.Join(outDir, "vae_smoke_padded_out.bin"), paddedF32)
			case RKNN_TENSOR_FLOAT32:
				paddedF32 := unsafe.Slice((*float32)(bufs.outMems[0].VirtAddr), bufs.outMems[0].Size/4)
				_ = SaveFloat32Bin(filepath.Join(outDir, "vae_smoke_padded_out.bin"), paddedF32)
			}
		}

		isNHWC := attr.Fmt == RKNN_TENSOR_NHWC
		width, height := 1024, 1024
		if attr.NDims == 4 {
			if isNHWC {
				height, width = int(attr.Dims[1]), int(attr.Dims[2])
			} else {
				height, width = int(attr.Dims[2]), int(attr.Dims[3])
			}
		}
		if img, err := tensorMemToRGBA(bufs.outMems[0], attr, width, height, isNHWC); err == nil {
			_ = fmt.Sprintf("%dx%d", img.Bounds().Dx(), img.Bounds().Dy())
			if outFile, createErr := os.Create(filepath.Join(outDir, "vae_smoke.png")); createErr == nil {
				_ = png.Encode(outFile, img)
				_ = outFile.Close()
			}
		}
	}
}

type RowDiffSummary struct {
	Row     int
	Bias    float64
	MaxAbs  float64
	MeanAbs float64
	RMSE    float64
}

func LogChannelAndRowDiff(t *testing.T, got, want []float32, channels, height, width int) {
	t.Helper()
	plane := height * width
	wantLen := channels * plane
	if len(got) != wantLen || len(want) != wantLen {
		t.Logf("skipping per-channel/row diff: unexpected slice lengths got=%d want=%d expected=%d",
			len(got), len(want), wantLen)
		return
	}

	for c := 0; c < channels; c++ {
		off := c * plane
		diff, err := ComputeDiffStats(got[off:off+plane], want[off:off+plane])
		if err != nil {
			t.Logf("channel %d diff error: %v", c, err)
			continue
		}
		var sumSigned float64
		for i := off; i < off+plane; i++ {
			sumSigned += float64(got[i]) - float64(want[i])
		}
		bias := sumSigned / float64(plane)
		t.Logf("diff channel c=%d: bias=%+.6f max_abs=%.6f mean_abs=%.6f rmse=%.6f",
			c, bias, diff.MaxAbs, diff.MeanAbs, diff.RMSE)
	}

	rows := make([]RowDiffSummary, height)
	minRowMean := math.Inf(1)
	maxRowMean := math.Inf(-1)
	minRowBias := math.Inf(1)
	maxRowBias := math.Inf(-1)
	var sumRowMean, sumRowBias float64

	for y := 0; y < height; y++ {
		var maxAbs, sumAbs, sumSq, sumSigned float64
		var count int
		for c := 0; c < channels; c++ {
			rowStart := c*plane + y*width
			for x := 0; x < width; x++ {
				signed := float64(got[rowStart+x]) - float64(want[rowStart+x])
				d := math.Abs(signed)
				if d > maxAbs {
					maxAbs = d
				}
				sumSigned += signed
				sumAbs += d
				sumSq += d * d
				count++
			}
		}
		n := float64(count)
		bias := sumSigned / n
		meanAbs := sumAbs / n
		rmse := math.Sqrt(sumSq / n)
		rows[y] = RowDiffSummary{
			Row:     y,
			Bias:    bias,
			MaxAbs:  maxAbs,
			MeanAbs: meanAbs,
			RMSE:    rmse,
		}
		if meanAbs < minRowMean {
			minRowMean = meanAbs
		}
		if meanAbs > maxRowMean {
			maxRowMean = meanAbs
		}
		if bias < minRowBias {
			minRowBias = bias
		}
		if bias > maxRowBias {
			maxRowBias = bias
		}
		sumRowMean += meanAbs
		sumRowBias += bias
	}

	t.Logf("diff across rows [0..%d]: row_mean_abs min=%.6f max=%.6f avg=%.6f | row_bias min=%+.6f max=%+.6f avg=%+.6f",
		height-1, minRowMean, maxRowMean, sumRowMean/float64(height),
		minRowBias, maxRowBias, sumRowBias/float64(height))

	top := make([]RowDiffSummary, len(rows))
	copy(top, rows)
	for i := 0; i < len(top); i++ {
		for j := i + 1; j < len(top); j++ {
			if top[j].MeanAbs > top[i].MeanAbs {
				top[i], top[j] = top[j], top[i]
			}
		}
	}
	limit := 8
	if len(top) < limit {
		limit = len(top)
	}
	for i := 0; i < limit; i++ {
		r := top[i]
		t.Logf("  top row y=%4d: bias=%+.6f mean_abs=%.6f max_abs=%.6f rmse=%.6f",
			r.Row, r.Bias, r.MeanAbs, r.MaxAbs, r.RMSE)
	}
}
