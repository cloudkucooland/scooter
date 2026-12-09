package rknn

import (
	"encoding/binary"
	"fmt"
	"image"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func vaeOutputShape(attr TensorAttr) (channels, height, width int) {
	if attr.NDims == 4 {
		if attr.Fmt == RKNN_TENSOR_NHWC {
			return int(attr.Dims[3]), int(attr.Dims[1]), int(attr.Dims[2])
		}
		return int(attr.Dims[1]), int(attr.Dims[2]), int(attr.Dims[3])
	}
	return 3, 1024, 1024
}

func tensorFloat32ToRGBA(nchw []float32, channels, height, width int) (*image.RGBA, error) {
	if channels != 3 {
		return nil, fmt.Errorf("expected 3 channels, got %d", channels)
	}
	plane := height * width
	if len(nchw) != channels*plane {
		return nil, fmt.Errorf("float32 output length %d, want %d", len(nchw), channels*plane)
	}
	img := image.NewRGBA(image.Rect(0, 0, width, height))
	for i := 0; i < plane; i++ {
		dst := i * 4
		for c := 0; c < 3; c++ {
			img.Pix[dst+c] = floatToUint8(nchw[c*plane+i])
		}
		img.Pix[dst+3] = 255
	}
	return img, nil
}

func saveVAEOutputArtifacts(t *testing.T, rawOut []float32, attr TensorAttr, outDir, stem string) {
	t.Helper()
	if outDir == "" {
		return
	}
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		t.Fatalf("MkdirAll(%s): %v", outDir, err)
	}
	if err := SaveFloat32Bin(filepath.Join(outDir, stem+".bin"), rawOut); err != nil {
		t.Fatalf("SaveFloat32Bin(%s): %v", filepath.Join(outDir, stem+".bin"), err)
	}

	channels, height, width := vaeOutputShape(attr)
	if channels != 3 {
		t.Fatalf("cannot save RGB PNG for VAE output with %d channels", channels)
	}
	nchw := make([]float32, len(rawOut))
	if attr.Fmt == RKNN_TENSOR_NHWC {
		plane := height * width
		for i := 0; i < plane; i++ {
			src := i * 3
			nchw[0*plane+i] = rawOut[src+0]
			nchw[1*plane+i] = rawOut[src+1]
			nchw[2*plane+i] = rawOut[src+2]
		}
	} else {
		copy(nchw, rawOut)
	}

	img, err := tensorFloat32ToRGBA(nchw, channels, height, width)
	if err != nil {
		t.Fatalf("tensorFloat32ToRGBA: %v", err)
	}
	file, err := os.Create(filepath.Join(outDir, stem+".png"))
	if err != nil {
		t.Fatalf("Create(%s): %v", filepath.Join(outDir, stem+".png"), err)
	}
	if err := png.Encode(file, img); err != nil {
		_ = file.Close()
		t.Fatalf("png.Encode(%s): %v", filepath.Join(outDir, stem+".png"), err)
	}
	if err := file.Close(); err != nil {
		t.Fatalf("close PNG: %v", err)
	}
}

// TestInspectVAEDump analyzes a dumped vae_out_nchw.bin file for out-of-range
// floats, NaNs/Infs, and anomalies in the top-left corner region.
//
// Usage:
//
//	RKNN_VAE_DUMP_PATH=/tmp/vae-dump-.../vae_out_nchw.bin go test ./pkg/rknn -run TestInspectVAEDump -v
//
// or set RKNN_VAE_DUMP_DIR=/tmp/vae-dump-... (defaults to vae_out_nchw.bin inside it).
func TestInspectVAEDump(t *testing.T) {
	dumpPath := os.Getenv("RKNN_VAE_DUMP_PATH")
	if dumpPath == "" {
		if dir := os.Getenv("RKNN_VAE_DUMP_DIR"); dir != "" {
			dumpPath = filepath.Join(dir, "vae_out_nchw.bin")
		}
	}
	if dumpPath == "" {
		t.Skip("set RKNN_VAE_DUMP_PATH or RKNN_VAE_DUMP_DIR to inspect vae_out_nchw.bin")
	}

	const (
		defaultWidth  = 1024
		defaultHeight = 1024
	)
	width, height := vaeEnvInt(t, "RKNN_VAE_DUMP_WIDTH", defaultWidth), vaeEnvInt(t, "RKNN_VAE_DUMP_HEIGHT", defaultHeight)
	if width <= 0 || height <= 0 {
		t.Fatalf("RKNN_VAE_DUMP_WIDTH and RKNN_VAE_DUMP_HEIGHT must be positive")
	}
	plane, elems := width*height, 3*width*height

	data, err := os.ReadFile(dumpPath)
	if err != nil {
		t.Fatalf("read %s: %v", dumpPath, err)
	}
	if len(data) != elems*4 {
		t.Fatalf("unexpected byte size in %s: got %d, want %d (%dx%dx3 float32)", dumpPath, len(data), elems*4, width, height)
	}

	minV := float32(math.Inf(1))
	maxV := float32(math.Inf(-1))
	tlMin := float32(math.Inf(1))
	tlMax := float32(math.Inf(-1))

	var nanCount, infCount, oobCount, tlOOBCount int
	topLeftWidth := vaeEnvInt(t, "RKNN_VAE_TOP_LEFT_WIDTH", 64)
	topLeftHeight := vaeEnvInt(t, "RKNN_VAE_TOP_LEFT_HEIGHT", 32)

	for c := 0; c < 3; c++ {
		cOff := c * plane
		for y := 0; y < height; y++ {
			rOff := cOff + y*width
			for x := 0; x < width; x++ {
				idx := rOff + x
				bits := binary.LittleEndian.Uint32(data[idx*4 : idx*4+4])
				v := math.Float32frombits(bits)

				if math.IsNaN(float64(v)) {
					nanCount++
					continue
				}
				if math.IsInf(float64(v), 0) {
					infCount++
					continue
				}

				oob := v < -1.0 || v > 1.0
				if oob {
					oobCount++
				}
				if v < minV {
					minV = v
				}
				if v > maxV {
					maxV = v
				}

				if y < topLeftHeight && x < topLeftWidth {
					if v < tlMin {
						tlMin = v
					}
					if v > tlMax {
						tlMax = v
					}
					if oob {
						tlOOBCount++
					}
				}
			}
		}
	}

	fmt.Printf("dump=%s\n", dumpPath)
	fmt.Printf("all: min=%g max=%g oob(<-1 or >1)=%d nan=%d inf=%d\n", minV, maxV, oobCount, nanCount, infCount)
	fmt.Printf("top-left (x<64, y<32): min=%g max=%g oob=%d\n", tlMin, tlMax, tlOOBCount)
	maxNaN := vaeEnvInt(t, "RKNN_VAE_MAX_NAN", 0)
	maxInf := vaeEnvInt(t, "RKNN_VAE_MAX_INF", 0)
	maxOOB := vaeEnvInt(t, "RKNN_VAE_MAX_OOB", 0)
	maxTLOOB := vaeEnvInt(t, "RKNN_VAE_MAX_TOP_LEFT_OOB", 0)
	if nanCount > maxNaN {
		t.Errorf("VAE dump has %d NaNs; limit is %d", nanCount, maxNaN)
	}
	if infCount > maxInf {
		t.Errorf("VAE dump has %d Infs; limit is %d", infCount, maxInf)
	}
	if oobCount > maxOOB {
		t.Errorf("VAE dump has %d values outside [-1,1]; limit is %d", oobCount, maxOOB)
	}
	if tlOOBCount > maxTLOOB {
		t.Errorf("VAE dump top-left region has %d values outside [-1,1]; limit is %d", tlOOBCount, maxTLOOB)
	}
}

// TestInspectVAEInputAndRunDecoder inspects vae_in_nchw.bin (1x4x128x128 float32)
// and optionally runs a standalone vae_decoder/model.rknn against it, reporting
// output min/max, out-of-range counts, and top-left region stats.
//
// Usage:
//
//	RKNN_VAE_DUMP_DIR=/tmp/vae-dump-brass-... \
//	RKNN_VAE_MODEL_PATH=/home/scot/3588-stuff/rknn-models/danielferr85-lcm-ssd-1b-rknn-2.3.2-rk3588/vae_decoder/model.rknn \
//	  go test ./pkg/rknn -run TestInspectVAEInputAndRunDecoder -v
func TestInspectVAEInputAndRunDecoder(t *testing.T) {
	dumpDir := os.Getenv("RKNN_VAE_DUMP_DIR")
	if dumpDir == "" {
		t.Skip("set RKNN_VAE_DUMP_DIR to inspect vae_in_nchw.bin")
	}

	inPath := filepath.Join(dumpDir, "vae_in_nchw.bin")
	inData, err := os.ReadFile(inPath)
	if err != nil {
		t.Fatalf("read %s: %v", inPath, err)
	}

	const (
		latC     = 4
		latH     = 128
		latW     = 128
		latPlane = latH * latW
		latElems = latC * latPlane
	)
	if len(inData) != latElems*4 {
		t.Fatalf("unexpected vae_in_nchw.bin byte size: got %d, want %d", len(inData), latElems*4)
	}

	latents := make([]float32, latElems)
	inMin := float32(math.Inf(1))
	inMax := float32(math.Inf(-1))
	var inNaN, inInf int
	for i := 0; i < latElems; i++ {
		v := math.Float32frombits(binary.LittleEndian.Uint32(inData[i*4 : i*4+4]))
		latents[i] = v
		if math.IsNaN(float64(v)) {
			inNaN++
			continue
		}
		if math.IsInf(float64(v), 0) {
			inInf++
			continue
		}
		if v < inMin {
			inMin = v
		}
		if v > inMax {
			inMax = v
		}
	}
	fmt.Printf("input=%s min=%g max=%g nan=%d inf=%d\n", inPath, inMin, inMax, inNaN, inInf)
	if inNaN > 0 {
		t.Errorf("VAE input contains %d NaNs", inNaN)
	}
	if inInf > 0 {
		t.Errorf("VAE input contains %d Infs", inInf)
	}

	vaeModelPath := os.Getenv("RKNN_VAE_MODEL_PATH")
	if vaeModelPath == "" {
		return
	}
	if _, err := os.Stat(vaeModelPath); err != nil {
		t.Fatalf("stat %s: %v", vaeModelPath, err)
	}
	if err := LoadLibrary(); err != nil {
		t.Fatalf("LoadLibrary: %v", err)
	}

	ctx := &RKNNContext{}
	if err := ctx.Init(vaeModelPath); err != nil {
		t.Fatalf("Init(%s): %v", vaeModelPath, err)
	}
	defer func() { _ = ctx.Close() }()

	if err := ctx.SetCoreMask(RKNN_NPU_CORE_0_1_2); err != nil {
		t.Fatalf("SetCoreMask: %v", err)
	}

	inAttrs, outAttrs, err := ctx.QueryIO()
	if err != nil {
		t.Fatalf("QueryIO: %v", err)
	}
	if len(inAttrs) == 0 || len(outAttrs) == 0 {
		t.Fatalf("unexpected VAE IO counts: in=%d out=%d", len(inAttrs), len(outAttrs))
	}

	// Match decodeVAE's SDXL/SSD-1B latent scaling (1 / 0.13025) and layout formatting.
	invScale := float32(1.0) / sdxlVAEScaleFactor
	scaled := make([]float32, len(latents))
	if inAttrs[0].Fmt == RKNN_TENSOR_NHWC {
		for hw := 0; hw < latPlane; hw++ {
			dst := hw * 4
			scaled[dst+0] = latents[0*latPlane+hw] * invScale
			scaled[dst+1] = latents[1*latPlane+hw] * invScale
			scaled[dst+2] = latents[2*latPlane+hw] * invScale
			scaled[dst+3] = latents[3*latPlane+hw] * invScale
		}
	} else {
		for i, v := range latents {
			scaled[i] = v * invScale
		}
	}

	bufs, err := allocIOBuffersFromAttrs(ctx, inAttrs, outAttrs, map[int]uint64{0: uint64(len(scaled))})
	if err != nil {
		t.Fatalf("allocIOBuffersFromAttrs: %v", err)
	}
	defer bufs.free()

	if err := copyTensorFloat32ToMem(bufs.inMems[0], bufs.inputsAttr[0], scaled); err != nil {
		t.Fatalf("copyTensorFloat32ToMem: %v", err)
	}
	if err := bufs.runOnly(); err != nil {
		t.Fatalf("runOnly: %v", err)
	}

	rawOut, err := tensorMemToFloat32(bufs.outMems[0], bufs.outputsAttr[0])
	if err != nil {
		t.Fatalf("tensorMemToFloat32: %v", err)
	}
	saveVAEOutputArtifacts(t, rawOut, bufs.outputsAttr[0],
		os.Getenv("RKNN_VAE_SAVE_OUT_DIR"), "standalone_output")

	outChannels, outH, outW := vaeOutputShape(bufs.outputsAttr[0])
	outPlane := outW * outH
	outElems := outChannels * outPlane
	if len(rawOut) != outElems {
		t.Fatalf("standalone VAE output length %d, want %d (%dx%dx%d)",
			len(rawOut), outElems, outChannels, outH, outW)
	}

	nchwOut := make([]float32, outElems)
	if bufs.outputsAttr[0].Fmt == RKNN_TENSOR_NHWC {
		for idx := 0; idx < outPlane; idx++ {
			srcOff := idx * outChannels
			for c := 0; c < outChannels; c++ {
				nchwOut[c*outPlane+idx] = rawOut[srcOff+c]
			}
		}
	} else {
		copy(nchwOut, rawOut[:outElems])
	}

	outMin := float32(math.Inf(1))
	outMax := float32(math.Inf(-1))
	tlMin := float32(math.Inf(1))
	tlMax := float32(math.Inf(-1))
	var oobCount, tlOOBCount, nanCount, infCount int

	topLeftWidth := vaeEnvInt(t, "RKNN_VAE_TOP_LEFT_WIDTH", 64)
	topLeftHeight := vaeEnvInt(t, "RKNN_VAE_TOP_LEFT_HEIGHT", 32)
	for c := 0; c < outChannels; c++ {
		cOff := c * outPlane
		for y := 0; y < outH; y++ {
			rOff := cOff + y*outW
			for x := 0; x < outW; x++ {
				v := nchwOut[rOff+x]
				if math.IsNaN(float64(v)) {
					nanCount++
					continue
				}
				if math.IsInf(float64(v), 0) {
					infCount++
					continue
				}
				oob := v < -1.0 || v > 1.0
				if oob {
					oobCount++
				}
				if v < outMin {
					outMin = v
				}
				if v > outMax {
					outMax = v
				}
				if y < topLeftHeight && x < topLeftWidth {
					if v < tlMin {
						tlMin = v
					}
					if v > tlMax {
						tlMax = v
					}
					if oob {
						tlOOBCount++
					}
				}
			}
		}
	}

	fmt.Printf("vae_model=%s fmt=%s\n", vaeModelPath, rknnFmtName(bufs.outputsAttr[0].Fmt))
	fmt.Printf("all: min=%g max=%g oob(<-1 or >1)=%d nan=%d inf=%d\n", outMin, outMax, oobCount, nanCount, infCount)
	fmt.Printf("top-left (x<64, y<32): min=%g max=%g oob=%d\n", tlMin, tlMax, tlOOBCount)
	if nanCount > vaeEnvInt(t, "RKNN_VAE_MAX_NAN", 0) {
		t.Errorf("standalone VAE output contains %d NaNs", nanCount)
	}
	if infCount > vaeEnvInt(t, "RKNN_VAE_MAX_INF", 0) {
		t.Errorf("standalone VAE output contains %d Infs", infCount)
	}
	if oobCount > vaeEnvInt(t, "RKNN_VAE_MAX_OOB", 0) {
		t.Errorf("standalone VAE output has %d values outside [-1,1]", oobCount)
	}
	if tlOOBCount > vaeEnvInt(t, "RKNN_VAE_MAX_TOP_LEFT_OOB", 0) {
		t.Errorf("standalone VAE top-left output has %d values outside [-1,1]", tlOOBCount)
	}
}

// TestInspectVAEInputRegionsAndClamp inspects spatial latent magnitudes in
// vae_in_nchw.bin (1x4x128x128) and optionally tests clamping latents prior to
// 1/sdxlVAEScaleFactor scaling when decoding through RKNN_VAE_MODEL_PATH.
//
// Usage:
//
//	RKNN_VAE_DUMP_DIR=/tmp/vae-dump-brass-20261208-112354 \
//	RKNN_VAE_CLAMP_MAX=6.0 \
//	RKNN_VAE_MODEL_PATH=/home/scot/3588-stuff/rknn-models/scooter-lcm-ssd-1b-3588/vae_decoder/model.rknn \
//	  go test ./pkg/rknn -run TestInspectVAEInputRegionsAndClamp -v
func TestInspectVAEInputRegionsAndClamp(t *testing.T) {
	dumpDir := os.Getenv("RKNN_VAE_DUMP_DIR")
	if dumpDir == "" {
		t.Skip("set RKNN_VAE_DUMP_DIR to inspect vae_in_nchw.bin")
	}

	inPath := filepath.Join(dumpDir, "vae_in_nchw.bin")
	inData, err := os.ReadFile(inPath)
	if err != nil {
		t.Fatalf("read %s: %v", inPath, err)
	}

	const (
		latC     = 4
		latH     = 128
		latW     = 128
		latPlane = latH * latW
		latElems = latC * latPlane
	)
	if len(inData) != latElems*4 {
		t.Fatalf("unexpected vae_in_nchw.bin byte size: got %d, want %d", len(inData), latElems*4)
	}

	latents := make([]float32, latElems)
	allMin, allMax := float32(math.Inf(1)), float32(math.Inf(-1))
	tlMin, tlMax := float32(math.Inf(1)), float32(math.Inf(-1))
	var gt6, gt10 int

	for c := 0; c < latC; c++ {
		cOff := c * latPlane
		for y := 0; y < latH; y++ {
			rOff := cOff + y*latW
			for x := 0; x < latW; x++ {
				v := math.Float32frombits(binary.LittleEndian.Uint32(inData[(rOff+x)*4 : (rOff+x)*4+4]))
				latents[rOff+x] = v
				if v < allMin {
					allMin = v
				}
				if v > allMax {
					allMax = v
				}
				absV := math.Abs(float64(v))
				if absV > 6.0 {
					gt6++
				}
				if absV > 10.0 {
					gt10++
				}
				// 8x downsampling: x<64, y<32 in 1024x1024 corresponds to x<8, y<4 in 128x128 latents.
				if y < 4 && x < 8 {
					if v < tlMin {
						tlMin = v
					}
					if v > tlMax {
						tlMax = v
					}
				}
			}
		}
	}

	fmt.Printf("latents all: min=%g max=%g |v|>6:%d |v|>10:%d\n", allMin, allMax, gt6, gt10)
	fmt.Printf("latents top-left (x<8, y<4): min=%g max=%g (post-unscale 1/0.13025: [%g, %g])\n",
		tlMin, tlMax, tlMin/sdxlVAEScaleFactor, tlMax/sdxlVAEScaleFactor)

	var clampMax float32
	if rawClamp := os.Getenv("RKNN_VAE_CLAMP_MAX"); rawClamp != "" {
		var parsed float64
		if _, err := fmt.Sscanf(rawClamp, "%f", &parsed); err != nil || parsed <= 0 {
			t.Fatalf("invalid RKNN_VAE_CLAMP_MAX %q: %v", rawClamp, err)
		}
		clampMax = float32(parsed)
	}

	vaeModelPath := os.Getenv("RKNN_VAE_MODEL_PATH")
	if vaeModelPath == "" || clampMax == 0 {
		return
	}
	if _, err := os.Stat(vaeModelPath); err != nil {
		t.Fatalf("stat %s: %v", vaeModelPath, err)
	}
	if err := LoadLibrary(); err != nil {
		t.Fatalf("LoadLibrary: %v", err)
	}

	ctx := &RKNNContext{}
	if err := ctx.Init(vaeModelPath); err != nil {
		t.Fatalf("Init(%s): %v", vaeModelPath, err)
	}
	defer func() { _ = ctx.Close() }()

	if err := ctx.SetCoreMask(RKNN_NPU_CORE_0_1_2); err != nil {
		t.Fatalf("SetCoreMask: %v", err)
	}

	inAttrs, outAttrs, err := ctx.QueryIO()
	if err != nil {
		t.Fatalf("QueryIO: %v", err)
	}

	invScale := float32(1.0) / sdxlVAEScaleFactor
	scaled := make([]float32, len(latents))
	if inAttrs[0].Fmt == RKNN_TENSOR_NHWC {
		for hw := 0; hw < latPlane; hw++ {
			dst := hw * 4
			for c := 0; c < latC; c++ {
				v := latents[c*latPlane+hw]
				if v > clampMax {
					v = clampMax
				} else if v < -clampMax {
					v = -clampMax
				}
				scaled[dst+c] = v * invScale
			}
		}
	} else {
		for i, v := range latents {
			if v > clampMax {
				v = clampMax
			} else if v < -clampMax {
				v = -clampMax
			}
			scaled[i] = v * invScale
		}
	}

	bufs, err := allocIOBuffersFromAttrs(ctx, inAttrs, outAttrs, map[int]uint64{0: uint64(len(scaled))})
	if err != nil {
		t.Fatalf("allocIOBuffersFromAttrs: %v", err)
	}
	defer bufs.free()

	if err := copyTensorFloat32ToMem(bufs.inMems[0], bufs.inputsAttr[0], scaled); err != nil {
		t.Fatalf("copyTensorFloat32ToMem: %v", err)
	}
	if err := bufs.runOnly(); err != nil {
		t.Fatalf("runOnly: %v", err)
	}

	rawOut, err := tensorMemToFloat32(bufs.outMems[0], bufs.outputsAttr[0])
	if err != nil {
		t.Fatalf("tensorMemToFloat32: %v", err)
	}
	saveVAEOutputArtifacts(t, rawOut, bufs.outputsAttr[0],
		os.Getenv("RKNN_VAE_SAVE_OUT_DIR"), "clamped_output")

	outChannels, outH, outW := vaeOutputShape(bufs.outputsAttr[0])
	outPlane := outW * outH
	outElems := outChannels * outPlane
	if len(rawOut) != outElems {
		t.Fatalf("clamped standalone VAE output length %d, want %d (%dx%dx%d)",
			len(rawOut), outElems, outChannels, outH, outW)
	}
	nchwOut := make([]float32, outElems)
	if bufs.outputsAttr[0].Fmt == RKNN_TENSOR_NHWC {
		for idx := 0; idx < outPlane; idx++ {
			srcOff := idx * outChannels
			for c := 0; c < outChannels; c++ {
				nchwOut[c*outPlane+idx] = rawOut[srcOff+c]
			}
		}
	} else {
		copy(nchwOut, rawOut[:outElems])
	}

	outMin, outMax := float32(math.Inf(1)), float32(math.Inf(-1))
	tlOutMin, tlOutMax := float32(math.Inf(1)), float32(math.Inf(-1))
	var oobCount, tlOOBCount, nanCount, infCount int
	topLeftWidth := vaeEnvInt(t, "RKNN_VAE_TOP_LEFT_WIDTH", 64)
	topLeftHeight := vaeEnvInt(t, "RKNN_VAE_TOP_LEFT_HEIGHT", 32)

	for c := 0; c < outChannels; c++ {
		cOff := c * outPlane
		for y := 0; y < outH; y++ {
			rOff := cOff + y*outW
			for x := 0; x < outW; x++ {
				v := nchwOut[rOff+x]
				if math.IsNaN(float64(v)) {
					nanCount++
					continue
				}
				if math.IsInf(float64(v), 0) {
					infCount++
					continue
				}
				oob := v < -1.0 || v > 1.0
				if oob {
					oobCount++
				}
				if v < outMin {
					outMin = v
				}
				if v > outMax {
					outMax = v
				}
				if y < topLeftHeight && x < topLeftWidth {
					if v < tlOutMin {
						tlOutMin = v
					}
					if v > tlOutMax {
						tlOutMax = v
					}
					if oob {
						tlOOBCount++
					}
				}
			}
		}
	}

	fmt.Printf("clamped(±%g) all: min=%g max=%g oob=%d\n", clampMax, outMin, outMax, oobCount)
	fmt.Printf("clamped(±%g) top-left (x<64, y<32): min=%g max=%g oob=%d\n", clampMax, tlOutMin, tlOutMax, tlOOBCount)
	if nanCount > vaeEnvInt(t, "RKNN_VAE_MAX_NAN", 0) {
		t.Errorf("clamped standalone VAE output contains %d NaNs", nanCount)
	}
	if infCount > vaeEnvInt(t, "RKNN_VAE_MAX_INF", 0) {
		t.Errorf("clamped standalone VAE output contains %d Infs", infCount)
	}
	if oobCount > vaeEnvInt(t, "RKNN_VAE_MAX_OOB", 0) {
		t.Errorf("clamped standalone VAE output has %d values outside [-1,1]", oobCount)
	}
	if tlOOBCount > vaeEnvInt(t, "RKNN_VAE_MAX_TOP_LEFT_OOB", 0) {
		t.Errorf("clamped standalone VAE top-left output has %d values outside [-1,1]", tlOOBCount)
	}
}
