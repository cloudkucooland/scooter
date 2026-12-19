package rknn

import (
	"context"
	"encoding/binary"
	"fmt"
	"image"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"unsafe"
)

// TensorStats summarizes numerical health of a float32 slice.
type TensorStats struct {
	Count    int
	Min      float32
	Max      float32
	Mean     float64
	Std      float64
	NaNCount int
	InfCount int
}

func ComputeTensorStats(data []float32) TensorStats {
	if len(data) == 0 {
		return TensorStats{}
	}
	st := TensorStats{
		Count: len(data),
		Min:   float32(math.Inf(1)),
		Max:   float32(math.Inf(-1)),
	}
	var sum, sumSq float64
	valid := 0
	for _, v := range data {
		f := float64(v)
		if math.IsNaN(f) {
			st.NaNCount++
			continue
		}
		if math.IsInf(f, 0) {
			st.InfCount++
			continue
		}
		if v < st.Min {
			st.Min = v
		}
		if v > st.Max {
			st.Max = v
		}
		sum += f
		sumSq += f * f
		valid++
	}
	if valid > 0 {
		st.Mean = sum / float64(valid)
		variance := (sumSq / float64(valid)) - (st.Mean * st.Mean)
		if variance > 0 {
			st.Std = math.Sqrt(variance)
		}
	} else {
		st.Min = 0
		st.Max = 0
	}
	return st
}

func (s TensorStats) String() string {
	return fmt.Sprintf("n=%d min=%.5f max=%.5f mean=%.5f std=%.5f nan=%d inf=%d",
		s.Count, s.Min, s.Max, s.Mean, s.Std, s.NaNCount, s.InfCount)
}

func diagnosticsEnabled() bool {
	return os.Getenv("RKNN_DEBUG_DIAG") == "1"
}

func diagPrintf(format string, args ...any) {
	if diagnosticsEnabled() {
		fmt.Printf(format, args...)
	}
}

func tensorFmtName(f uint32) string {
	switch f {
	case RKNN_TENSOR_NCHW:
		return "NCHW"
	case RKNN_TENSOR_NHWC:
		return "NHWC"
	default:
		return fmt.Sprintf("FMT(%d)", f)
	}
}

func tensorTypeName(t uint32) string {
	switch t {
	case RKNN_TENSOR_FLOAT32:
		return "FLOAT32"
	case RKNN_TENSOR_FLOAT16:
		return "FLOAT16"
	case RKNN_TENSOR_INT32:
		return "INT32"
	case RKNN_TENSOR_INT64:
		return "INT64"
	default:
		return fmt.Sprintf("TYPE(%d)", t)
	}
}

func formatDims(attr TensorAttr) string {
	dims := make([]string, attr.NDims)
	for i := uint32(0); i < attr.NDims && i < RKNN_MAX_DIMS; i++ {
		dims[i] = fmt.Sprintf("%d", attr.Dims[i])
	}
	return "[" + strings.Join(dims, "x") + "]"
}

// DumpSubmodelIO prints the exact RKNN TensorAttr metadata for every submodel.
// Check for:
//   - WStride/HStride values that require non-packed tensor access
//   - SizeWithPad > Size (allocation size; it does not by itself define row pitch)
//   - Fmt mismatches (NCHW vs NHWC)
//   - Unexpected quantization types (TYPE(...) other than FLOAT16/FLOAT32)
func (p *Pipeline) DumpSubmodelIO() error {
	if err := p.WriteEffectiveConfig(os.Stdout); err != nil {
		return err
	}

	submodels := []string{"text_encoder", "unet", "vae_decoder"}
	if !p.IsSD15 {
		submodels = append([]string{"text_encoder", "text_encoder_2"}, submodels[1:]...)
	}

	fmt.Printf("=== Pipeline Config ===\n")
	fmt.Printf("IsSD15=%v UseCFG=%v Width=%d Height=%d VAEScale=%.5f\n",
		p.IsSD15, p.UseCFG, p.Width, p.Height, p.VAEScale)
	fmt.Printf("UNetInIsNHWC=%v VAEInIsNHWC=%v VAEIsNHWC=%v\n",
		p.UNetInIsNHWC, p.VAEInIsNHWC, p.VAEIsNHWC)
	if p.Sched != nil {
		fmt.Printf("Scheduler: mode=%s steps=%d predType=%s timesteps=%v\n",
			p.Sched.Mode, p.Sched.Steps, p.Sched.predictionType, p.Sched.Timesteps)
	}

	for _, sub := range submodels {
		ctx, err := p.openSubmodel(sub)
		if err != nil {
			return fmt.Errorf("open %s: %w", sub, err)
		}
		ins, outs, err := ctx.QueryIO()
		_ = ctx.Close()
		if err != nil {
			return fmt.Errorf("query %s: %w", sub, err)
		}

		fmt.Printf("\n=== Submodel: %s ===\n", sub)
		for _, a := range ins {
			fmt.Printf("  IN [%d] name=%q dims=%s fmt=%s type=%s nElems=%d size=%d sizeWithPad=%d wStride=%d hStride=%d\n",
				a.Index, normalizedTensorName(a), formatDims(a), tensorFmtName(a.Fmt),
				tensorTypeName(a.Type), a.NElems, a.Size, a.SizeWithPad, a.WStride, a.HStride)
		}
		for _, a := range outs {
			fmt.Printf("  OUT[%d] name=%q dims=%s fmt=%s type=%s nElems=%d size=%d sizeWithPad=%d wStride=%d hStride=%d\n",
				a.Index, normalizedTensorName(a), formatDims(a), tensorFmtName(a.Fmt),
				tensorTypeName(a.Type), a.NElems, a.Size, a.SizeWithPad, a.WStride, a.HStride)
		}
	}
	return nil
}

// SaveFloat32Bin writes a raw little-endian float32 slice to disk for Python/ONNX comparison.
func SaveFloat32Bin(path string, data []float32) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	return binary.Write(f, binary.LittleEndian, data)
}

// LoadFloat32Bin reads a raw little-endian float32 tensor dumped from Python/ONNX.
func LoadFloat32Bin(path string) ([]float32, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(raw)%4 != 0 {
		return nil, fmt.Errorf("file %s byte length %d is not a multiple of 4", path, len(raw))
	}
	out := make([]float32, len(raw)/4)
	for i := range out {
		bits := binary.LittleEndian.Uint32(raw[i*4 : (i+1)*4])
		out[i] = math.Float32frombits(bits)
	}
	return out, nil
}

// GenerateWithDiagnostics runs an SDXL generation pass while logging tensor statistics
// at every stage and saving intermediate float32 tensors into outDir.
func (p *Pipeline) GenerateWithDiagnostics(ctx context.Context, prompt string, seed int64, outDir string) (*image.RGBA, error) {
	if p.IsSD15 {
		return nil, fmt.Errorf("GenerateWithDiagnostics currently targets SDXL")
	}
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return nil, err
	}

	ids1, ids2 := p.Tok.EncodeDual(prompt)
	promptEmbeds, pooledEmbeds, err := p.encodeDualText(ctx, ids1, ids2)
	if err != nil {
		return nil, fmt.Errorf("encodeDualText: %w", err)
	}
	diagPrintf("[DIAG] promptEmbeds: %s\n", ComputeTensorStats(promptEmbeds))
	diagPrintf("[DIAG] pooledEmbeds: %s\n", ComputeTensorStats(pooledEmbeds))
	_ = SaveFloat32Bin(filepath.Join(outDir, "prompt_embeds.bin"), promptEmbeds)
	_ = SaveFloat32Bin(filepath.Join(outDir, "pooled_embeds.bin"), pooledEmbeds)

	unet, err := p.openSubmodel("unet")
	if err != nil {
		return nil, err
	}
	defer func() {
		if unet != nil {
			_ = unet.Close()
		}
	}()

	inputsAttr, outputsAttr, err := unet.QueryIO()
	if err != nil {
		return nil, err
	}

	latents, latentH, latentW := p.initLatents(seed)
	diagPrintf("[DIAG] initLatents (seed=%d): %s\n", seed, ComputeTensorStats(latents))
	_ = SaveFloat32Bin(filepath.Join(outDir, "latents_init.bin"), latents)

	guidanceScale := p.EffectiveGuidance(p.GuidanceScale)
	timestepCond := getGuidanceScaleEmbedding(guidanceScale)
	timeIDs := []float32{
		float32(p.Height), float32(p.Width),
		0, 0,
		float32(p.Height), float32(p.Width),
	}
	diagPrintf("[DIAG] guidanceScale=%.3f timestepCond: %s\n", guidanceScale, ComputeTensorStats(timestepCond))

	binding, err := resolveSDXLUNetInputs(inputsAttr, len(latents), len(promptEmbeds), len(timestepCond), len(timeIDs), len(pooledEmbeds))
	if err != nil {
		return nil, err
	}
	diagPrintf("[DIAG] SDXL UNet binding: %+v\n", binding)

	minSizes := map[int]uint64{
		binding.sampleIdx:              uint64(len(latents)),
		binding.encoderHiddenStatesIdx: uint64(len(promptEmbeds)),
		binding.textEmbedsIdx:          uint64(len(pooledEmbeds)),
		binding.timeIDsIdx:             uint64(len(timeIDs)),
	}
	if binding.timestepCondIdx >= 0 {
		minSizes[binding.timestepCondIdx] = uint64(len(timestepCond))
	}

	bufs, err := allocIOBuffersFromAttrs(unet, inputsAttr, outputsAttr, minSizes)
	if err != nil {
		return nil, err
	}
	defer func() {
		if bufs != nil {
			bufs.free()
		}
	}()

	if binding.timestepCondIdx >= 0 {
		if err := copyTensorFloat32ToMem(bufs.inMems[binding.timestepCondIdx], bufs.inputsAttr[binding.timestepCondIdx], timestepCond); err != nil {
			return nil, err
		}
	}
	if err := copyTensorFloat32ToMem(bufs.inMems[binding.timeIDsIdx], bufs.inputsAttr[binding.timeIDsIdx], timeIDs); err != nil {
		return nil, err
	}
	if err := copyTensorFloat32ToMem(bufs.inMems[binding.encoderHiddenStatesIdx], bufs.inputsAttr[binding.encoderHiddenStatesIdx], promptEmbeds); err != nil {
		return nil, err
	}
	if err := copyTensorFloat32ToMem(bufs.inMems[binding.textEmbedsIdx], bufs.inputsAttr[binding.textEmbedsIdx], pooledEmbeds); err != nil {
		return nil, err
	}

	var scaledIn, nhwcIn, rawOut, condOut []float32
	for {
		timestep, ok := p.Sched.NextTimestep()
		if !ok {
			break
		}
		stepNum := p.Sched.stepIndex

		scaledIn = p.Sched.ScaleModelInputInto(scaledIn, latents, timestep)
		scaledLatents, err := p.formatLatentForInputInto(nhwcIn, scaledIn, bufs.inputsAttr[binding.sampleIdx], latentH, latentW)
		if err != nil {
			return nil, err
		}
		if p.UNetInIsNHWC || bufs.inputsAttr[binding.sampleIdx].Fmt == RKNN_TENSOR_NHWC {
			nhwcIn = scaledLatents
		}

		if err := copyTensorFloat32ToMem(bufs.inMems[binding.sampleIdx], bufs.inputsAttr[binding.sampleIdx], scaledLatents); err != nil {
			return nil, err
		}
		if err := writeTimestepToMem(bufs.inMems[binding.timestepIdx], bufs.inputsAttr[binding.timestepIdx], timestep); err != nil {
			return nil, err
		}

		if bufs.outputsAttr[0].Fmt == RKNN_TENSOR_NHWC {
			rawOut, _ = bufs.runAndReadFirstOutputInto(rawOut)
			condOut, err = p.formatLatentFromOutputInto(condOut, rawOut, bufs.outputsAttr[0], latentH, latentW)
		} else {
			condOut, err = bufs.runAndReadFirstOutputInto(condOut)
		}
		if err != nil {
			return nil, err
		}

		diagPrintf("[DIAG] step=%d t=%d unetOut: %s\n", stepNum, timestep, ComputeTensorStats(condOut))
		if stepNum == 0 {
			_ = SaveFloat32Bin(filepath.Join(outDir, "unet_step0_out.bin"), condOut)
		}

		latents = p.Sched.StepInto(latents, condOut, timestep, latents)
		diagPrintf("[DIAG] step=%d t=%d latentsNext: %s\n", stepNum, timestep, ComputeTensorStats(latents))
	}

	// Release UNet IO buffers and handle before initializing the large VAE decoder on CMA.
	bufs.free()
	bufs = nil
	_ = unet.Close()
	unet = nil
	promptEmbeds = nil
	pooledEmbeds = nil
	scaledIn = nil
	nhwcIn = nil
	rawOut = nil
	condOut = nil
	runtime.GC()

	_ = SaveFloat32Bin(filepath.Join(outDir, "latents_final.bin"), latents)
	return p.DecodeVAEWithDiagnostics(latents, outDir)
}

// DecodeVAEWithDiagnostics runs vae_decoder on NCHW latents, logs raw VAE output stats
// before uint8 clamping, dumps vae_raw_out.bin, and saves decoded.png.
func (p *Pipeline) DecodeVAEWithDiagnostics(latents []float32, outDir string) (*image.RGBA, error) {
	latentH, latentW := p.Height/8, p.Width/8
	if err := validateLatentSize(latents, latentH, latentW); err != nil {
		return nil, err
	}
	vae, err := p.openSubmodel("vae_decoder")
	if err != nil {
		return nil, err
	}
	defer func() { _ = vae.Close() }()

	invScale := float32(1.0) / p.VAEScale
	scaled := make([]float32, len(latents))
	if p.VAEInIsNHWC {
		plane := latentH * latentW
		for hw := 0; hw < plane; hw++ {
			dst := hw * 4
			scaled[dst+0] = latents[0*plane+hw] * invScale
			scaled[dst+1] = latents[1*plane+hw] * invScale
			scaled[dst+2] = latents[2*plane+hw] * invScale
			scaled[dst+3] = latents[3*plane+hw] * invScale
		}
	} else {
		for i, v := range latents {
			scaled[i] = v * invScale
		}
	}

	bufs, err := allocIOBuffers(vae, map[int]uint64{0: uint64(len(scaled))})
	if err != nil {
		return nil, err
	}
	defer bufs.free()

	if err := copyTensorFloat32ToMem(bufs.inMems[0], bufs.inputsAttr[0], scaled); err != nil {
		return nil, err
	}
	if err := bufs.runOnly(); err != nil {
		return nil, err
	}

	// Read raw float32 values before uint8 conversion to detect saturation/overflow
	rawOut, err := tensorMemToFloat32(bufs.outMems[0], bufs.outputsAttr[0])
	if err != nil {
		return nil, err
	}
	diagPrintf("[DIAG] vaeRawOut (expected roughly [-1, 1]): %s\n", ComputeTensorStats(rawOut))
	if outDir != "" {
		_ = SaveFloat32Bin(filepath.Join(outDir, "vae_raw_out.bin"), rawOut)
	}

	// Also check if stride padding exists on output buffer
	attr := bufs.outputsAttr[0]
	if attr.SizeWithPad > attr.Size && outDir != "" {
		fmt.Printf("[WARN] vae_decoder output SizeWithPad (%d) > Size (%d): stride padding may be present!\n",
			attr.SizeWithPad, attr.Size)
		switch attr.Type {
		case RKNN_TENSOR_FLOAT16:
			paddedU16 := unsafe.Slice((*uint16)(bufs.outMems[0].VirtAddr), bufs.outMems[0].Size/2)
			paddedF32 := make([]float32, len(paddedU16))
			for i, v := range paddedU16 {
				paddedF32[i] = float16ToFloat32(v)
			}
			_ = SaveFloat32Bin(filepath.Join(outDir, "vae_padded_out.bin"), paddedF32)
		case RKNN_TENSOR_FLOAT32:
			paddedF32 := unsafe.Slice((*float32)(bufs.outMems[0].VirtAddr), bufs.outMems[0].Size/4)
			_ = SaveFloat32Bin(filepath.Join(outDir, "vae_padded_out.bin"), paddedF32)
		}
	}

	img, err := tensorMemToRGBA(bufs.outMems[0], bufs.outputsAttr[0], p.Width, p.Height, p.VAEIsNHWC)
	if err != nil {
		return nil, err
	}
	if outDir != "" {
		f, err := os.Create(filepath.Join(outDir, "decoded.png"))
		if err == nil {
			_ = png.Encode(f, img)
			_ = f.Close()
		}
	}
	return img, nil
}
