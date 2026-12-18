package rknn

import (
	"bytes"
	"context"
	"fmt"
	"math"
	"os"
	"runtime"
	"strings"
)

func getGuidanceScaleEmbedding(guidanceScale float32) []float32 {
	const halfDim = 128
	w := (guidanceScale - 1.0) * 1000.0
	emb := make([]float32, 256)
	logStep := math.Log(10000.0) / float64(halfDim-1)
	for i := 0; i < halfDim; i++ {
		freq := math.Exp(-float64(i) * logStep)
		angle := float64(w) * freq
		emb[i] = float32(math.Sin(angle))
		emb[i+halfDim] = float32(math.Cos(angle))
	}
	return emb
}

func (p *Pipeline) initLatents(seed int64) ([]float32, int, int) {
	p.Sched.Reset(seed)
	latentH := p.Height / 8
	latentW := p.Width / 8
	latents := make([]float32, 4*latentH*latentW)
	p.Sched.initNoiseInto(latents)
	return latents, latentH, latentW
}

func (p *Pipeline) formatLatentForInput(sample []float32, attr TensorAttr, latentH, latentW int) ([]float32, error) {
	return p.formatLatentForInputInto(nil, sample, attr, latentH, latentW)
}

func (p *Pipeline) formatLatentForInputInto(dst, sample []float32, attr TensorAttr, latentH, latentW int) ([]float32, error) {
	if err := validateLatentSize(sample, latentH, latentW); err != nil {
		return nil, fmt.Errorf("invalid latent input: %w", err)
	}
	if p.UNetInIsNHWC || attr.Fmt == RKNN_TENSOR_NHWC {
		return nchwToNHWC4Into(dst, sample, latentH, latentW), nil
	}
	return sample, nil
}

func (p *Pipeline) formatLatentFromOutput(out []float32, attr TensorAttr, latentH, latentW int) ([]float32, error) {
	return p.formatLatentFromOutputInto(nil, out, attr, latentH, latentW)
}

func (p *Pipeline) formatLatentFromOutputInto(dst, out []float32, attr TensorAttr, latentH, latentW int) ([]float32, error) {
	if err := validateLatentSize(out, latentH, latentW); err != nil {
		return nil, fmt.Errorf("invalid latent output tensor %d: %w", attr.Index, err)
	}
	if attr.Fmt == RKNN_TENSOR_NHWC {
		return nhwcToNCHW4Into(dst, out, latentH, latentW), nil
	}
	return out, nil
}

func validateLatentSize(values []float32, height, width int) error {
	if height <= 0 || width <= 0 {
		return fmt.Errorf("invalid latent dimensions %dx%d", height, width)
	}
	want := 4 * height * width
	if len(values) != want {
		return fmt.Errorf("got %d values for latent dimensions 4x%dx%d; want %d", len(values), height, width, want)
	}
	return nil
}

func (p *Pipeline) runDiffusionSD15(ctx context.Context, condEmbeds, uncondEmbeds []float32, seed int64, progressFn func(step, total int)) ([]float32, error) {
	latents, latentH, latentW := p.initLatents(seed)
	return p.runDiffusionSD15WithLatents(ctx, condEmbeds, uncondEmbeds, latents, latentH, latentW, progressFn)
}

func (p *Pipeline) runDiffusionSD15WithLatents(ctx context.Context, condEmbeds, uncondEmbeds []float32, latents []float32, latentH, latentW int, progressFn func(step, total int)) ([]float32, error) {
	unet, err := p.openSubmodel("unet")
	if err != nil {
		return nil, err
	}
	defer func() {
		if unet != nil {
			_ = unet.Close()
		}
	}()

	bufs, err := allocIOBuffersContext(ctx, unet, nil)
	if err != nil {
		return nil, err
	}
	defer func() {
		if bufs != nil {
			bufs.free()
		}
	}()

	releaseUNet := func() {
		if bufs != nil {
			bufs.free()
			bufs = nil
		}
		if unet != nil {
			_ = unet.Close()
			unet = nil
		}
	}

	if !p.UseCFG && len(bufs.inputsAttr) == 4 {
		latents, err := p.runDiffusionSD15LCMWithBufsAndLatents(ctx, bufs, condEmbeds, latents, latentH, latentW, progressFn)
		releaseUNet()
		return latents, err
	}
	if len(bufs.outputsAttr) == 0 {
		return nil, fmt.Errorf("SD 1.5 UNet has no outputs")
	}
	if len(bufs.inputsAttr) == 0 {
		return nil, fmt.Errorf("SD 1.5 UNet has no inputs")
	}

	guidanceScale := p.EffectiveGuidance(p.GuidanceScale)
	var scaledIn, nhwcIn, rawOut, uncondOut, condOut, cfgOut []float32

	runUNetStep := func(sample []float32, timestep int, embeds []float32, dst []float32) ([]float32, error) {
		inSample, err := p.formatLatentForInputInto(nhwcIn, sample, bufs.inputsAttr[0], latentH, latentW)
		if err != nil {
			return nil, err
		}
		if p.UNetInIsNHWC || bufs.inputsAttr[0].Fmt == RKNN_TENSOR_NHWC {
			nhwcIn = inSample
		}
		if err := copyTensorFloat32ToMem(bufs.inMems[0], bufs.inputsAttr[0], inSample); err != nil {
			return nil, fmt.Errorf("SD15 input sample: %w", err)
		}
		if len(bufs.inputsAttr) > 1 {
			if err := writeTimestepToMem(bufs.inMems[1], bufs.inputsAttr[1], timestep); err != nil {
				return nil, fmt.Errorf("SD15 %w", err)
			}
		}
		if len(bufs.inputsAttr) > 2 {
			if err := copyTensorFloat32ToMem(bufs.inMems[2], bufs.inputsAttr[2], embeds); err != nil {
				return nil, fmt.Errorf("SD15 input embeddings: %w", err)
			}
		}

		runtime.KeepAlive(inSample)
		runtime.KeepAlive(sample)
		runtime.KeepAlive(embeds)

		if bufs.outputsAttr[0].Fmt == RKNN_TENSOR_NHWC {
			rawOut, err = bufs.runAndReadFirstOutputInto(rawOut)
			if err != nil {
				return nil, fmt.Errorf("SD15 unet %w", err)
			}
			return p.formatLatentFromOutputInto(dst, rawOut, bufs.outputsAttr[0], latentH, latentW)
		}
		dst, err = bufs.runAndReadFirstOutputInto(dst)
		if err != nil {
			return nil, fmt.Errorf("SD15 unet %w", err)
		}
		return p.formatLatentFromOutputInto(dst, dst, bufs.outputsAttr[0], latentH, latentW)
	}

	for i := 0; ; i++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		stepIdx := p.Sched.stepIndex
		timestep, ok := p.Sched.NextTimestep()
		if !ok {
			break
		}
		if progressFn != nil {
			progressFn(p.Sched.stepIndex+1, p.Sched.Steps)
		}
		latentStdBefore := ComputeTensorStats(latents).Std

		scaledIn = p.Sched.ScaleModelInputInto(scaledIn, latents, timestep)
		var noisePred []float32

		if len(uncondEmbeds) > 0 && guidanceScale != 1.0 {
			uncondOut, err = runUNetStep(scaledIn, timestep, uncondEmbeds, uncondOut)
			if err != nil {
				return nil, fmt.Errorf("uncond step: %w", err)
			}
			condOut, err = runUNetStep(scaledIn, timestep, condEmbeds, condOut)
			if err != nil {
				return nil, fmt.Errorf("cond step: %w", err)
			}
			cfgOut, err = applyClassifierFreeGuidanceInto(cfgOut, uncondOut, condOut, guidanceScale)
			if err != nil {
				return nil, err
			}
			noisePred = cfgOut
		} else {
			condOut, err = runUNetStep(scaledIn, timestep, condEmbeds, condOut)
			if err != nil {
				return nil, fmt.Errorf("cond step: %w", err)
			}
			noisePred = condOut
		}
		predStd := ComputeTensorStats(noisePred).Std

		latents, err = p.stepSchedulerInto(latents, noisePred, timestep, latents)
		if err != nil {
			return nil, fmt.Errorf("scheduler step: %w", err)
		}
		latentStdAfter := ComputeTensorStats(latents).Std
		diagPrintf("[DIAG] SD15 diffusion step: i=%d, stepIndex=%d, timestep=%d, latentStdBefore=%f, predStd=%f, latentStdAfter=%f\n", i, stepIdx, timestep, latentStdBefore, predStd, latentStdAfter)
	}

	releaseUNet()
	return latents, nil
}

func (p *Pipeline) runDiffusionSD15LCMWithBufsAndLatents(ctx context.Context, bufs *ioBuffers, embeds []float32, latents []float32, latentH, latentW int, progressFn func(step, total int)) ([]float32, error) {
	if len(bufs.inputsAttr) != 4 {
		return nil, fmt.Errorf("SD 1.5 LCM UNet has %d inputs, expected 4", len(bufs.inputsAttr))
	}
	if len(bufs.outputsAttr) == 0 {
		return nil, fmt.Errorf("SD 1.5 LCM UNet has no outputs")
	}

	guidanceScale := p.EffectiveGuidance(p.GuidanceScale)
	timestepCond := getGuidanceScaleEmbedding(guidanceScale)

	if err := copyTensorFloat32ToMem(bufs.inMems[2], bufs.inputsAttr[2], embeds); err != nil {
		return nil, fmt.Errorf("LCM input embeddings: %w", err)
	}
	if err := copyTensorFloat32ToMem(bufs.inMems[3], bufs.inputsAttr[3], timestepCond); err != nil {
		return nil, fmt.Errorf("LCM input timestep condition: %w", err)
	}

	var scaledIn, nhwcIn, rawOut, nchwOut []float32
	for i := 0; ; i++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		stepIdx := p.Sched.stepIndex
		timestep, ok := p.Sched.NextTimestep()
		if !ok {
			break
		}
		if progressFn != nil {
			progressFn(p.Sched.stepIndex+1, p.Sched.Steps)
		}
		latentStdBefore := ComputeTensorStats(latents).Std

		scaledIn = p.Sched.ScaleModelInputInto(scaledIn, latents, timestep)
		sample, err := p.formatLatentForInputInto(nhwcIn, scaledIn, bufs.inputsAttr[0], latentH, latentW)
		if err != nil {
			return nil, err
		}
		if p.UNetInIsNHWC || bufs.inputsAttr[0].Fmt == RKNN_TENSOR_NHWC {
			nhwcIn = sample
		}
		if err := copyTensorFloat32ToMem(bufs.inMems[0], bufs.inputsAttr[0], sample); err != nil {
			return nil, fmt.Errorf("LCM input sample: %w", err)
		}
		if err := writeTimestepToMem(bufs.inMems[1], bufs.inputsAttr[1], timestep); err != nil {
			return nil, fmt.Errorf("LCM %w", err)
		}

		runtime.KeepAlive(sample)

		rawOut, err = bufs.runAndReadFirstOutputInto(rawOut)
		if err != nil {
			return nil, fmt.Errorf("LCM unet %w", err)
		}

		modelOutput, err := p.formatLatentFromOutputInto(nchwOut, rawOut, bufs.outputsAttr[0], latentH, latentW)
		if err != nil {
			return nil, err
		}
		if bufs.outputsAttr[0].Fmt == RKNN_TENSOR_NHWC {
			nchwOut = modelOutput
		}
		predStd := ComputeTensorStats(modelOutput).Std

		latents, err = p.stepSchedulerInto(latents, modelOutput, timestep, latents)
		if err != nil {
			return nil, fmt.Errorf("LCM scheduler step: %w", err)
		}
		latentStdAfter := ComputeTensorStats(latents).Std
		diagPrintf("[DIAG] SD15 LCM diffusion step: i=%d, stepIndex=%d, timestep=%d, latentStdBefore=%f, predStd=%f, latentStdAfter=%f\n", i, stepIdx, timestep, latentStdBefore, predStd, latentStdAfter)
	}

	return latents, nil
}

type sdxlUNetInputRole int

const (
	sdxlInputUnknown sdxlUNetInputRole = iota
	sdxlInputSample
	sdxlInputTimestep
	sdxlInputEncoderHiddenStates
	sdxlInputTimestepCond
	sdxlInputTextEmbeds
	sdxlInputTimeIDs
)

type sdxlUNetInputBinding struct {
	sampleIdx              int
	timestepIdx            int
	encoderHiddenStatesIdx int
	timestepCondIdx        int
	textEmbedsIdx          int
	timeIDsIdx             int
}

func normalizedTensorName(attr TensorAttr) string {
	raw := attr.Name[:]
	if idx := bytes.IndexByte(raw, 0); idx >= 0 {
		raw = raw[:idx]
	}
	name := strings.ToLower(strings.TrimSpace(string(raw)))
	return strings.TrimSuffix(name, ":0")
}

func tensorAttrElementCount(attr TensorAttr) uint64 {
	if attr.NElems > 0 {
		return uint64(attr.NElems)
	}
	if attr.NDims > 0 && attr.NDims <= RKNN_MAX_DIMS {
		elems := uint64(1)
		for i := uint32(0); i < attr.NDims; i++ {
			d := uint64(attr.Dims[i])
			if d == 0 {
				elems = 0
				break
			}
			next := elems * d
			if next/d != elems {
				elems = 0
				break
			}
			elems = next
		}
		if elems > 0 {
			return elems
		}
	}
	if elemBytes, err := tensorElementByteSize(attr.Type); err == nil && attr.Size > 0 && uint64(attr.Size)%elemBytes == 0 {
		return uint64(attr.Size) / elemBytes
	}
	return 0
}

func findUNetSampleInput(inputs []TensorAttr) (TensorAttr, bool) {
	for _, attr := range inputs {
		switch normalizedTensorName(attr) {
		case "sample", "latent_sample", "x":
			if attr.NDims == 4 {
				return attr, true
			}
		}
	}
	for _, attr := range inputs {
		if attr.NDims == 4 {
			return attr, true
		}
	}
	return TensorAttr{}, false
}

func classifySDXLInputByName(name string) sdxlUNetInputRole {
	switch name {
	case "sample", "latent_sample", "x":
		return sdxlInputSample
	case "timestep", "timesteps", "t":
		return sdxlInputTimestep
	case "encoder_hidden_states", "prompt_embeds":
		return sdxlInputEncoderHiddenStates
	case "timestep_cond":
		return sdxlInputTimestepCond
	case "text_embeds", "add_text_embeds", "added_cond_kwargs.text_embeds", "pooled_embeds":
		return sdxlInputTextEmbeds
	case "time_ids", "add_time_ids", "added_cond_kwargs.time_ids":
		return sdxlInputTimeIDs
	default:
		return sdxlInputUnknown
	}
}

func classifySDXLInputByShape(attr TensorAttr, latentElems, promptElems, timestepCondElems, timeIDsElems, pooledElems int) sdxlUNetInputRole {
	elems := tensorAttrElementCount(attr)
	if elems == 0 {
		return sdxlInputUnknown
	}
	switch {
	case attr.NDims == 4 && elems == uint64(latentElems):
		return sdxlInputSample
	case elems == 1:
		return sdxlInputTimestep
	case elems == uint64(promptElems):
		return sdxlInputEncoderHiddenStates
	case elems == uint64(timestepCondElems):
		return sdxlInputTimestepCond
	case elems == uint64(pooledElems):
		return sdxlInputTextEmbeds
	case elems == uint64(timeIDsElems):
		return sdxlInputTimeIDs
	default:
		return sdxlInputUnknown
	}
}

// resolveSDXLUNetInputs maps SDXL UNet inputs by tensor name with element-count fallback
// so both 5-input exports (without timestep_cond) and 6-input exports bind reliably regardless of order.
func resolveSDXLUNetInputs(inputsAttr []TensorAttr, latentElems, promptElems, timestepCondElems, timeIDsElems, pooledElems int) (sdxlUNetInputBinding, error) {
	b := sdxlUNetInputBinding{
		sampleIdx:              -1,
		timestepIdx:            -1,
		encoderHiddenStatesIdx: -1,
		timestepCondIdx:        -1,
		textEmbedsIdx:          -1,
		timeIDsIdx:             -1,
	}

	assign := func(role sdxlUNetInputRole, idx int, name string) error {
		var slot *int
		var roleName string
		switch role {
		case sdxlInputSample:
			slot, roleName = &b.sampleIdx, "sample"
		case sdxlInputTimestep:
			slot, roleName = &b.timestepIdx, "timestep"
		case sdxlInputEncoderHiddenStates:
			slot, roleName = &b.encoderHiddenStatesIdx, "encoder_hidden_states"
		case sdxlInputTimestepCond:
			slot, roleName = &b.timestepCondIdx, "timestep_cond"
		case sdxlInputTextEmbeds:
			slot, roleName = &b.textEmbedsIdx, "text_embeds"
		case sdxlInputTimeIDs:
			slot, roleName = &b.timeIDsIdx, "time_ids"
		default:
			return fmt.Errorf("unknown SDXL UNet input role for input %d (%q)", idx, name)
		}
		if *slot >= 0 {
			return fmt.Errorf("duplicate SDXL UNet input for %s (indices %d and %d)", roleName, *slot, idx)
		}
		*slot = idx
		return nil
	}

	roles := make([]sdxlUNetInputRole, len(inputsAttr))
	for i, attr := range inputsAttr {
		name := normalizedTensorName(attr)
		role := classifySDXLInputByName(name)
		if role != sdxlInputUnknown {
			if err := assign(role, i, name); err != nil {
				return sdxlUNetInputBinding{}, err
			}
			roles[i] = role
		}
	}

	for i, attr := range inputsAttr {
		if roles[i] != sdxlInputUnknown {
			continue
		}
		name := normalizedTensorName(attr)
		role := classifySDXLInputByShape(attr, latentElems, promptElems, timestepCondElems, timeIDsElems, pooledElems)
		if role == sdxlInputUnknown {
			return sdxlUNetInputBinding{}, fmt.Errorf("unrecognized SDXL UNet input %d (%q, elements=%d)", i, name, tensorAttrElementCount(attr))
		}
		if err := assign(role, i, name); err != nil {
			return sdxlUNetInputBinding{}, err
		}
		roles[i] = role
	}

	var missing []string
	if b.sampleIdx < 0 {
		missing = append(missing, "sample")
	}
	if b.timestepIdx < 0 {
		missing = append(missing, "timestep")
	}
	if b.encoderHiddenStatesIdx < 0 {
		missing = append(missing, "encoder_hidden_states")
	}
	if b.textEmbedsIdx < 0 {
		missing = append(missing, "text_embeds")
	}
	if b.timeIDsIdx < 0 {
		missing = append(missing, "time_ids")
	}
	if len(missing) > 0 {
		return sdxlUNetInputBinding{}, fmt.Errorf("SDXL UNet missing required input(s): %s", strings.Join(missing, ", "))
	}

	return b, nil
}

func applyClassifierFreeGuidance(uncond, cond []float32, guidanceScale float32) ([]float32, error) {
	return applyClassifierFreeGuidanceInto(nil, uncond, cond, guidanceScale)
}

func applyClassifierFreeGuidanceInto(dst, uncond, cond []float32, guidanceScale float32) ([]float32, error) {
	if len(uncond) != len(cond) {
		return nil, fmt.Errorf("CFG output length mismatch: uncond=%d cond=%d", len(uncond), len(cond))
	}
	if cap(dst) < len(cond) {
		dst = make([]float32, len(cond))
	} else {
		dst = dst[:len(cond)]
	}
	for i := range dst {
		dst[i] = uncond[i] + guidanceScale*(cond[i]-uncond[i])
	}
	return dst, nil
}

func (p *Pipeline) runDiffusionSDXL(ctx context.Context, promptEmbeds, pooledEmbeds, uncondPromptEmbeds, uncondPooledEmbeds []float32, seed int64, progressFn func(step, total int)) ([]float32, error) {
	latents, latentH, latentW := p.initLatents(seed)
	return p.runDiffusionSDXLWithLatents(ctx, promptEmbeds, pooledEmbeds, uncondPromptEmbeds, uncondPooledEmbeds, latents, latentH, latentW, progressFn)
}

func (p *Pipeline) runDiffusionSDXLWithLatents(ctx context.Context, promptEmbeds, pooledEmbeds, uncondPromptEmbeds, uncondPooledEmbeds []float32, latents []float32, latentH, latentW int, progressFn func(step, total int)) ([]float32, error) {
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
	if len(inputsAttr) == 0 {
		return nil, fmt.Errorf("SDXL UNet has no inputs")
	}
	if len(outputsAttr) == 0 {
		return nil, fmt.Errorf("SDXL UNet has no outputs")
	}

	guidanceScale := p.EffectiveGuidance(p.GuidanceScale)
	useCFG := p.UseCFG && len(uncondPromptEmbeds) > 0 && len(uncondPooledEmbeds) > 0 && guidanceScale != 1.0
	if useCFG {
		if len(uncondPromptEmbeds) != len(promptEmbeds) {
			return nil, fmt.Errorf("SDXL unconditional prompt embeddings length %d != conditional length %d", len(uncondPromptEmbeds), len(promptEmbeds))
		}
		if len(uncondPooledEmbeds) != len(pooledEmbeds) {
			return nil, fmt.Errorf("SDXL unconditional pooled embeddings length %d != conditional length %d", len(uncondPooledEmbeds), len(pooledEmbeds))
		}
	}

	timestepCond := getGuidanceScaleEmbedding(guidanceScale)
	timeIDs := []float32{
		float32(p.Height), float32(p.Width),
		0, 0,
		float32(p.Height), float32(p.Width),
	}

	binding, err := resolveSDXLUNetInputs(inputsAttr, len(latents), len(promptEmbeds), len(timestepCond), len(timeIDs), len(pooledEmbeds))
	if err != nil {
		return nil, err
	}

	minSizes := map[int]uint64{
		binding.sampleIdx:              uint64(len(latents)),
		binding.encoderHiddenStatesIdx: uint64(len(promptEmbeds)),
		binding.textEmbedsIdx:          uint64(len(pooledEmbeds)),
		binding.timeIDsIdx:             uint64(len(timeIDs)),
	}
	if binding.timestepCondIdx >= 0 {
		minSizes[binding.timestepCondIdx] = uint64(len(timestepCond))
	}

	bufs, err := allocIOBuffersFromAttrsContext(ctx, unet, inputsAttr, outputsAttr, minSizes)
	if err != nil {
		return nil, err
	}
	defer func() {
		if bufs != nil {
			bufs.free()
		}
	}()

	releaseUNet := func() {
		if bufs != nil {
			bufs.free()
			bufs = nil
		}
		if unet != nil {
			_ = unet.Close()
			unet = nil
		}
	}

	if binding.timestepCondIdx >= 0 {
		if err := copyTensorFloat32ToMem(bufs.inMems[binding.timestepCondIdx], bufs.inputsAttr[binding.timestepCondIdx], timestepCond); err != nil {
			return nil, fmt.Errorf("SDXL timestep condition: %w", err)
		}
	}
	if err := copyTensorFloat32ToMem(bufs.inMems[binding.timeIDsIdx], bufs.inputsAttr[binding.timeIDsIdx], timeIDs); err != nil {
		return nil, fmt.Errorf("SDXL time IDs: %w", err)
	}
	if !useCFG {
		if err := copyTensorFloat32ToMem(bufs.inMems[binding.encoderHiddenStatesIdx], bufs.inputsAttr[binding.encoderHiddenStatesIdx], promptEmbeds); err != nil {
			return nil, fmt.Errorf("SDXL prompt embeddings: %w", err)
		}
		if err := copyTensorFloat32ToMem(bufs.inMems[binding.textEmbedsIdx], bufs.inputsAttr[binding.textEmbedsIdx], pooledEmbeds); err != nil {
			return nil, fmt.Errorf("SDXL pooled embeddings: %w", err)
		}
	}

	var scaledIn, nhwcIn, rawOut, uncondOut, condOut, cfgOut []float32
	unetDumpDir := strings.TrimSpace(os.Getenv("RKNN_UNET_DUMP_DIR"))
	unetDumped := false
	runSDXLStep := func(label string, scaledLatents []float32, timestep int, embeds, pooled []float32, dst []float32) ([]float32, error) {
		if err := copyTensorFloat32ToMem(bufs.inMems[binding.sampleIdx], bufs.inputsAttr[binding.sampleIdx], scaledLatents); err != nil {
			return nil, fmt.Errorf("SDXL input sample: %w", err)
		}
		if err := writeTimestepToMem(bufs.inMems[binding.timestepIdx], bufs.inputsAttr[binding.timestepIdx], timestep); err != nil {
			return nil, fmt.Errorf("SDXL %w", err)
		}
		if useCFG {
			if err := copyTensorFloat32ToMem(bufs.inMems[binding.encoderHiddenStatesIdx], bufs.inputsAttr[binding.encoderHiddenStatesIdx], embeds); err != nil {
				return nil, fmt.Errorf("SDXL prompt embeddings: %w", err)
			}
			if err := copyTensorFloat32ToMem(bufs.inMems[binding.textEmbedsIdx], bufs.inputsAttr[binding.textEmbedsIdx], pooled); err != nil {
				return nil, fmt.Errorf("SDXL pooled embeddings: %w", err)
			}
		}

		runtime.KeepAlive(scaledLatents)

		if bufs.outputsAttr[0].Fmt == RKNN_TENSOR_NHWC {
			rawOut, err = bufs.runAndReadFirstOutputInto(rawOut)
			if err != nil {
				return nil, fmt.Errorf("SDXL unet %w", err)
			}
			dst, err = p.formatLatentFromOutputInto(dst, rawOut, bufs.outputsAttr[0], latentH, latentW)
		} else {
			dst, err = bufs.runAndReadFirstOutputInto(dst)
			if err != nil {
				return nil, fmt.Errorf("SDXL unet %w", err)
			}
			dst, err = p.formatLatentFromOutputInto(dst, dst, bufs.outputsAttr[0], latentH, latentW)
		}
		if err != nil {
			return nil, fmt.Errorf("format SDXL UNet output: %w", err)
		}
		if unetDumpDir != "" && label == "cond" && !unetDumped {
			if err := dumpSDXLUNetReference(unetDumpDir, p, inputsAttr, outputsAttr, binding, scaledIn, timestep, embeds, pooled, timestepCond, timeIDs, dst, latentH, latentW); err != nil {
				return nil, fmt.Errorf("dump SDXL UNet reference: %w", err)
			}
			unetDumped = true
		}
		return dst, nil
	}

	for i := 0; ; i++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		stepIdx := p.Sched.stepIndex
		timestep, ok := p.Sched.NextTimestep()
		if !ok {
			break
		}
		if progressFn != nil {
			progressFn(p.Sched.stepIndex+1, p.Sched.Steps)
		}
		latentStdBefore := ComputeTensorStats(latents).Std

		scaledIn = p.Sched.ScaleModelInputInto(scaledIn, latents, timestep)
		scaledLatents, err := p.formatLatentForInputInto(nhwcIn, scaledIn, bufs.inputsAttr[binding.sampleIdx], latentH, latentW)
		if err != nil {
			return nil, err
		}
		if p.UNetInIsNHWC || bufs.inputsAttr[binding.sampleIdx].Fmt == RKNN_TENSOR_NHWC {
			nhwcIn = scaledLatents
		}

		var outData []float32
		if useCFG {
			uncondOut, err = runSDXLStep("uncond", scaledLatents, timestep, uncondPromptEmbeds, uncondPooledEmbeds, uncondOut)
			if err != nil {
				return nil, fmt.Errorf("uncond step: %w", err)
			}
			condOut, err = runSDXLStep("cond", scaledLatents, timestep, promptEmbeds, pooledEmbeds, condOut)
			if err != nil {
				return nil, fmt.Errorf("cond step: %w", err)
			}
			cfgOut, err = applyClassifierFreeGuidanceInto(cfgOut, uncondOut, condOut, guidanceScale)
			if err != nil {
				return nil, err
			}
			outData = cfgOut
		} else {
			condOut, err = runSDXLStep("cond", scaledLatents, timestep, promptEmbeds, pooledEmbeds, condOut)
			if err != nil {
				return nil, fmt.Errorf("cond step: %w", err)
			}
			outData = condOut
		}
		predStd := ComputeTensorStats(outData).Std

		latents, err = p.stepSchedulerInto(latents, outData, timestep, latents)
		if err != nil {
			return nil, fmt.Errorf("SDXL scheduler step: %w", err)
		}
		latentStdAfter := ComputeTensorStats(latents).Std
		diagPrintf("[DIAG] SDXL diffusion step: i=%d, stepIndex=%d, timestep=%d, latentStdBefore=%f, predStd=%f, latentStdAfter=%f\n", i, stepIdx, timestep, latentStdBefore, predStd, latentStdAfter)
	}

	releaseUNet()
	return latents, nil
}
