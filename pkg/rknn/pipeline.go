package rknn

import (
	"context"
	"fmt"
	"image"
	"image/color"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"runtime"
	"unsafe"

	"codeberg.org/indievisible/scooter/pkg/npu"
)

const (
	sdxlVAEScaleFactor float32 = 0.13025
	sd15VAEScaleFactor float32 = 0.18215
)

type Pipeline struct {
	ModelDir      string
	Tok           *Tokenizer
	Sched         *Scheduler
	GuidanceScale float32

	IsSD15       bool
	UseCFG       bool
	VAEScale     float32
	Width        int
	Height       int
	UNetInCount  int
	UNetInIsNHWC bool
	VAEInIsNHWC  bool
	VAEIsNHWC    bool
	UNetOutSize  int
	VAEOutSize   int
}

// LoadPipeline validates the RKNN model directory and probes architecture,
// scheduler mode, tensor dimensions, and layouts without keeping all submodels
// resident in NPU/CMA memory simultaneously.
func LoadPipeline(modelDir string, tok *Tokenizer, steps int) (*Pipeline, error) {
	p := &Pipeline{
		ModelDir: modelDir,
		Tok:      tok,
		VAEScale: sdxlVAEScaleFactor,
	}

	// Detect SD 1.5 vs SDXL by checking for text_encoder_2/model.rknn.
	textEncoder2Path := filepath.Join(modelDir, "text_encoder_2", "model.rknn")
	if _, err := os.Stat(textEncoder2Path); err != nil {
		if !os.IsNotExist(err) {
			return nil, fmt.Errorf("stat SDXL text encoder model %s: %w", textEncoder2Path, err)
		}
		p.IsSD15 = true
		p.VAEScale = sd15VAEScaleFactor
	}

	requiredSubmodels := []string{"text_encoder", "unet", "vae_decoder"}
	if !p.IsSD15 {
		requiredSubmodels = append(requiredSubmodels, "text_encoder_2")
	}
	for _, submodel := range requiredSubmodels {
		path := filepath.Join(modelDir, submodel, "model.rknn")
		info, err := os.Stat(path)
		if err != nil {
			return nil, fmt.Errorf("stat required %s model %s: %w", submodel, path, err)
		}
		if info.IsDir() {
			return nil, fmt.Errorf("required %s model path is a directory: %s", submodel, path)
		}
	}

	// Probe UNet input resolution, layout, and input/output counts.
	unetCtx, err := p.openSubmodel("unet")
	if err != nil {
		return nil, err
	}
	unetIn, unetOut, err := unetCtx.QueryIO()
	_ = unetCtx.Close()
	if err != nil {
		return nil, err
	}
	p.UNetInCount = len(unetIn)
	p.UNetOutSize = len(unetOut)

	if len(unetIn) > 0 && unetIn[0].NDims == 4 {
		if unetIn[0].Fmt == RKNN_TENSOR_NHWC {
			p.UNetInIsNHWC = true
			p.Height = int(unetIn[0].Dims[1]) * 8
			p.Width = int(unetIn[0].Dims[2]) * 8
		} else {
			p.Height = int(unetIn[0].Dims[2]) * 8
			p.Width = int(unetIn[0].Dims[3]) * 8
		}
	}

	// Select scheduler mode:
	// - 3-input SD 1.5 UNet (sample, timestep, encoder_hidden_states) -> standard Euler with CFG
	// - 4-input SD 1.5 UNet (+ timestep_cond) or 6-input SDXL UNet -> LCM
	schedMode := "lcm"
	if p.IsSD15 && p.UNetInCount == 3 {
		schedMode = "euler"
		p.UseCFG = true
	}
	steps = p.EffectiveSteps(steps)
	p.Sched = NewScheduler(steps, schedMode)

	// Probe VAE input and output layouts (NHWC vs NCHW).
	vaeCtx, err := p.openSubmodel("vae_decoder")
	if err != nil {
		return nil, err
	}
	vaeIn, vaeOut, err := vaeCtx.QueryIO()
	_ = vaeCtx.Close()
	if err != nil {
		return nil, err
	}
	if len(vaeIn) > 0 && vaeIn[0].Fmt == RKNN_TENSOR_NHWC {
		p.VAEInIsNHWC = true
	}
	p.VAEOutSize = len(vaeOut)
	if len(vaeOut) > 0 && vaeOut[0].Fmt == RKNN_TENSOR_NHWC {
		p.VAEIsNHWC = true
	}

	return p, nil
}

func (p *Pipeline) openSubmodel(sub string) (*RKNNContext, error) {
	ctx := &RKNNContext{}
	path := filepath.Join(p.ModelDir, sub, "model.rknn")
	if err := ctx.Init(path); err != nil {
		return nil, err
	}
	if err := ctx.SetCoreMask(RKNN_NPU_CORE_0_1_2); err != nil {
		_ = ctx.Close()
		return nil, err
	}
	return ctx, nil
}

func (p *Pipeline) Close() {}

func (p *Pipeline) Generate(prompt string, seed int64) (*image.RGBA, error) {
	return p.GenerateWithNegative(context.Background(), prompt, "", seed, nil)
}

func (p *Pipeline) GenerateWithContext(ctx context.Context, prompt string, seed int64, progressFn func(step, total int)) (*image.RGBA, error) {
	return p.GenerateWithNegative(ctx, prompt, "", seed, progressFn)
}

func (p *Pipeline) GenerateWithNegative(ctx context.Context, prompt, negativePrompt string, seed int64, progressFn func(step, total int)) (*image.RGBA, error) {
	if p.IsSD15 {
		ids, _ := p.Tok.EncodeDual(prompt)
		condEmbeds, err := p.encodeSingleText(ids)
		if err != nil {
			return nil, fmt.Errorf("text encoding failed: %w", err)
		}

		var uncondEmbeds []float32
		if p.UseCFG {
			uncondIDs, _ := p.Tok.EncodeDual(negativePrompt)
			uncondEmbeds, err = p.encodeSingleText(uncondIDs)
			if err != nil {
				return nil, fmt.Errorf("uncond text encoding failed: %w", err)
			}
		}

		latents, err := p.runDiffusionSD15(ctx, condEmbeds, uncondEmbeds, seed, progressFn)
		if err != nil {
			return nil, fmt.Errorf("diffusion loop failed: %w", err)
		}
		return p.decodeVAE(latents)
	}

	ids1, ids2 := p.Tok.EncodeDual(prompt)
	promptEmbeds, pooledEmbeds, err := p.encodeDualText(ids1, ids2)
	if err != nil {
		return nil, fmt.Errorf("text encoding failed: %w", err)
	}

	latents, err := p.runDiffusionSDXL(ctx, promptEmbeds, pooledEmbeds, seed, progressFn)
	if err != nil {
		return nil, fmt.Errorf("diffusion loop failed: %w", err)
	}
	return p.decodeVAE(latents)
}

type ioBuffers struct {
	ctx        *RKNNContext
	inputsAttr []TensorAttr
	outputsAttr []TensorAttr
	inMems     []*TensorMem
	outMems    []*TensorMem
}

func allocIOBuffers(ctx *RKNNContext, minInputSizes map[int]uint32) (*ioBuffers, error) {
	inputsAttr, outputsAttr, err := ctx.QueryIO()
	if err != nil {
		return nil, err
	}

	b := &ioBuffers{
		ctx:         ctx,
		inputsAttr:  inputsAttr,
		outputsAttr: outputsAttr,
		inMems:      make([]*TensorMem, len(inputsAttr)),
		outMems:     make([]*TensorMem, len(outputsAttr)),
	}

	for i, attr := range inputsAttr {
		size := attr.Size
		if minSz, ok := minInputSizes[i]; ok && minSz > size {
			size = minSz
		}
		mem, err := ctx.CreateMem(size)
		if err != nil {
			b.free()
			return nil, fmt.Errorf("create input mem %d: %w", i, err)
		}
		b.inMems[i] = mem
		if err := ctx.SetIOMem(mem, &attr); err != nil {
			b.free()
			return nil, fmt.Errorf("set input io mem %d: %w", i, err)
		}
	}

	for i, attr := range outputsAttr {
		mem, err := ctx.CreateMem(attr.Size)
		if err != nil {
			b.free()
			return nil, fmt.Errorf("create output mem %d: %w", i, err)
		}
		b.outMems[i] = mem
		if err := ctx.SetIOMem(mem, &attr); err != nil {
			b.free()
			return nil, fmt.Errorf("set output io mem %d: %w", i, err)
		}
	}

	return b, nil
}

func (b *ioBuffers) free() {
	for _, mem := range b.inMems {
		if mem != nil {
			_ = b.ctx.DestroyMem(mem)
		}
	}
	for _, mem := range b.outMems {
		if mem != nil {
			_ = b.ctx.DestroyMem(mem)
		}
	}
}

func (b *ioBuffers) runAndReadOutputs() ([][]float32, error) {
	npu.Lock()
	ret := rknnRun(b.ctx.handle, nil)
	if ret != 0 {
		npu.Unlock()
		return nil, fmt.Errorf("rknn_run failed: %d", ret)
	}

	results := make([][]float32, len(b.outputsAttr))
	var readErr error
	for i, attr := range b.outputsAttr {
		out, err := tensorMemToFloat32(b.outMems[i], attr)
		if err != nil {
			readErr = err
			break
		}
		results[i] = out
	}
	npu.Unlock()

	if readErr != nil {
		return nil, readErr
	}
	return results, nil
}

func runSubmodelZeroCopy(ctx *RKNNContext, writeInput func(mem *TensorMem, attr TensorAttr)) ([][]float32, error) {
	bufs, err := allocIOBuffers(ctx, nil)
	if err != nil {
		return nil, err
	}
	defer bufs.free()

	if len(bufs.inputsAttr) == 0 {
		return nil, fmt.Errorf("submodel has no inputs")
	}

	writeInput(bufs.inMems[0], bufs.inputsAttr[0])
	runtime.KeepAlive(bufs)

	return bufs.runAndReadOutputs()
}

func writeTokenIDsToMem(mem *TensorMem, attr TensorAttr, ids []int32) {
	if attr.Type == RKNN_TENSOR_INT64 {
		ids64 := make([]int64, len(ids))
		for i, v := range ids {
			ids64[i] = int64(v)
		}
		copyInt64ToMem(mem, ids64)
		runtime.KeepAlive(ids64)
		return
	}
	copyInt32ToMem(mem, ids)
}

func writeTimestepToMem(mem *TensorMem, attr TensorAttr, timestep int) error {
	switch attr.Type {
	case RKNN_TENSOR_INT64:
		ts := []int64{int64(timestep)}
		copyInt64ToMem(mem, ts)
		runtime.KeepAlive(ts)
		return nil
	case RKNN_TENSOR_INT32:
		ts := []int32{int32(timestep)}
		copyInt32ToMem(mem, ts)
		runtime.KeepAlive(ts)
		return nil
	case RKNN_TENSOR_FLOAT32, RKNN_TENSOR_FLOAT16:
		ts := []float32{float32(timestep)}
		copyTensorFloat32ToMem(mem, attr, ts)
		runtime.KeepAlive(ts)
		return nil
	default:
		return fmt.Errorf("unsupported timestep tensor type %d", attr.Type)
	}
}

func (p *Pipeline) encodeSingleText(ids []int32) ([]float32, error) {
	enc, err := p.openSubmodel("text_encoder")
	if err != nil {
		return nil, err
	}
	defer func() { _ = enc.Close() }()

	out, err := runSubmodelZeroCopy(enc, func(mem *TensorMem, attr TensorAttr) {
		writeTokenIDsToMem(mem, attr, ids)
	})
	if err != nil {
		return nil, err
	}
	if len(out) < 1 {
		return nil, fmt.Errorf("text_encoder returned no outputs")
	}
	return out[0], nil
}

func (p *Pipeline) encodeDualText(ids1, ids2 []int32) (promptEmbeds []float32, pooledEmbeds []float32, err error) {
	hidden1, err := p.encodeSingleText(ids1)
	if err != nil {
		return nil, nil, err
	}

	enc2, err := p.openSubmodel("text_encoder_2")
	if err != nil {
		return nil, nil, err
	}
	defer func() { _ = enc2.Close() }()

	out2, err := runSubmodelZeroCopy(enc2, func(mem *TensorMem, attr TensorAttr) {
		writeTokenIDsToMem(mem, attr, ids2)
	})
	if err != nil {
		return nil, nil, err
	}
	if len(out2) < 2 {
		return nil, nil, fmt.Errorf("text_encoder_2 returned %d outputs, expected 2", len(out2))
	}

	pooledEmbeds = out2[0]
	hidden2 := out2[1]

	const seqLen = 77
	promptEmbeds = make([]float32, seqLen*(768+1280))
	for t := 0; t < seqLen; t++ {
		copy(promptEmbeds[t*2048:t*2048+768], hidden1[t*768:(t+1)*768])
		copy(promptEmbeds[t*2048+768:(t+1)*2048], hidden2[t*1280:(t+1)*1280])
	}
	return promptEmbeds, pooledEmbeds, nil
}

func (p *Pipeline) initLatents(seed int64) ([]float32, int, int) {
	p.Sched.Reset(seed)
	rng := rand.New(rand.NewSource(seed))
	latentH := p.Height / 8
	latentW := p.Width / 8
	latents := make([]float32, 4*latentH*latentW)
	initSigma := float32(p.Sched.InitNoiseSigma())
	for i := range latents {
		latents[i] = float32(rng.NormFloat64()) * initSigma
	}
	return latents, latentH, latentW
}

func (p *Pipeline) formatLatentForInput(sample []float32, attr TensorAttr, latentH, latentW int) []float32 {
	if p.UNetInIsNHWC || attr.Fmt == RKNN_TENSOR_NHWC {
		return nchwToNHWC4(sample, latentH, latentW)
	}
	return sample
}

func (p *Pipeline) formatLatentFromOutput(out []float32, attr TensorAttr, latentH, latentW int) []float32 {
	if attr.Fmt == RKNN_TENSOR_NHWC {
		return nhwcToNCHW4(out, latentH, latentW)
	}
	return out
}

func (p *Pipeline) runDiffusionSD15(ctx context.Context, condEmbeds, uncondEmbeds []float32, seed int64, progressFn func(step, total int)) ([]float32, error) {
	unet, err := p.openSubmodel("unet")
	if err != nil {
		return nil, err
	}
	defer func() { _ = unet.Close() }()

	bufs, err := allocIOBuffers(unet, nil)
	if err != nil {
		return nil, err
	}
	defer bufs.free()

	if !p.UseCFG && len(bufs.inputsAttr) == 4 {
		return p.runDiffusionSD15LCMWithBufs(ctx, bufs, condEmbeds, seed, progressFn)
	}
	if len(bufs.outputsAttr) == 0 {
		return nil, fmt.Errorf("SD 1.5 UNet has no outputs")
	}

	latents, latentH, latentW := p.initLatents(seed)
	guidanceScale := p.EffectiveGuidance(p.GuidanceScale)

	runUNetStep := func(sample []float32, timestep int, embeds []float32) ([]float32, error) {
		inSample := p.formatLatentForInput(sample, bufs.inputsAttr[0], latentH, latentW)
		if len(bufs.inputsAttr) > 0 {
			copyTensorFloat32ToMem(bufs.inMems[0], bufs.inputsAttr[0], inSample)
		}
		if len(bufs.inputsAttr) > 1 {
			if err := writeTimestepToMem(bufs.inMems[1], bufs.inputsAttr[1], timestep); err != nil {
				return nil, fmt.Errorf("SD15 %w", err)
			}
		}
		if len(bufs.inputsAttr) > 2 && len(embeds) > 0 {
			copyTensorFloat32ToMem(bufs.inMems[2], bufs.inputsAttr[2], embeds)
		}

		runtime.KeepAlive(inSample)
		runtime.KeepAlive(sample)
		runtime.KeepAlive(embeds)

		outs, err := bufs.runAndReadOutputs()
		if err != nil {
			return nil, fmt.Errorf("SD15 unet %w", err)
		}
		if len(outs) == 0 {
			return nil, fmt.Errorf("SD15 unet returned no outputs")
		}
		return p.formatLatentFromOutput(outs[0], bufs.outputsAttr[0], latentH, latentW), nil
	}

	for {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		timestep, ok := p.Sched.NextTimestep()
		if !ok {
			break
		}
		if progressFn != nil {
			progressFn(p.Sched.stepIndex+1, p.Sched.Steps)
		}

		scaledLatents := p.Sched.ScaleModelInput(latents, timestep)
		var noisePred []float32

		if len(uncondEmbeds) > 0 && guidanceScale != 1.0 {
			noiseUncond, err := runUNetStep(scaledLatents, timestep, uncondEmbeds)
			if err != nil {
				return nil, fmt.Errorf("uncond step: %w", err)
			}
			noiseCond, err := runUNetStep(scaledLatents, timestep, condEmbeds)
			if err != nil {
				return nil, fmt.Errorf("cond step: %w", err)
			}
			noisePred = make([]float32, len(noiseCond))
			for i := range noisePred {
				noisePred[i] = noiseUncond[i] + guidanceScale*(noiseCond[i]-noiseUncond[i])
			}
		} else {
			noisePred, err = runUNetStep(scaledLatents, timestep, condEmbeds)
			if err != nil {
				return nil, fmt.Errorf("cond step: %w", err)
			}
		}

		latents = p.Sched.Step(noisePred, timestep, latents)
	}

	return latents, nil
}

func (p *Pipeline) runDiffusionSD15LCMWithBufs(ctx context.Context, bufs *ioBuffers, embeds []float32, seed int64, progressFn func(step, total int)) ([]float32, error) {
	if len(bufs.inputsAttr) != 4 {
		return nil, fmt.Errorf("SD 1.5 LCM UNet has %d inputs, expected 4", len(bufs.inputsAttr))
	}
	if len(bufs.outputsAttr) == 0 {
		return nil, fmt.Errorf("SD 1.5 LCM UNet has no outputs")
	}

	latents, latentH, latentW := p.initLatents(seed)
	guidanceScale := p.EffectiveGuidance(p.GuidanceScale)
	timestepCond := getGuidanceScaleEmbedding(guidanceScale)

	for {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		timestep, ok := p.Sched.NextTimestep()
		if !ok {
			break
		}
		if progressFn != nil {
			progressFn(p.Sched.stepIndex+1, p.Sched.Steps)
		}

		sample := p.formatLatentForInput(p.Sched.ScaleModelInput(latents, timestep), bufs.inputsAttr[0], latentH, latentW)
		copyTensorFloat32ToMem(bufs.inMems[0], bufs.inputsAttr[0], sample)
		if err := writeTimestepToMem(bufs.inMems[1], bufs.inputsAttr[1], timestep); err != nil {
			return nil, fmt.Errorf("LCM %w", err)
		}
		copyTensorFloat32ToMem(bufs.inMems[2], bufs.inputsAttr[2], embeds)
		copyTensorFloat32ToMem(bufs.inMems[3], bufs.inputsAttr[3], timestepCond)

		runtime.KeepAlive(sample)
		runtime.KeepAlive(embeds)
		runtime.KeepAlive(timestepCond)

		outs, err := bufs.runAndReadOutputs()
		if err != nil {
			return nil, fmt.Errorf("LCM unet %w", err)
		}
		if len(outs) == 0 {
			return nil, fmt.Errorf("LCM unet returned no outputs")
		}

		modelOutput := p.formatLatentFromOutput(outs[0], bufs.outputsAttr[0], latentH, latentW)
		latents = p.Sched.Step(modelOutput, timestep, latents)
	}

	return latents, nil
}

func (p *Pipeline) runDiffusionSDXL(ctx context.Context, promptEmbeds, pooledEmbeds []float32, seed int64, progressFn func(step, total int)) ([]float32, error) {
	unet, err := p.openSubmodel("unet")
	if err != nil {
		return nil, err
	}
	defer func() { _ = unet.Close() }()

	latents, latentH, latentW := p.initLatents(seed)
	guidanceScale := p.EffectiveGuidance(p.GuidanceScale)
	timestepCond := getGuidanceScaleEmbedding(guidanceScale)
	timeIDs := []float32{
		float32(p.Height), float32(p.Width),
		0, 0,
		float32(p.Height), float32(p.Width),
	}

	minSizes := map[int]uint32{
		0: uint32(len(latents) * 4),
		2: uint32(len(promptEmbeds) * 4),
		3: uint32(len(timestepCond) * 4),
		4: uint32(len(timeIDs) * 4),
		5: uint32(len(pooledEmbeds) * 4),
	}

	bufs, err := allocIOBuffers(unet, minSizes)
	if err != nil {
		return nil, err
	}
	defer bufs.free()

	if len(bufs.inputsAttr) > 2 {
		copyTensorFloat32ToMem(bufs.inMems[2], bufs.inputsAttr[2], promptEmbeds)
	}
	if len(bufs.inputsAttr) > 3 {
		copyTensorFloat32ToMem(bufs.inMems[3], bufs.inputsAttr[3], timestepCond)
	}
	if len(bufs.inputsAttr) > 4 {
		copyTensorFloat32ToMem(bufs.inMems[4], bufs.inputsAttr[4], timeIDs)
	}
	if len(bufs.inputsAttr) > 5 {
		copyTensorFloat32ToMem(bufs.inMems[5], bufs.inputsAttr[5], pooledEmbeds)
	}

	for {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		timestep, ok := p.Sched.NextTimestep()
		if !ok {
			break
		}
		if progressFn != nil {
			progressFn(p.Sched.stepIndex+1, p.Sched.Steps)
		}

		scaledLatents := p.formatLatentForInput(p.Sched.ScaleModelInput(latents, timestep), bufs.inputsAttr[0], latentH, latentW)
		copyTensorFloat32ToMem(bufs.inMems[0], bufs.inputsAttr[0], scaledLatents)
		if len(bufs.inputsAttr) > 1 {
			if err := writeTimestepToMem(bufs.inMems[1], bufs.inputsAttr[1], timestep); err != nil {
				return nil, fmt.Errorf("SDXL %w", err)
			}
		}

		runtime.KeepAlive(scaledLatents)
		runtime.KeepAlive(promptEmbeds)
		runtime.KeepAlive(timestepCond)
		runtime.KeepAlive(timeIDs)
		runtime.KeepAlive(pooledEmbeds)

		outs, err := bufs.runAndReadOutputs()
		if err != nil {
			return nil, fmt.Errorf("SDXL unet %w", err)
		}
		if len(outs) == 0 {
			return nil, fmt.Errorf("SDXL unet returned no outputs")
		}

		outData := p.formatLatentFromOutput(outs[0], bufs.outputsAttr[0], latentH, latentW)
		latents = p.Sched.Step(outData, timestep, latents)
	}

	return latents, nil
}

func (p *Pipeline) decodeVAE(latents []float32) (*image.RGBA, error) {
	vae, err := p.openSubmodel("vae_decoder")
	if err != nil {
		return nil, fmt.Errorf("VAE decode failed: %w", err)
	}
	defer func() { _ = vae.Close() }()

	scaleFactor := p.VAEScale
	if scaleFactor == 0 {
		scaleFactor = sdxlVAEScaleFactor
	}

	scaled := make([]float32, len(latents))
	for i, v := range latents {
		scaled[i] = v / scaleFactor
	}

	latentH, latentW := p.Height/8, p.Width/8
	if p.VAEInIsNHWC {
		scaled = nchwToNHWC4(scaled, latentH, latentW)
	}

	bufs, err := allocIOBuffers(vae, map[int]uint32{0: uint32(len(scaled) * 4)})
	if err != nil {
		return nil, fmt.Errorf("VAE decode failed: %w", err)
	}
	defer bufs.free()

	if len(bufs.inputsAttr) > 0 {
		copyTensorFloat32ToMem(bufs.inMems[0], bufs.inputsAttr[0], scaled)
	}
	runtime.KeepAlive(scaled)

	outs, err := bufs.runAndReadOutputs()
	if err != nil {
		return nil, fmt.Errorf("VAE decode failed: %w", err)
	}
	if len(outs) == 0 {
		return nil, fmt.Errorf("VAE decode failed: decoder returned no outputs")
	}
	pixels := outs[0]

	img := image.NewRGBA(image.Rect(0, 0, p.Width, p.Height))
	planeSize := p.Width * p.Height

	toUint8 := func(v float32) uint8 {
		clamped := math.Max(0, math.Min(1, float64(v*0.5+0.5)))
		return uint8(math.Round(clamped * 255.0))
	}

	for y := 0; y < p.Height; y++ {
		for x := 0; x < p.Width; x++ {
			idx := y*p.Width + x
			var r, g, b float32
			if p.VAEIsNHWC {
				r = pixels[idx*3+0]
				g = pixels[idx*3+1]
				b = pixels[idx*3+2]
			} else {
				r = pixels[0*planeSize+idx]
				g = pixels[1*planeSize+idx]
				b = pixels[2*planeSize+idx]
			}
			img.SetRGBA(x, y, color.RGBA{R: toUint8(r), G: toUint8(g), B: toUint8(b), A: 255})
		}
	}
	return img, nil
}

func copyInt64ToMem(mem *TensorMem, src []int64) {
	if len(src) == 0 || mem == nil || mem.VirtAddr == nil {
		return
	}
	maxElems := int(mem.Size) / 8
	n := len(src)
	if maxElems > 0 && n > maxElems {
		n = maxElems
	}
	dest := unsafe.Slice((*int64)(mem.VirtAddr), n)
	copy(dest, src[:n])
}

func copyInt32ToMem(mem *TensorMem, src []int32) {
	if len(src) == 0 || mem == nil || mem.VirtAddr == nil {
		return
	}
	maxElems := int(mem.Size) / 4
	n := len(src)
	if maxElems > 0 && n > maxElems {
		n = maxElems
	}
	dest := unsafe.Slice((*int32)(mem.VirtAddr), n)
	copy(dest, src[:n])
}

func copyTensorFloat32ToMem(mem *TensorMem, attr TensorAttr, src []float32) {
	if len(src) == 0 || mem == nil || mem.VirtAddr == nil {
		return
	}
	if attr.Type == RKNN_TENSOR_FLOAT16 {
		maxElems := int(mem.Size) / 2
		n := len(src)
		if maxElems > 0 && n > maxElems {
			n = maxElems
		}
		dest := unsafe.Slice((*uint16)(mem.VirtAddr), n)
		for i := 0; i < n; i++ {
			dest[i] = float32ToFloat16(src[i])
		}
		return
	}
	maxElems := int(mem.Size) / 4
	n := len(src)
	if maxElems > 0 && n > maxElems {
		n = maxElems
	}
	dest := unsafe.Slice((*float32)(mem.VirtAddr), n)
	copy(dest, src[:n])
}

func tensorMemToFloat32(mem *TensorMem, attr TensorAttr) ([]float32, error) {
	if mem == nil || mem.VirtAddr == nil {
		return nil, fmt.Errorf("tensor %d has no bound memory", attr.Index)
	}
	switch attr.Type {
	case RKNN_TENSOR_FLOAT16:
		if attr.Size%2 != 0 {
			return nil, fmt.Errorf("tensor %d has invalid float16 byte size %d", attr.Index, attr.Size)
		}
		n := int(attr.Size / 2)
		src := unsafe.Slice((*uint16)(mem.VirtAddr), n)
		out := make([]float32, n)
		for i, v := range src {
			out[i] = float16ToFloat32(v)
		}
		return out, nil
	case RKNN_TENSOR_FLOAT32:
		if attr.Size%4 != 0 {
			return nil, fmt.Errorf("tensor %d has invalid float32 byte size %d", attr.Index, attr.Size)
		}
		n := int(attr.Size / 4)
		src := unsafe.Slice((*float32)(mem.VirtAddr), n)
		out := make([]float32, n)
		copy(out, src)
		return out, nil
	default:
		return nil, fmt.Errorf("unsupported output tensor type %d for tensor %d", attr.Type, attr.Index)
	}
}

func float16ToFloat32(h uint16) float32 {
	sign := uint32(h>>15) & 0x01
	exp := uint32(h>>10) & 0x1f
	mant := uint32(h) & 0x3ff

	var fbits uint32
	if exp == 0 {
		if mant == 0 {
			fbits = sign << 31
		} else {
			exp = 127 - 15 - 1
			for (mant & 0x400) == 0 {
				mant <<= 1
				exp--
			}
			mant &= 0x3ff
			fbits = (sign << 31) | (exp << 23) | (mant << 13)
		}
	} else if exp == 31 {
		fbits = (sign << 31) | (255 << 23) | (mant << 13)
	} else {
		fbits = (sign << 31) | ((exp + (127 - 15)) << 23) | (mant << 13)
	}
	return *(*float32)(unsafe.Pointer(&fbits))
}

func float32ToFloat16(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xff) - 127 + 15
	mant := bits & 0x7fffff

	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		mant = (mant | 0x800000) >> uint(1-exp)
		return sign | uint16((mant+0x1000)>>13)
	}
	if exp >= 31 {
		if exp == 128 && mant != 0 {
			return sign | 0x7e00 | uint16(mant>>13)
		}
		return sign | 0x7c00
	}
	return sign | uint16(exp<<10) | uint16((mant+0x1000)>>13)
}

func nchwToNHWC4(nchw []float32, h, w int) []float32 {
	nhwc := make([]float32, len(nchw))
	plane := h * w
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			hw := y*w + x
			dst := hw * 4
			nhwc[dst+0] = nchw[0*plane+hw]
			nhwc[dst+1] = nchw[1*plane+hw]
			nhwc[dst+2] = nchw[2*plane+hw]
			nhwc[dst+3] = nchw[3*plane+hw]
		}
	}
	return nhwc
}

func nhwcToNCHW4(nhwc []float32, h, w int) []float32 {
	nchw := make([]float32, len(nhwc))
	plane := h * w
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			hw := y*w + x
			src := hw * 4
			nchw[0*plane+hw] = nhwc[src+0]
			nchw[1*plane+hw] = nhwc[src+1]
			nchw[2*plane+hw] = nhwc[src+2]
			nchw[3*plane+hw] = nhwc[src+3]
		}
	}
	return nchw
}

func (p *Pipeline) DefaultSteps() int {
	if p.UseCFG {
		return 15
	}
	return 5
}

func (p *Pipeline) EffectiveSteps(s int) int {
	if s <= 0 || s > 30 {
		return p.DefaultSteps()
	}
	return s
}

func (p *Pipeline) DefaultGuidance() float32 {
	if p.UseCFG {
		return 7.5
	}
	return 1.5
}

func (p *Pipeline) EffectiveGuidance(g float32) float32 {
	if g == 0 {
		return p.DefaultGuidance()
	}
	if g < 1.0 {
		return 1.0
	}
	if p.UseCFG && g > 15.0 {
		return 15.0
	}
	if g > 2.0 {
		return 2.0
	}
	return g
}

func getGuidanceScaleEmbedding(guidanceScale float32) []float32 {
	const halfDim = 128
	w := (guidanceScale - 1.0) * 1000.0
	emb := make([]float32, 256)
	logStep := math.Log(10000.0) / float64(halfDim)
	for i := 0; i < halfDim; i++ {
		freq := math.Exp(-float64(i) * logStep)
		angle := float64(w) * freq
		emb[i] = float32(math.Cos(angle))
		emb[i+halfDim] = float32(math.Sin(angle))
	}
	return emb
}

