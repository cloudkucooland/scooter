package rknn

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"image"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"unsafe"

	"codeberg.org/indievisible/scooter/pkg/npu"
)

const (
	sdxlVAEScaleFactor float32 = 0.13025
	// sdxlVAEScaleFactor float32 = 0.10025 // SCB testing a theory
	sd15VAEScaleFactor float32 = 0.18215
)

type Pipeline struct {
	ModelDir         string
	VAEModel         string
	UNetModel        string
	VAEScaleOverride float32
	Tok              *Tokenizer
	Sched            *Scheduler
	GuidanceScale    float32

	IsSD15         bool
	UseCFG         bool
	VAEScale       float32
	VAEShiftFactor float32
	VAELatentsMean []float32
	VAELatentsStd  []float32
	Width          int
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
	return LoadPipelineWithOverrides(modelDir, "", "", 0, tok, steps)
}

// LoadPipelineWithOverrides validates the RKNN model directory and optional VAE/UNet model and VAE scale overrides,
// probing architecture, scheduler mode, tensor dimensions, and layouts.
func LoadPipelineWithOverrides(modelDir, vaeModel, unetModel string, vaeScale float32, tok *Tokenizer, steps int) (*Pipeline, error) {
	if tok == nil {
		return nil, fmt.Errorf("tokenizer is required")
	}

	modelDir = GetRKNNModelPath(modelDir)

	p := &Pipeline{
		ModelDir:         modelDir,
		VAEModel:         vaeModel,
		UNetModel:        unetModel,
		VAEScaleOverride: vaeScale,
		Tok:              tok,
		VAEScale:         sdxlVAEScaleFactor,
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

	requiredSubmodels := []string{"text_encoder"}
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

	unetPath := filepath.Join(modelDir, "unet", "model.rknn")
	if unetModel != "" {
		unetPath = resolveSubmodelPath(modelDir, unetModel, "unet")
	}
	if info, err := os.Stat(unetPath); err != nil {
		return nil, fmt.Errorf("stat unet model %s: %w", unetPath, err)
	} else if info.IsDir() {
		return nil, fmt.Errorf("unet model path is a directory: %s", unetPath)
	}

	vaePath := filepath.Join(modelDir, "vae_decoder", "model.rknn")
	if vaeModel != "" {
		vaePath = resolveSubmodelPath(modelDir, vaeModel, "vae_decoder")
	}
	if info, err := os.Stat(vaePath); err != nil {
		return nil, fmt.Errorf("stat vae model %s: %w", vaePath, err)
	} else if info.IsDir() {
		return nil, fmt.Errorf("vae model path is a directory: %s", vaePath)
	}

	// Try loading scaling_factor, shift_factor, latents_mean, latents_std from vae_decoder/config.json or vae/config.json
	baseVaeDir := filepath.Dir(vaePath)
	for _, cfgPath := range []string{
		filepath.Join(baseVaeDir, "config.json"),
		filepath.Join(filepath.Dir(modelDir), "vae", "config.json"),
	} {
		if data, err := os.ReadFile(cfgPath); err == nil {
			var cfg map[string]interface{}
			if json.Unmarshal(data, &cfg) == nil {
				if sf, ok := cfg["scaling_factor"].(float64); ok && sf > 0 {
					p.VAEScale = float32(sf)
				}
				if sh, ok := cfg["shift_factor"].(float64); ok {
					p.VAEShiftFactor = float32(sh)
				}
				if meanArr, ok := cfg["latents_mean"].([]interface{}); ok {
					p.VAELatentsMean = make([]float32, len(meanArr))
					for i, v := range meanArr {
						if f, ok := v.(float64); ok {
							p.VAELatentsMean[i] = float32(f)
						}
					}
				}
				if stdArr, ok := cfg["latents_std"].([]interface{}); ok {
					p.VAELatentsStd = make([]float32, len(stdArr))
					for i, v := range stdArr {
						if f, ok := v.(float64); ok {
							p.VAELatentsStd[i] = float32(f)
						}
					}
				}
				break
			}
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
	if err := configurePipelineFromUNetIO(p, unetIn, unetOut, steps); err != nil {
		return nil, err
	}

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
	if err := configurePipelineFromVAEIO(p, vaeIn, vaeOut); err != nil {
		return nil, err
	}

	return p, nil
}

func configurePipelineFromUNetIO(p *Pipeline, unetIn, unetOut []TensorAttr, steps int) error {
	if len(unetIn) == 0 {
		return fmt.Errorf("unet has no inputs")
	}
	if len(unetOut) == 0 {
		return fmt.Errorf("unet has no outputs")
	}
	p.UNetInCount = len(unetIn)
	p.UNetOutSize = len(unetOut)

	sampleAttr, ok := findUNetSampleInput(unetIn)
	if !ok {
		return fmt.Errorf("unet has no 4D sample input")
	}
	if sampleAttr.Fmt == RKNN_TENSOR_NHWC {
		p.UNetInIsNHWC = true
		p.Height = int(sampleAttr.Dims[1]) * 8
		p.Width = int(sampleAttr.Dims[2]) * 8
	} else {
		p.UNetInIsNHWC = false
		p.Height = int(sampleAttr.Dims[2]) * 8
		p.Width = int(sampleAttr.Dims[3]) * 8
	}
	if p.Width <= 0 || p.Height <= 0 || p.Width%8 != 0 || p.Height%8 != 0 {
		return fmt.Errorf("unet sample input produced invalid image dimensions %dx%d", p.Width, p.Height)
	}

	if !p.IsSD15 {
		latentElems := 4 * (p.Height / 8) * (p.Width / 8)
		binding, err := resolveSDXLUNetInputs(unetIn, latentElems, clipMaxLength*2048, 256, 6, 1280)
		if err != nil {
			return fmt.Errorf("invalid SDXL UNet signature: %w", err)
		}
		if p.ModelDir != "" &&
			hasNonZeroTimeCondProjDim(filepath.Join(p.ModelDir, "unet", "config.json")) &&
			binding.timestepCondIdx < 0 {
			return fmt.Errorf("invalid SDXL UNet signature: config requires timestep_cond input")
		}
	}

	// Select scheduler mode:
	// - 3-input SD 1.5 UNet -> standard Euler with CFG
	// - 4-input SD 1.5 UNet (+ timestep_cond) -> LCM
	// - 5-input SDXL UNet without LCM metadata/timestep_cond -> standard Euler with CFG
	// - 6-input or LCM-configured SDXL UNet -> LCM
	schedMode := "lcm"
	if p.IsSD15 {
		if p.UNetInCount == 3 {
			schedMode = "euler"
			p.UseCFG = true
		} else {
			p.UseCFG = false
		}
	} else if !isLCMSDXLModel(p.ModelDir, unetIn) {
		schedMode = "euler"
		p.UseCFG = true
	} else {
		p.UseCFG = false
	}
	steps = p.EffectiveSteps(steps)
	if p.ModelDir != "" {
		schedCfg, err := LoadSchedulerConfig(filepath.Join(p.ModelDir, "scheduler", "scheduler_config.json"))
		if err != nil {
			return fmt.Errorf("load scheduler config: %w", err)
		}
		p.Sched = NewSchedulerWithConfig(steps, schedMode, schedCfg)
	} else {
		p.Sched = NewScheduler(steps, schedMode)
	}
	return nil
}

func isLCMSDXLModel(modelDir string, unetIn []TensorAttr) bool {
	for _, attr := range unetIn {
		if normalizedTensorName(attr) == "timestep_cond" || tensorAttrElementCount(attr) == 256 {
			return true
		}
	}
	if modelDir != "" {
		if hasNonZeroTimeCondProjDim(filepath.Join(modelDir, "unet", "config.json")) {
			return true
		}
		schedClass := readSchedulerClassName(filepath.Join(modelDir, "scheduler", "scheduler_config.json"))
		if strings.Contains(strings.ToLower(schedClass), "lcm") {
			return true
		}
		base := strings.ToLower(filepath.Base(filepath.Clean(modelDir)))
		if strings.Contains(base, "lcm") || strings.Contains(base, "turbo") {
			return true
		}
		if schedClass != "" {
			return false
		}
	}
	return true
}

func hasNonZeroTimeCondProjDim(configPath string) bool {
	data, err := os.ReadFile(configPath)
	if err != nil {
		return false
	}
	var cfg struct {
		TimeCondProjDim *int `json:"time_cond_proj_dim"`
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return false
	}
	return cfg.TimeCondProjDim != nil && *cfg.TimeCondProjDim > 0
}

func readSchedulerClassName(schedConfigPath string) string {
	data, err := os.ReadFile(schedConfigPath)
	if err != nil {
		return ""
	}
	var cfg struct {
		ClassName string `json:"_class_name"`
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return ""
	}
	return strings.TrimSpace(cfg.ClassName)
}

func configurePipelineFromVAEIO(p *Pipeline, vaeIn, vaeOut []TensorAttr) error {
	if len(vaeIn) == 0 {
		return fmt.Errorf("vae_decoder has no inputs")
	}
	if len(vaeOut) == 0 {
		return fmt.Errorf("vae_decoder has no outputs")
	}

	p.VAEInIsNHWC = vaeIn[0].Fmt == RKNN_TENSOR_NHWC
	p.VAEOutSize = len(vaeOut)
	p.VAEIsNHWC = vaeOut[0].Fmt == RKNN_TENSOR_NHWC

	if err := validateVAE4DTensorDims(vaeIn[0], 4, p.Height/8, p.Width/8, "input"); err != nil {
		return err
	}
	if err := validateVAE4DTensorDims(vaeOut[0], 3, p.Height, p.Width, "output"); err != nil {
		return err
	}
	return nil
}

func validateVAE4DTensorDims(attr TensorAttr, wantC, wantH, wantW int, kind string) error {
	if attr.NDims != 4 || (attr.Fmt != RKNN_TENSOR_NCHW && attr.Fmt != RKNN_TENSOR_NHWC) {
		return nil
	}
	var gotC, gotH, gotW int
	if attr.Fmt == RKNN_TENSOR_NHWC {
		gotH, gotW, gotC = int(attr.Dims[1]), int(attr.Dims[2]), int(attr.Dims[3])
	} else {
		gotC, gotH, gotW = int(attr.Dims[1]), int(attr.Dims[2]), int(attr.Dims[3])
	}
	if gotC == 0 || gotH == 0 || gotW == 0 {
		return nil
	}
	if gotC != wantC || gotH != wantH || gotW != wantW {
		return fmt.Errorf("vae_decoder %s has shape CxHxW=%dx%dx%d, expected %dx%dx%d", kind, gotC, gotH, gotW, wantC, wantH, wantW)
	}
	return nil
}

func (p *Pipeline) openSubmodel(sub string) (*RKNNContext, error) {
	ctx := &RKNNContext{}
	var path string
	switch sub {
	case "unet":
		if p.UNetModel != "" {
			path = resolveSubmodelPath(p.ModelDir, p.UNetModel, "unet")
		} else {
			path = filepath.Join(p.ModelDir, "unet", "model.rknn")
		}
	case "vae_decoder":
		if p.VAEModel != "" {
			path = resolveSubmodelPath(p.ModelDir, p.VAEModel, "vae_decoder")
		} else {
			path = filepath.Join(p.ModelDir, "vae_decoder", "model.rknn")
		}
	default:
		path = filepath.Join(p.ModelDir, sub, "model.rknn")
	}
	if err := ctx.Init(path); err != nil {
		return nil, err
	}
	if err := ctx.SetCoreMask(RKNN_NPU_CORE_0_1_2); err != nil {
		_ = ctx.Close()
		return nil, err
	}
	return ctx, nil
}

func resolveSubmodelPath(baseDir, override, subName string) string {
	clean := strings.TrimSpace(override)
	if clean == "" {
		return filepath.Join(baseDir, subName, "model.rknn")
	}
	if info, err := os.Stat(clean); err == nil {
		if !info.IsDir() {
			abs, _ := filepath.Abs(clean)
			return abs
		}
		subPath := filepath.Join(clean, subName, "model.rknn")
		if _, err := os.Stat(subPath); err == nil {
			abs, _ := filepath.Abs(subPath)
			return abs
		}
		modelPath := filepath.Join(clean, "model.rknn")
		if _, err := os.Stat(modelPath); err == nil {
			abs, _ := filepath.Abs(modelPath)
			return abs
		}
	}
	relPath := filepath.Join(baseDir, clean)
	if info, err := os.Stat(relPath); err == nil {
		if !info.IsDir() {
			abs, _ := filepath.Abs(relPath)
			return abs
		}
		subPath := filepath.Join(relPath, subName, "model.rknn")
		if _, err := os.Stat(subPath); err == nil {
			abs, _ := filepath.Abs(subPath)
			return abs
		}
		modelPath := filepath.Join(relPath, "model.rknn")
		if _, err := os.Stat(modelPath); err == nil {
			abs, _ := filepath.Abs(modelPath)
			return abs
		}
	}
	resolvedModel := GetRKNNModelPath(clean)
	subPath := filepath.Join(resolvedModel, subName, "model.rknn")
	if _, err := os.Stat(subPath); err == nil {
		return subPath
	}
	abs, _ := filepath.Abs(clean)
	return abs
}

func (p *Pipeline) Close() {}

func (p *Pipeline) Generate(prompt string, seed int64) (*image.RGBA, error) {
	return p.GenerateWithNegative(context.Background(), prompt, "", seed, nil)
}

func (p *Pipeline) GenerateWithContext(ctx context.Context, prompt string, seed int64, progressFn func(step, total int)) (*image.RGBA, error) {
	return p.GenerateWithNegative(ctx, prompt, "", seed, progressFn)
}

func (p *Pipeline) GenerateWithNegative(ctx context.Context, prompt, negativePrompt string, seed int64, progressFn func(step, total int)) (*image.RGBA, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	var latents []float32
	if p.IsSD15 {
		ids, _ := p.Tok.EncodeDual(prompt)
		condEmbeds, err := p.encodeSingleText(ids)
		if err != nil {
			return nil, fmt.Errorf("text encoding failed: %w", err)
		}

		var uncondEmbeds []float32
		if p.UseCFG {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			uncondIDs, _ := p.Tok.EncodeDual(negativePrompt)
			uncondEmbeds, err = p.encodeSingleText(uncondIDs)
			if err != nil {
				return nil, fmt.Errorf("uncond text encoding failed: %w", err)
			}
		}

		latents, err = p.runDiffusionSD15(ctx, condEmbeds, uncondEmbeds, seed, progressFn)
		if err != nil {
			return nil, fmt.Errorf("diffusion loop failed: %w", err)
		}
		// Release text embeddings before opening the large VAE decoder on CMA.
		condEmbeds = nil
		uncondEmbeds = nil
	} else {
		ids1, ids2 := p.Tok.EncodeDual(prompt)
		logSDXLTokenizationDebug("prompt", prompt, ids1, ids2)
		promptEmbeds, pooledEmbeds, err := p.encodeDualText(ids1, ids2)
		if err != nil {
			return nil, fmt.Errorf("text encoding failed: %w", err)
		}

		var uncondPromptEmbeds, uncondPooledEmbeds []float32
		if p.UseCFG {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			uncondIDs1, uncondIDs2 := p.Tok.EncodeDual(negativePrompt)
			logSDXLTokenizationDebug("negative prompt", negativePrompt, uncondIDs1, uncondIDs2)
			uncondPromptEmbeds, uncondPooledEmbeds, err = p.encodeDualText(uncondIDs1, uncondIDs2)
			if err != nil {
				return nil, fmt.Errorf("uncond text encoding failed: %w", err)
			}
		} else if os.Getenv("RKNN_DEBUG_TENSORS") == "1" && strings.TrimSpace(negativePrompt) != "" {
			fmt.Fprintln(os.Stderr, "[DEBUG] negative prompt is not encoded because this pipeline does not use CFG")
		}

		latents, err = p.runDiffusionSDXL(ctx, promptEmbeds, pooledEmbeds, uncondPromptEmbeds, uncondPooledEmbeds, seed, progressFn)
		if err != nil {
			return nil, fmt.Errorf("diffusion loop failed: %w", err)
		}
		// Release embeddings before opening the VAE decoder on CMA.
		promptEmbeds = nil
		pooledEmbeds = nil
		uncondPromptEmbeds = nil
		uncondPooledEmbeds = nil
	}

	if err := ctx.Err(); err != nil {
		return nil, err
	}
	runtime.GC()
	return p.decodeVAE(latents)
}

func logSDXLTokenizationDebug(label, text string, ids1, ids2 []int32) {
	if os.Getenv("RKNN_DEBUG_TENSORS") != "1" {
		return
	}
	fmt.Fprintf(os.Stderr, "[DEBUG] %s text=%q\n", label, text)
	fmt.Fprintf(os.Stderr, "[DEBUG] %s text_encoder token_ids=%v\n", label, ids1)
	fmt.Fprintf(os.Stderr, "[DEBUG] %s text_encoder_2 token_ids=%v\n", label, ids2)
}

type ioBuffers struct {
	ctx         *RKNNContext
	inputsAttr  []TensorAttr
	outputsAttr []TensorAttr
	inMems      []*TensorMem
	outMems     []*TensorMem
}

func allocIOBuffers(ctx *RKNNContext, minInputElements map[int]uint64) (*ioBuffers, error) {
	inputsAttr, outputsAttr, err := ctx.QueryIO()
	if err != nil {
		return nil, err
	}
	return allocIOBuffersFromAttrs(ctx, inputsAttr, outputsAttr, minInputElements)
}

func resolveIOBufferSizes(attr TensorAttr, minElements uint64, hasMin bool, kind string) (tensorSize, allocSize uint32, err error) {
	tensorSize = attr.Size
	if tensorSize == 0 {
		if elems := tensorAttrElementCount(attr); elems > 0 {
			if inferred, inferErr := inputTensorByteSize(attr, elems); inferErr == nil {
				tensorSize = inferred
			}
		}
	}
	if hasMin {
		minSize, sizeErr := inputTensorByteSize(attr, minElements)
		if sizeErr != nil {
			return 0, 0, fmt.Errorf("size %s tensor %d: %w", kind, attr.Index, sizeErr)
		}
		if minSize > tensorSize {
			tensorSize = minSize
		}
	}
	if tensorSize == 0 {
		return 0, 0, fmt.Errorf("%s tensor %d has zero buffer size", kind, attr.Index)
	}
	allocSize = tensorSize
	if attr.SizeWithPad > allocSize {
		allocSize = attr.SizeWithPad
	}
	return tensorSize, allocSize, nil
}

func allocIOBuffersFromAttrs(ctx *RKNNContext, inputsAttr, outputsAttr []TensorAttr, minInputElements map[int]uint64) (*ioBuffers, error) {
	b := &ioBuffers{
		ctx:         ctx,
		inputsAttr:  append([]TensorAttr(nil), inputsAttr...),
		outputsAttr: append([]TensorAttr(nil), outputsAttr...),
		inMems:      make([]*TensorMem, len(inputsAttr)),
		outMems:     make([]*TensorMem, len(outputsAttr)),
	}

	for i := range b.inputsAttr {
		attr := &b.inputsAttr[i]
		minElements, hasMin := minInputElements[i]
		tensorSize, allocSize, err := resolveIOBufferSizes(*attr, minElements, hasMin, "input")
		if err != nil {
			b.free()
			return nil, err
		}
		if attr.Size < tensorSize {
			attr.Size = tensorSize
		}
		mem, err := ctx.CreateMem(allocSize)
		if err != nil {
			b.free()
			return nil, fmt.Errorf("create input mem %d: %w", i, err)
		}
		b.inMems[i] = mem
		if err := ctx.SetIOMem(mem, attr); err != nil {
			b.free()
			return nil, fmt.Errorf("set input io mem %d: %w", i, err)
		}
	}

	for i := range b.outputsAttr {
		attr := &b.outputsAttr[i]
		tensorSize, allocSize, err := resolveIOBufferSizes(*attr, 0, false, "output")
		if err != nil {
			b.free()
			return nil, err
		}
		if attr.Size < tensorSize {
			attr.Size = tensorSize
		}
		mem, err := ctx.CreateMem(allocSize)
		if err != nil {
			b.free()
			return nil, fmt.Errorf("create output mem %d: %w", i, err)
		}
		b.outMems[i] = mem
		if err := ctx.SetIOMem(mem, attr); err != nil {
			b.free()
			return nil, fmt.Errorf("set output io mem %d: %w", i, err)
		}
	}

	return b, nil
}

func tensorElementByteSize(tensorType uint32) (uint64, error) {
	switch tensorType {
	case RKNN_TENSOR_INT64:
		return 8, nil
	case RKNN_TENSOR_INT32, RKNN_TENSOR_FLOAT32:
		return 4, nil
	case RKNN_TENSOR_FLOAT16:
		return 2, nil
	default:
		return 0, fmt.Errorf("unsupported tensor type %d", tensorType)
	}
}

func inputTensorByteSize(attr TensorAttr, elements uint64) (uint32, error) {
	elementBytes, err := tensorElementByteSize(attr.Type)
	if err != nil {
		return 0, fmt.Errorf("unsupported input tensor type %d", attr.Type)
	}
	size := elements * elementBytes
	if elements != 0 && size/elements != elementBytes {
		return 0, fmt.Errorf("input tensor size overflows")
	}
	if size > uint64(^uint32(0)) {
		return 0, fmt.Errorf("input tensor size %d exceeds supported buffer size", size)
	}
	return uint32(size), nil
}

func (b *ioBuffers) free() {
	if b == nil {
		return
	}
	for i, mem := range b.inMems {
		if mem != nil {
			if b.ctx != nil {
				_ = b.ctx.DestroyMem(mem)
			}
			b.inMems[i] = nil
		}
	}
	for i, mem := range b.outMems {
		if mem != nil {
			if b.ctx != nil {
				_ = b.ctx.DestroyMem(mem)
			}
			b.outMems[i] = nil
		}
	}
}

func (b *ioBuffers) runOnly() error {
	npu.Lock()
	ret := rknnRun(b.ctx.handle, nil)
	npu.Unlock()
	if ret != 0 {
		return fmt.Errorf("rknn_run failed: %d", ret)
	}
	return nil
}

func (b *ioBuffers) runAndReadOutputs() ([][]float32, error) {
	if err := b.runOnly(); err != nil {
		return nil, err
	}

	results := make([][]float32, len(b.outputsAttr))
	for i, attr := range b.outputsAttr {
		out, err := tensorMemToFloat32(b.outMems[i], attr)
		if err != nil {
			return nil, err
		}
		results[i] = out
	}
	return results, nil
}

func (b *ioBuffers) runAndReadFirstOutputInto(dst []float32) ([]float32, error) {
	if err := b.runOnly(); err != nil {
		return nil, err
	}
	if len(b.outputsAttr) == 0 {
		return nil, fmt.Errorf("model returned no outputs")
	}
	return tensorMemToFloat32Into(dst, b.outMems[0], b.outputsAttr[0])
}

func runSubmodelZeroCopy(ctx *RKNNContext, writeInput func(mem *TensorMem, attr TensorAttr) error) ([][]float32, []TensorAttr, error) {
	bufs, err := allocIOBuffers(ctx, nil)
	if err != nil {
		return nil, nil, err
	}
	defer bufs.free()

	if len(bufs.inputsAttr) == 0 {
		return nil, nil, fmt.Errorf("submodel has no inputs")
	}

	if err := writeInput(bufs.inMems[0], bufs.inputsAttr[0]); err != nil {
		return nil, nil, err
	}
	runtime.KeepAlive(bufs)

	outs, err := bufs.runAndReadOutputs()
	if err != nil {
		return nil, nil, err
	}
	return outs, bufs.outputsAttr, nil
}

func writeTokenIDsToMem(mem *TensorMem, attr TensorAttr, ids []int32) error {
	switch attr.Type {
	case RKNN_TENSOR_INT64:
		ids64 := make([]int64, len(ids))
		for i, v := range ids {
			ids64[i] = int64(v)
		}
		if err := copyInt64ToMem(mem, attr, ids64); err != nil {
			return err
		}
		runtime.KeepAlive(ids64)
		return nil
	case RKNN_TENSOR_INT32:
		return copyInt32ToMem(mem, attr, ids)
	default:
		return fmt.Errorf("token tensor %d has unsupported type %d", attr.Index, attr.Type)
	}
}

func writeTimestepToMem(mem *TensorMem, attr TensorAttr, timestep int) error {
	switch attr.Type {
	case RKNN_TENSOR_INT64:
		ts := []int64{int64(timestep)}
		if err := copyInt64ToMem(mem, attr, ts); err != nil {
			return err
		}
		runtime.KeepAlive(ts)
		return nil
	case RKNN_TENSOR_INT32:
		ts := []int32{int32(timestep)}
		if err := copyInt32ToMem(mem, attr, ts); err != nil {
			return err
		}
		runtime.KeepAlive(ts)
		return nil
	case RKNN_TENSOR_FLOAT32, RKNN_TENSOR_FLOAT16:
		ts := []float32{float32(timestep)}
		if err := copyTensorFloat32ToMem(mem, attr, ts); err != nil {
			return err
		}
		runtime.KeepAlive(ts)
		return nil
	default:
		return fmt.Errorf("unsupported timestep tensor type %d", attr.Type)
	}
}

func (p *Pipeline) encodeSingleText(ids []int32) ([]float32, error) {
	if len(ids) != clipMaxLength {
		return nil, fmt.Errorf("text_encoder input has %d token IDs, expected %d", len(ids), clipMaxLength)
	}
	enc, err := p.openSubmodel("text_encoder")
	if err != nil {
		return nil, err
	}
	defer func() { _ = enc.Close() }()

	outs, attrs, err := runSubmodelZeroCopy(enc, func(mem *TensorMem, attr TensorAttr) error {
		return writeTokenIDsToMem(mem, attr, ids)
	})
	if err != nil {
		return nil, err
	}
	if os.Getenv("RKNN_DEBUG_TENSORS") == "1" {
		for i, a := range attrs {
			fmt.Fprintf(os.Stderr, "[DEBUG] text_encoder out[%d]: name=%q dims=%v len=%d\n", i, normalizedTensorName(a), a.Dims[:a.NDims], len(outs[i]))
		}
		if selected, selErr := selectCLIP1HiddenOutput(outs, attrs); selErr == nil {
			var spikes []string
			for idx, v := range selected {
				if v > 50 || v < -50 {
					tok := idx / 768
					ch := idx % 768
					spikes = append(spikes, fmt.Sprintf("tok=%d ch=%d val=%.2f", tok, ch, v))
				}
			}
			fmt.Fprintf(os.Stderr, "[DEBUG] hidden1 |v|>50 count=%d (sample: %v)\n", len(spikes), spikes[:min(10, len(spikes))])
		}
	}
	return selectCLIP1HiddenOutput(outs, attrs)
}

func selectCLIP1HiddenOutput(outs [][]float32, attrs []TensorAttr) ([]float32, error) {
	if len(outs) == 0 {
		return nil, fmt.Errorf("text_encoder returned no outputs")
	}
	if len(outs) == 1 {
		if len(outs[0]) == 0 || len(outs[0])%clipMaxLength != 0 {
			return nil, fmt.Errorf("text_encoder output has %d values, expected a non-zero multiple of %d", len(outs[0]), clipMaxLength)
		}
		return outs[0], nil
	}

	const sdxlCLIP1HiddenSize = clipMaxLength * 768
	if penult, ok := selectPenultimateHiddenState(outs, attrs, sdxlCLIP1HiddenSize); ok {
		return penult, nil
	}
	for i, out := range outs {
		if len(out) == sdxlCLIP1HiddenSize && i < len(attrs) {
			switch normalizedTensorName(attrs[i]) {
			case "penultimate_hidden_state", "last_hidden_state", "hidden_states", "encoder_hidden_states":
				return out, nil
			}
		}
	}
	for _, out := range outs {
		if len(out) == sdxlCLIP1HiddenSize {
			return out, nil
		}
	}
	for i, out := range outs {
		if i < len(attrs) && attrs[i].NDims == 3 && len(out) > 0 && len(out)%clipMaxLength == 0 {
			return out, nil
		}
	}
	return nil, fmt.Errorf("text_encoder returned %d outputs with no %d-token sequence hidden state", len(outs), clipMaxLength)
}

func selectCLIP2Outputs(outs [][]float32, attrs []TensorAttr) (hidden2, pooled []float32, err error) {
	const (
		wantPooled  = 1280
		wantHidden2 = clipMaxLength * 1280
	)
	if len(outs) < 2 {
		return nil, nil, fmt.Errorf("text_encoder_2 returned %d outputs, expected at least 2", len(outs))
	}

	pooledIdx := -1
	hiddenIdx := -1
	for i, out := range outs {
		if i >= len(attrs) {
			continue
		}
		switch normalizedTensorName(attrs[i]) {
		case "text_embeds", "pooled_embeds", "pooler_output":
			if pooledIdx < 0 && len(out) == wantPooled {
				pooledIdx = i
			}
		case "penultimate_hidden_state":
			if hiddenIdx < 0 && len(out) == wantHidden2 {
				hiddenIdx = i
			}
		}
	}
	if hiddenIdx < 0 {
		if penult, ok := selectPenultimateHiddenState(outs, attrs, wantHidden2); ok {
			for i, out := range outs {
				if len(out) == wantHidden2 && &out[0] == &penult[0] {
					hiddenIdx = i
					break
				}
			}
		}
	}
	if hiddenIdx < 0 {
		for i, out := range outs {
			if i >= len(attrs) {
				continue
			}
			switch normalizedTensorName(attrs[i]) {
			case "last_hidden_state", "hidden_states", "encoder_hidden_states":
				if len(out) == wantHidden2 {
					hiddenIdx = i
				}
			}
			if hiddenIdx >= 0 {
				break
			}
		}
	}
	if pooledIdx < 0 {
		for i, out := range outs {
			if i != hiddenIdx && len(out) == wantPooled {
				pooledIdx = i
				break
			}
		}
	}
	if hiddenIdx < 0 {
		for i, out := range outs {
			if i != pooledIdx && len(out) == wantHidden2 {
				hiddenIdx = i
				break
			}
		}
	}
	if pooledIdx < 0 || hiddenIdx < 0 {
		sizes := make([]int, len(outs))
		for i, out := range outs {
			sizes[i] = len(out)
		}
		return nil, nil, fmt.Errorf("text_encoder_2 outputs %v do not contain expected pooled (%d) and hidden (%d) embeddings", sizes, wantPooled, wantHidden2)
	}
	return outs[hiddenIdx], outs[pooledIdx], nil
}

func concatSDXLTextEmbeddings(hidden1, hidden2 []float32) ([]float32, error) {
	const seqLen = clipMaxLength
	if want := seqLen * 768; len(hidden1) != want {
		return nil, fmt.Errorf("text_encoder hidden output has %d values, expected %d (77x768)", len(hidden1), want)
	}
	if want := seqLen * 1280; len(hidden2) != want {
		return nil, fmt.Errorf("text_encoder_2 hidden output has %d values, expected %d (77x1280)", len(hidden2), want)
	}

	var maxAbs float32
	if rawMax := strings.TrimSpace(os.Getenv("RKNN_CLIP1_MAX_ABS")); rawMax != "" {
		v, err := strconv.ParseFloat(rawMax, 32)
		if err != nil || v <= 0 {
			return nil, fmt.Errorf("invalid RKNN_CLIP1_MAX_ABS %q", rawMax)
		}
		maxAbs = float32(v)
	}

	scale1 := float32(1.0)
	if rawScale := strings.TrimSpace(os.Getenv("RKNN_CLIP1_SCALE")); rawScale != "" {
		v, err := strconv.ParseFloat(rawScale, 32)
		if err != nil || v <= 0 {
			return nil, fmt.Errorf("invalid RKNN_CLIP1_SCALE %q", rawScale)
		}
		scale1 = float32(v)
	}

	promptEmbeds := make([]float32, seqLen*(768+1280))
	for t := 0; t < seqLen; t++ {
		h1Src := hidden1[t*768 : (t+1)*768]
		h1Dst := promptEmbeds[t*2048 : t*2048+768]
		for i, v := range h1Src {
			val := v * scale1
			if maxAbs > 0 {
				if val > maxAbs {
					val = maxAbs
				} else if val < -maxAbs {
					val = -maxAbs
				}
			}
			h1Dst[i] = val
		}
		copy(promptEmbeds[t*2048+768:(t+1)*2048], hidden2[t*1280:(t+1)*1280])
	}
	return promptEmbeds, nil
}

func splitSDXLTextEmbeddings(embeds []float32) (clip1, clip2 []float32, err error) {
	const (
		clip1Width = 768
		clip2Width = 1280
		totalWidth = clip1Width + clip2Width
	)
	if len(embeds) != clipMaxLength*totalWidth {
		return nil, nil, fmt.Errorf("conditioning embeddings have %d values, expected %d (77x2048)",
			len(embeds), clipMaxLength*totalWidth)
	}

	clip1 = make([]float32, clipMaxLength*clip1Width)
	clip2 = make([]float32, clipMaxLength*clip2Width)
	for token := 0; token < clipMaxLength; token++ {
		src := embeds[token*totalWidth : (token+1)*totalWidth]
		copy(clip1[token*clip1Width:(token+1)*clip1Width], src[:clip1Width])
		copy(clip2[token*clip2Width:(token+1)*clip2Width], src[clip1Width:])
	}
	return clip1, clip2, nil
}

type sdxlTextEncoding struct {
	hidden1      []float32
	hidden2      []float32
	pooledEmbeds []float32
	promptEmbeds []float32
}

func (p *Pipeline) encodeDualText(ids1, ids2 []int32) (promptEmbeds []float32, pooledEmbeds []float32, err error) {
	encoded, err := p.encodeDualTextDetailed(ids1, ids2)
	if err != nil {
		return nil, nil, err
	}
	return encoded.promptEmbeds, encoded.pooledEmbeds, nil
}

func (p *Pipeline) encodeDualTextDetailed(ids1, ids2 []int32) (sdxlTextEncoding, error) {
	if len(ids2) != clipMaxLength {
		return sdxlTextEncoding{}, fmt.Errorf("text_encoder_2 input has %d token IDs, expected %d", len(ids2), clipMaxLength)
	}
	hidden1, err := p.encodeSingleText(ids1)
	if err != nil {
		return sdxlTextEncoding{}, err
	}

	enc2, err := p.openSubmodel("text_encoder_2")
	if err != nil {
		return sdxlTextEncoding{}, err
	}
	defer func() { _ = enc2.Close() }()

	outs2, attrs2, err := runSubmodelZeroCopy(enc2, func(mem *TensorMem, attr TensorAttr) error {
		return writeTokenIDsToMem(mem, attr, ids2)
	})
	if err != nil {
		return sdxlTextEncoding{}, err
	}

	hidden2, pooledEmbeds, err := selectCLIP2Outputs(outs2, attrs2)
	if err != nil {
		return sdxlTextEncoding{}, err
	}

	if os.Getenv("RKNN_DEBUG_TENSORS") == "1" {
		logTensorStats := func(label string, v []float32) {
			if len(v) == 0 {
				return
			}
			minV, maxV, sum, sumSq := v[0], v[0], 0.0, 0.0
			for _, x := range v {
				if x < minV {
					minV = x
				}
				if x > maxV {
					maxV = x
				}
				fx := float64(x)
				sum += fx
				sumSq += fx * fx
			}
			mean := sum / float64(len(v))
			std := math.Sqrt(math.Max(0, sumSq/float64(len(v))-mean*mean))
			fmt.Fprintf(os.Stderr, "[DEBUG] %s: len=%d min=%.4f max=%.4f mean=%.4f std=%.4f\n", label, len(v), minV, maxV, mean, std)
		}
		for i, a := range attrs2 {
			fmt.Fprintf(os.Stderr, "[DEBUG] text_encoder_2 out[%d]: name=%q dims=%v len=%d\n", i, normalizedTensorName(a), a.Dims[:a.NDims], len(outs2[i]))
		}
		logTensorStats("hidden1", hidden1)
		logTensorStats("hidden2", hidden2)
		logTensorStats("pooledEmbeds", pooledEmbeds)
	}

	promptEmbeds, err := concatSDXLTextEmbeddings(hidden1, hidden2)
	if err != nil {
		return sdxlTextEncoding{}, err
	}
	if os.Getenv("RKNN_DEBUG_TENSORS") == "1" {
		fmt.Fprintf(os.Stderr, "[DEBUG] conditioning prompt_embeds: %s\n", ComputeTensorStats(promptEmbeds))
		fmt.Fprintf(os.Stderr, "[DEBUG] conditioning pooled_embeds: %s\n", ComputeTensorStats(pooledEmbeds))
		conditioned1, conditioned2, err := splitSDXLTextEmbeddings(promptEmbeds)
		if err != nil {
			return sdxlTextEncoding{}, err
		}
		fmt.Fprintf(os.Stderr, "[DEBUG] conditioning CLIP1 (after scale/clamp): %s\n", ComputeTensorStats(conditioned1))
		fmt.Fprintf(os.Stderr, "[DEBUG] conditioning CLIP2: %s\n", ComputeTensorStats(conditioned2))
	}
	return sdxlTextEncoding{
		hidden1:      hidden1,
		hidden2:      hidden2,
		pooledEmbeds: pooledEmbeds,
		promptEmbeds: promptEmbeds,
	}, nil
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
	unet, err := p.openSubmodel("unet")
	if err != nil {
		return nil, err
	}
	defer func() {
		if unet != nil {
			_ = unet.Close()
		}
	}()

	bufs, err := allocIOBuffers(unet, nil)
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
		latents, err := p.runDiffusionSD15LCMWithBufs(ctx, bufs, condEmbeds, seed, progressFn)
		releaseUNet()
		return latents, err
	}
	if len(bufs.outputsAttr) == 0 {
		return nil, fmt.Errorf("SD 1.5 UNet has no outputs")
	}
	if len(bufs.inputsAttr) == 0 {
		return nil, fmt.Errorf("SD 1.5 UNet has no inputs")
	}

	latents, latentH, latentW := p.initLatents(seed)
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

		latents, err = p.stepSchedulerInto(latents, noisePred, timestep, latents)
		if err != nil {
			return nil, fmt.Errorf("scheduler step: %w", err)
		}
	}

	releaseUNet()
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

	if err := copyTensorFloat32ToMem(bufs.inMems[2], bufs.inputsAttr[2], embeds); err != nil {
		return nil, fmt.Errorf("LCM input embeddings: %w", err)
	}
	if err := copyTensorFloat32ToMem(bufs.inMems[3], bufs.inputsAttr[3], timestepCond); err != nil {
		return nil, fmt.Errorf("LCM input timestep condition: %w", err)
	}

	var scaledIn, nhwcIn, rawOut, nchwOut []float32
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
		latents, err = p.stepSchedulerInto(latents, modelOutput, timestep, latents)
		if err != nil {
			return nil, fmt.Errorf("LCM scheduler step: %w", err)
		}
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

	latents, latentH, latentW := p.initLatents(seed)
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

	bufs, err := allocIOBuffersFromAttrs(unet, inputsAttr, outputsAttr, minSizes)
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
	runSDXLStep := func(scaledLatents []float32, timestep int, embeds, pooled []float32, dst []float32) ([]float32, error) {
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
			return p.formatLatentFromOutputInto(dst, rawOut, bufs.outputsAttr[0], latentH, latentW)
		}
		dst, err = bufs.runAndReadFirstOutputInto(dst)
		if err != nil {
			return nil, fmt.Errorf("SDXL unet %w", err)
		}
		return p.formatLatentFromOutputInto(dst, dst, bufs.outputsAttr[0], latentH, latentW)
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
			uncondOut, err = runSDXLStep(scaledLatents, timestep, uncondPromptEmbeds, uncondPooledEmbeds, uncondOut)
			if err != nil {
				return nil, fmt.Errorf("uncond step: %w", err)
			}
			condOut, err = runSDXLStep(scaledLatents, timestep, promptEmbeds, pooledEmbeds, condOut)
			if err != nil {
				return nil, fmt.Errorf("cond step: %w", err)
			}
			cfgOut, err = applyClassifierFreeGuidanceInto(cfgOut, uncondOut, condOut, guidanceScale)
			if err != nil {
				return nil, err
			}
			outData = cfgOut
		} else {
			condOut, err = runSDXLStep(scaledLatents, timestep, promptEmbeds, pooledEmbeds, condOut)
			if err != nil {
				return nil, err
			}
			outData = condOut
		}
		latents, err = p.stepSchedulerInto(latents, outData, timestep, latents)
		if err != nil {
			return nil, fmt.Errorf("SDXL scheduler step: %w", err)
		}
	}

	releaseUNet()
	return latents, nil
}

func (p *Pipeline) decodeVAE(latents []float32) (*image.RGBA, error) {
	latentH, latentW := p.Height/8, p.Width/8
	if err := validateLatentSize(latents, latentH, latentW); err != nil {
		return nil, fmt.Errorf("VAE input: %w", err)
	}
	if p.Width <= 0 || p.Height <= 0 {
		return nil, fmt.Errorf("VAE decode failed: invalid image dimensions %dx%d", p.Width, p.Height)
	}

	plane := latentH * latentW
	for c := 0; c < 4; c++ {
		var chSlice []float32
		if p.VAEInIsNHWC {
			chSlice = make([]float32, plane)
			for hw := 0; hw < plane; hw++ {
				chSlice[hw] = latents[hw*4+c]
			}
		} else {
			if (c+1)*plane <= len(latents) {
				chSlice = latents[c*plane : (c+1)*plane]
			}
		}
		if len(chSlice) > 0 {
			st := ComputeTensorStats(chSlice)
			fmt.Printf("[DIAG] decodeVAE input latent channel %d: %s\n", c, st.String())
		}
	}

	vae, err := p.openSubmodel("vae_decoder")
	if err != nil {
		return nil, fmt.Errorf("VAE decode failed: %w", err)
	}
	defer func() { _ = vae.Close() }()

	scaleFactor := p.VAEScale
	if p.VAEScaleOverride > 0 {
		scaleFactor = p.VAEScaleOverride
	} else if scaleFactor == 0 {
		scaleFactor = sdxlVAEScaleFactor
	}
	if p.VAEScaleOverride <= 0 {
		if rawScale := strings.TrimSpace(os.Getenv("RKNN_VAE_SCALE_FACTOR")); rawScale != "" {
			v, err := strconv.ParseFloat(rawScale, 32)
			if err != nil || v <= 0 {
				return nil, fmt.Errorf("VAE decode failed: invalid RKNN_VAE_SCALE_FACTOR %q", rawScale)
			}
			scaleFactor = float32(v)
		}
	}

	invScale := float32(1.0) / scaleFactor

	var clampMax float32
	if rawClamp := strings.TrimSpace(os.Getenv("RKNN_VAE_CLAMP_MAX")); rawClamp != "" {
		v, err := strconv.ParseFloat(rawClamp, 32)
		if err != nil || v <= 0 {
			return nil, fmt.Errorf("VAE decode failed: invalid RKNN_VAE_CLAMP_MAX %q", rawClamp)
		}
		clampMax = float32(v)
	}

	clampVal := func(v float32) float32 {
		if clampMax > 0 {
			if v > clampMax {
				return clampMax
			}
			if v < -clampMax {
				return -clampMax
			}
		}
		return v
	}

	scaled := make([]float32, len(latents))
	if p.VAEInIsNHWC {
		plane := latentH * latentW
		for hw := 0; hw < plane; hw++ {
			dst := hw * 4
			for c := 0; c < 4; c++ {
				val := latents[c*plane+hw]
				if len(p.VAELatentsMean) == 4 && len(p.VAELatentsStd) == 4 && p.VAELatentsStd[c] != 0 {
					val = val*p.VAELatentsStd[c] + p.VAELatentsMean[c]
				}
				if p.VAEShiftFactor != 0 {
					val = val - p.VAEShiftFactor
				}
				scaled[dst+c] = clampVal(val) * invScale
			}
		}
	} else {
		plane := latentH * latentW
		for c := 0; c < 4; c++ {
			for hw := 0; hw < plane; hw++ {
				i := c*plane + hw
				val := latents[i]
				if len(p.VAELatentsMean) == 4 && len(p.VAELatentsStd) == 4 && p.VAELatentsStd[c] != 0 {
					val = val*p.VAELatentsStd[c] + p.VAELatentsMean[c]
				}
				if p.VAEShiftFactor != 0 {
					val = val - p.VAEShiftFactor
				}
				scaled[i] = clampVal(val) * invScale
			}
		}
	}

	bufs, err := allocIOBuffers(vae, map[int]uint64{0: uint64(len(scaled))})
	if err != nil {
		return nil, fmt.Errorf("VAE decode failed: %w", err)
	}
	defer bufs.free()

	if len(bufs.inputsAttr) == 0 {
		return nil, fmt.Errorf("VAE decode failed: decoder has no inputs")
	}
	if len(bufs.outputsAttr) == 0 {
		return nil, fmt.Errorf("VAE decode failed: decoder has no outputs")
	}

	for _, a := range bufs.inputsAttr {
		fmt.Printf("[DIAG] vae_decoder input [%d] name=%q dims=%s fmt=%s type=%s nElems=%d size=%d sizeWithPad=%d wStride=%d hStride=%d\n",
			a.Index, normalizedTensorName(a), formatDims(a), tensorFmtName(a.Fmt),
			tensorTypeName(a.Type), a.NElems, a.Size, a.SizeWithPad, a.WStride, a.HStride)
	}
	for _, a := range bufs.outputsAttr {
		fmt.Printf("[DIAG] vae_decoder output [%d] name=%q dims=%s fmt=%s type=%s nElems=%d size=%d sizeWithPad=%d wStride=%d hStride=%d\n",
			a.Index, normalizedTensorName(a), formatDims(a), tensorFmtName(a.Fmt),
			tensorTypeName(a.Type), a.NElems, a.Size, a.SizeWithPad, a.WStride, a.HStride)
	}

	if err := copyTensorFloat32ToMem(bufs.inMems[0], bufs.inputsAttr[0], scaled); err != nil {
		return nil, fmt.Errorf("VAE decode failed: input latents: %w", err)
	}
	runtime.KeepAlive(scaled)

	if dumpDir := os.Getenv("RKNN_VAE_DUMP_DIR"); dumpDir != "" {
		if err := os.MkdirAll(dumpDir, 0o755); err != nil {
			return nil, fmt.Errorf("VAE decode failed: mkdir dump dir %s: %w", dumpDir, err)
		}
		nchwIn := scaled
		if p.VAEInIsNHWC {
			nchwIn = nhwcToNCHW4(scaled, latentH, latentW)
		}
		if err := SaveFloat32Bin(filepath.Join(dumpDir, "vae_in_nchw.bin"), nchwIn); err != nil {
			return nil, fmt.Errorf("VAE decode failed: save vae_in_nchw.bin: %w", err)
		}
	}

	if err := bufs.runOnly(); err != nil {
		return nil, fmt.Errorf("VAE decode failed: %w", err)
	}

	if rawOut, err := tensorMemToFloat32(bufs.outMems[0], bufs.outputsAttr[0]); err == nil {
		outH, outW := p.Height, p.Width
		outPlane := outH * outW
		for c := 0; c < 3; c++ {
			var chSlice []float32
			var oobLess, oobGreater int
			if p.VAEIsNHWC {
				chSlice = make([]float32, outPlane)
				for hw := 0; hw < outPlane; hw++ {
					v := rawOut[hw*3+c]
					chSlice[hw] = v
					if v <= -1.0 {
						oobLess++
					}
					if v >= 1.0 {
						oobGreater++
					}
				}
			} else {
				if (c+1)*outPlane <= len(rawOut) {
					chSlice = rawOut[c*outPlane : (c+1)*outPlane]
					for _, v := range chSlice {
						if v <= -1.0 {
							oobLess++
						}
						if v >= 1.0 {
							oobGreater++
						}
					}
				}
			}
			if len(chSlice) > 0 {
				st := ComputeTensorStats(chSlice)
				fmt.Printf("[DIAG] vae_decoder raw output channel %d (RGB): %s | oob(<= -1.0)=%d oob(>= 1.0)=%d\n",
					c, st.String(), oobLess, oobGreater)
			}
		}
	}

	img, err := tensorMemToRGBA(bufs.outMems[0], bufs.outputsAttr[0], p.Width, p.Height, p.VAEIsNHWC)
	if err != nil {
		return nil, fmt.Errorf("VAE decode failed: %w", err)
	}

	if dumpDir := os.Getenv("RKNN_VAE_DUMP_DIR"); dumpDir != "" {
		rawOut, err := tensorMemToFloat32(bufs.outMems[0], bufs.outputsAttr[0])
		if err != nil {
			return nil, fmt.Errorf("VAE decode failed: read dump output: %w", err)
		}
		nchwOut := rawOut
		if p.VAEIsNHWC {
			nchwOut = make([]float32, len(rawOut))
			plane := p.Width * p.Height
			for idx := 0; idx < plane; idx++ {
				srcOff := idx * 3
				nchwOut[0*plane+idx] = rawOut[srcOff+0]
				nchwOut[1*plane+idx] = rawOut[srcOff+1]
				nchwOut[2*plane+idx] = rawOut[srcOff+2]
			}
		}
		if err := SaveFloat32Bin(filepath.Join(dumpDir, "vae_out_nchw.bin"), nchwOut); err != nil {
			return nil, fmt.Errorf("VAE decode failed: save vae_out_nchw.bin: %w", err)
		}
	}

	return img, nil
}

func validateInputTensorBuffer(mem *TensorMem, attr TensorAttr, elements, elementBytes uint64) error {
	if mem == nil || mem.VirtAddr == nil {
		return fmt.Errorf("tensor %d has no bound input memory", attr.Index)
	}
	if elementBytes == 0 {
		return fmt.Errorf("tensor %d has invalid element byte size 0", attr.Index)
	}
	if elements == 0 {
		return fmt.Errorf("tensor %d input must not be empty", attr.Index)
	}
	sourceBytes := elements * elementBytes
	if sourceBytes/elementBytes != elements {
		return fmt.Errorf("tensor %d input size overflows (%d elements)", attr.Index, elements)
	}
	if mem.Size == 0 || uint64(mem.Size)%elementBytes != 0 {
		return fmt.Errorf("tensor %d has invalid input buffer size %d bytes for %d-byte elements", attr.Index, mem.Size, elementBytes)
	}
	if attr.Size > 0 && uint64(attr.Size)%elementBytes != 0 {
		return fmt.Errorf("tensor %d reports invalid size %d bytes for %d-byte elements", attr.Index, attr.Size, elementBytes)
	}
	if attr.Size > mem.Size {
		return fmt.Errorf("tensor %d reports size %d bytes, larger than its %d-byte input buffer", attr.Index, attr.Size, mem.Size)
	}
	if sourceBytes > uint64(mem.Size) {
		return fmt.Errorf("tensor %d input has %d elements (%d bytes), exceeding its %d-byte buffer (reported tensor size %d)", attr.Index, elements, sourceBytes, mem.Size, attr.Size)
	}
	if attr.Size > 0 && sourceBytes > uint64(attr.Size) {
		return fmt.Errorf("tensor %d input has %d elements (%d bytes), exceeding reported tensor size %d bytes", attr.Index, elements, sourceBytes, attr.Size)
	}
	if attr.NElems > 0 {
		if elements != uint64(attr.NElems) {
			return fmt.Errorf("tensor %d input has %d elements, but tensor expects %d elements", attr.Index, elements, attr.NElems)
		}
	} else if attr.Size > 0 {
		if sourceBytes != uint64(attr.Size) {
			return fmt.Errorf("tensor %d input has %d elements (%d bytes), but tensor size is %d bytes (buffer %d bytes)", attr.Index, elements, sourceBytes, attr.Size, mem.Size)
		}
	} else if sourceBytes != uint64(mem.Size) {
		return fmt.Errorf("tensor %d input has %d elements (%d bytes), but its buffer is %d bytes", attr.Index, elements, sourceBytes, mem.Size)
	}
	return nil
}

func copyInt64ToMem(mem *TensorMem, attr TensorAttr, src []int64) error {
	if attr.Type != RKNN_TENSOR_INT64 {
		return fmt.Errorf("tensor %d has type %d; expected int64", attr.Index, attr.Type)
	}
	if err := validateInputTensorBuffer(mem, attr, uint64(len(src)), 8); err != nil {
		return err
	}
	dest := unsafe.Slice((*int64)(mem.VirtAddr), len(src))
	copy(dest, src)
	return nil
}

func copyInt32ToMem(mem *TensorMem, attr TensorAttr, src []int32) error {
	if attr.Type != RKNN_TENSOR_INT32 {
		return fmt.Errorf("tensor %d has type %d; expected int32", attr.Index, attr.Type)
	}
	if err := validateInputTensorBuffer(mem, attr, uint64(len(src)), 4); err != nil {
		return err
	}
	dest := unsafe.Slice((*int32)(mem.VirtAddr), len(src))
	copy(dest, src)
	return nil
}

func copyTensorFloat32ToMem(mem *TensorMem, attr TensorAttr, src []float32) error {
	var elementBytes uint64
	switch attr.Type {
	case RKNN_TENSOR_FLOAT16:
		elementBytes = 2
	case RKNN_TENSOR_FLOAT32:
		elementBytes = 4
	default:
		return fmt.Errorf("tensor %d has unsupported float input type %d", attr.Index, attr.Type)
	}
	if err := validateInputTensorBuffer(mem, attr, uint64(len(src)), elementBytes); err != nil {
		return err
	}
	if attr.Type == RKNN_TENSOR_FLOAT16 {
		dest := unsafe.Slice((*uint16)(mem.VirtAddr), len(src))
		for i := range src {
			dest[i] = float32ToFloat16(src[i])
		}
		return nil
	}
	dest := unsafe.Slice((*float32)(mem.VirtAddr), len(src))
	copy(dest, src)
	return nil
}

func tensorMemToFloat32(mem *TensorMem, attr TensorAttr) ([]float32, error) {
	return tensorMemToFloat32Into(nil, mem, attr)
}

func tensorMemToFloat32Into(dst []float32, mem *TensorMem, attr TensorAttr) ([]float32, error) {
	if mem == nil || mem.VirtAddr == nil {
		return nil, fmt.Errorf("tensor %d has no bound memory", attr.Index)
	}
	if attr.Size == 0 || attr.Size > mem.Size {
		return nil, fmt.Errorf("tensor %d reports output size %d bytes, but its buffer is %d bytes", attr.Index, attr.Size, mem.Size)
	}
	switch attr.Type {
	case RKNN_TENSOR_FLOAT16:
		if attr.Size%2 != 0 {
			return nil, fmt.Errorf("tensor %d has invalid float16 byte size %d", attr.Index, attr.Size)
		}
		n := int(attr.Size / 2)
		src := unsafe.Slice((*uint16)(mem.VirtAddr), n)
		if cap(dst) < n {
			dst = make([]float32, n)
		} else {
			dst = dst[:n]
		}
		for i, v := range src {
			dst[i] = float16ToFloat32(v)
		}
		return dst, nil
	case RKNN_TENSOR_FLOAT32:
		if attr.Size%4 != 0 {
			return nil, fmt.Errorf("tensor %d has invalid float32 byte size %d", attr.Index, attr.Size)
		}
		n := int(attr.Size / 4)
		src := unsafe.Slice((*float32)(mem.VirtAddr), n)
		if cap(dst) < n {
			dst = make([]float32, n)
		} else {
			dst = dst[:n]
		}
		copy(dst, src)
		return dst, nil
	default:
		return nil, fmt.Errorf("unsupported output tensor type %d for tensor %d", attr.Type, attr.Index)
	}
}

func floatToUint8(v float32) uint8 {
	x := float64(v)*127.5 + 127.5
	if !(x > 0) {
		return 0
	}
	if x >= 255 {
		return 255
	}
	return uint8(math.Round(x))
}

func tensorMemToRGBA(mem *TensorMem, attr TensorAttr, width, height int, isNHWC bool) (*image.RGBA, error) {
	if mem == nil || mem.VirtAddr == nil {
		return nil, fmt.Errorf("tensor %d has no bound memory", attr.Index)
	}
	if width <= 0 || height <= 0 {
		return nil, fmt.Errorf("invalid image dimensions %dx%d", width, height)
	}
	if attr.Size == 0 || attr.Size > mem.Size {
		return nil, fmt.Errorf("tensor %d reports output size %d bytes, but its buffer is %d bytes", attr.Index, attr.Size, mem.Size)
	}

	planeSize := width * height
	wantElems := planeSize * 3
	img := image.NewRGBA(image.Rect(0, 0, width, height))
	pix := img.Pix

	switch attr.Type {
	case RKNN_TENSOR_FLOAT16:
		if attr.Size%2 != 0 {
			return nil, fmt.Errorf("tensor %d has invalid float16 byte size %d", attr.Index, attr.Size)
		}
		n := int(attr.Size / 2)
		if n != wantElems {
			return nil, fmt.Errorf("output tensor has %d values, expected %d for RGB image %dx%d", n, wantElems, width, height)
		}
		src := unsafe.Slice((*uint16)(mem.VirtAddr), n)
		if isNHWC {
			for idx := 0; idx < planeSize; idx++ {
				srcOff := idx * 3
				dstOff := idx * 4
				pix[dstOff+0] = floatToUint8(float16ToFloat32(src[srcOff+0]))
				pix[dstOff+1] = floatToUint8(float16ToFloat32(src[srcOff+1]))
				pix[dstOff+2] = floatToUint8(float16ToFloat32(src[srcOff+2]))
				pix[dstOff+3] = 255
			}
		} else {
			for idx := 0; idx < planeSize; idx++ {
				dstOff := idx * 4
				pix[dstOff+0] = floatToUint8(float16ToFloat32(src[idx]))
				pix[dstOff+1] = floatToUint8(float16ToFloat32(src[planeSize+idx]))
				pix[dstOff+2] = floatToUint8(float16ToFloat32(src[2*planeSize+idx]))
				pix[dstOff+3] = 255
			}
		}
		return img, nil
	case RKNN_TENSOR_FLOAT32:
		if attr.Size%4 != 0 {
			return nil, fmt.Errorf("tensor %d has invalid float32 byte size %d", attr.Index, attr.Size)
		}
		n := int(attr.Size / 4)
		if n != wantElems {
			return nil, fmt.Errorf("output tensor has %d values, expected %d for RGB image %dx%d", n, wantElems, width, height)
		}
		src := unsafe.Slice((*float32)(mem.VirtAddr), n)
		if isNHWC {
			for idx := 0; idx < planeSize; idx++ {
				srcOff := idx * 3
				dstOff := idx * 4
				pix[dstOff+0] = floatToUint8(src[srcOff+0])
				pix[dstOff+1] = floatToUint8(src[srcOff+1])
				pix[dstOff+2] = floatToUint8(src[srcOff+2])
				pix[dstOff+3] = 255
			}
		} else {
			for idx := 0; idx < planeSize; idx++ {
				dstOff := idx * 4
				pix[dstOff+0] = floatToUint8(src[idx])
				pix[dstOff+1] = floatToUint8(src[planeSize+idx])
				pix[dstOff+2] = floatToUint8(src[2*planeSize+idx])
				pix[dstOff+3] = 255
			}
		}
		return img, nil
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
			exp = 127 - 15 + 1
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
	rawExp := int((bits >> 23) & 0xff)
	mant := bits & 0x7fffff

	if rawExp == 0xff {
		if mant != 0 {
			return sign | 0x7e00 | uint16(mant>>13)
		}
		return sign | 0x7c00
	}

	exp := rawExp - 127 + 15
	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		mant |= 0x800000
		shift := uint(14 - exp)
		rounded := (mant + ((uint32(1) << (shift - 1)) - 1) + ((mant >> shift) & 1)) >> shift
		return sign | uint16(rounded)
	}
	if exp >= 31 {
		return sign | 0x7c00
	}
	roundedMant := (mant + 0x0fff + ((mant >> 13) & 1)) >> 13
	return sign | uint16((exp<<10)+int(roundedMant))
}

func nchwToNHWC4(nchw []float32, h, w int) []float32 {
	return nchwToNHWC4Into(nil, nchw, h, w)
}

func nchwToNHWC4Into(nhwc, nchw []float32, h, w int) []float32 {
	if cap(nhwc) < len(nchw) {
		nhwc = make([]float32, len(nchw))
	} else {
		nhwc = nhwc[:len(nchw)]
	}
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
	return nhwcToNCHW4Into(nil, nhwc, h, w)
}

func nhwcToNCHW4Into(nchw, nhwc []float32, h, w int) []float32 {
	if cap(nchw) < len(nhwc) {
		nchw = make([]float32, len(nhwc))
	} else {
		nchw = nchw[:len(nhwc)]
	}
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
	if s <= 0 {
		return p.DefaultSteps()
	}
	if s > 30 {
		return 30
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
	if math.IsNaN(float64(g)) || g == 0 {
		return p.DefaultGuidance()
	}
	if g < 1.0 {
		return 1.0
	}
	if p.UseCFG {
		if g > 15.0 {
			return 15.0
		}
		return g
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
	logStep := math.Log(10000.0) / float64(halfDim-1)
	for i := 0; i < halfDim; i++ {
		freq := math.Exp(-float64(i) * logStep)
		angle := float64(w) * freq
		emb[i] = float32(math.Sin(angle))
		emb[i+halfDim] = float32(math.Cos(angle))
	}
	return emb
}

func parseHiddenStateLayerIndex(name string) (int, bool) {
	const prefix = "hidden_states."
	if !strings.HasPrefix(name, prefix) {
		return -1, false
	}
	suffix := strings.TrimPrefix(name, prefix)
	if suffix == "" || strings.Contains(suffix, ".") {
		return -1, false
	}
	idx, err := strconv.Atoi(suffix)
	if err != nil || idx < 0 {
		return -1, false
	}
	return idx, true
}

func selectPenultimateHiddenState(outs [][]float32, attrs []TensorAttr, wantLen int) ([]float32, bool) {
	maxIdx := -1
	for i, out := range outs {
		if i >= len(attrs) || len(out) != wantLen {
			continue
		}
		if idx, ok := parseHiddenStateLayerIndex(normalizedTensorName(attrs[i])); ok && idx > maxIdx {
			maxIdx = idx
		}
	}
	if maxIdx < 2 {
		return nil, false
	}
	wantIdx := maxIdx - 2
	for i, out := range outs {
		if i >= len(attrs) || len(out) != wantLen {
			continue
		}
		if idx, ok := parseHiddenStateLayerIndex(normalizedTensorName(attrs[i])); ok && idx == wantIdx {
			return out, true
		}
	}
	return nil, false
}
