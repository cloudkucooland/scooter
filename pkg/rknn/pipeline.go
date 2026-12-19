package rknn

import (
	"context"
	"encoding/json"
	"fmt"
	"image"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
)

const (
	sdxlVAEScaleFactor float32 = 0.13025
	// sdxlVAEScaleFactor float32 = 0.10025 // SCB testing a theory
	sd15VAEScaleFactor float32 = 0.18215
)

type Pipeline struct {
	ModelDir            string
	VAEModel            string
	UNetModel           string
	VAEModelPath        string
	UNetModelPath       string
	VAEScaleOverride    float32
	ClipSkip            int
	Tok                 *Tokenizer
	Sched               *Scheduler
	SchedulerConfig     SchedulerConfig
	SchedulerConfigPath string
	SchedulerModeReason string
	GuidanceScale       float32

	IsSD15         bool
	UseCFG         bool
	VAEScale       float32
	VAEScaleSource string
	VAEShiftFactor float32
	VAELatentsMean []float32
	VAELatentsStd  []float32
	unetConfigPath string
	vaeConfigPath  string
	Width          int
	Height         int
	UNetInCount    int
	UNetInIsNHWC   bool
	VAEInIsNHWC    bool
	VAEIsNHWC      bool
	UNetOutSize    int
	VAEOutSize     int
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
	p.VAEScaleSource = "built-in SDXL default"

	// Detect SD 1.5 vs SDXL by checking for text_encoder_2/model.rknn.
	textEncoder2Path := filepath.Join(modelDir, "text_encoder_2", "model.rknn")
	if _, err := os.Stat(textEncoder2Path); err != nil {
		if !os.IsNotExist(err) {
			return nil, fmt.Errorf("stat SDXL text encoder model %s: %w", textEncoder2Path, err)
		}
		p.IsSD15 = true
		p.VAEScale = sd15VAEScaleFactor
		p.VAEScaleSource = "built-in SD 1.5 default"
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
	p.UNetModelPath = unetPath
	p.unetConfigPath = resolveUNetConfigPath(modelDir, unetPath)

	vaePath := filepath.Join(modelDir, "vae_decoder", "model.rknn")
	if vaeModel != "" {
		vaePath = resolveSubmodelPath(modelDir, vaeModel, "vae_decoder")
	}
	if info, err := os.Stat(vaePath); err != nil {
		return nil, fmt.Errorf("stat vae model %s: %w", vaePath, err)
	} else if info.IsDir() {
		return nil, fmt.Errorf("vae model path is a directory: %s", vaePath)
	}
	p.VAEModelPath = vaePath

	// Try loading scaling_factor, shift_factor, latents_mean, latents_std from vae_decoder/config.json or vae/config.json
	baseVaeDir := filepath.Dir(vaePath)
	for _, cfgPath := range []string{
		filepath.Join(baseVaeDir, "config.json"),
		filepath.Join(filepath.Dir(modelDir), "vae", "config.json"),
	} {
		if data, err := os.ReadFile(cfgPath); err == nil {
			p.vaeConfigPath = cfgPath
			var cfg map[string]interface{}
			if json.Unmarshal(data, &cfg) == nil {
				if sf, ok := cfg["scaling_factor"].(float64); ok && sf > 0 {
					p.VAEScale = float32(sf)
					p.VAEScaleSource = "VAE config: " + cfgPath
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
		condEmbeds, err := p.encodeSingleText(ctx, ids)
		if err != nil {
			return nil, fmt.Errorf("text encoding failed: %w", err)
		}

		var uncondEmbeds []float32
		if p.UseCFG {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			uncondIDs, _ := p.Tok.EncodeDual(negativePrompt)
			uncondEmbeds, err = p.encodeSingleText(ctx, uncondIDs)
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
		promptEmbeds, pooledEmbeds, err := p.encodeDualText(ctx, ids1, ids2)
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
			uncondPromptEmbeds, uncondPooledEmbeds, err = p.encodeDualText(ctx, uncondIDs1, uncondIDs2)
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
