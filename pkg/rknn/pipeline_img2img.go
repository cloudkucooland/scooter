package rknn

import (
	"context"
	"fmt"
	"image"
	"math"
	"runtime"
)

func preprocessImageFloat32(img image.Image, targetW, targetH, channels int, isNHWC bool) []float32 {
	bounds := img.Bounds()
	srcW := bounds.Dx()
	srcH := bounds.Dy()

	outSize := targetW * targetH * channels
	buf := make([]float32, outSize)

	for y := 0; y < targetH; y++ {
		srcY := bounds.Min.Y + (y*srcH)/targetH
		for x := 0; x < targetW; x++ {
			srcX := bounds.Min.X + (x*srcW)/targetW
			c := img.At(srcX, srcY)
			r16, g16, b16, _ := c.RGBA()
			r := float32(r16>>8)/255.0*2.0 - 1.0
			g := float32(g16>>8)/255.0*2.0 - 1.0
			b := float32(b16>>8)/255.0*2.0 - 1.0

			if isNHWC {
				idx := (y*targetW + x) * channels
				buf[idx] = r
				if channels > 1 {
					buf[idx+1] = g
				}
				if channels > 2 {
					buf[idx+2] = b
				}
			} else {
				spatialIdx := y*targetW + x
				buf[spatialIdx] = r
				if channels > 1 {
					buf[targetW*targetH+spatialIdx] = g
				}
				if channels > 2 {
					buf[2*targetW*targetH+spatialIdx] = b
				}
			}
		}
	}
	return buf
}

func (p *Pipeline) encodeVAE(img image.Image) ([]float32, error) {
	vae, err := p.openSubmodel("vae_encoder")
	if err != nil {
		return nil, fmt.Errorf("VAE encode failed (ensure vae_encoder/model.rknn exists): %w", err)
	}
	defer func() { _ = vae.Close() }()

	inputsAttr, outputsAttr, err := vae.QueryIO()
	if err != nil {
		return nil, fmt.Errorf("VAE encoder query IO: %w", err)
	}
	if len(inputsAttr) == 0 || len(outputsAttr) == 0 {
		return nil, fmt.Errorf("VAE encoder has invalid IO tensors")
	}

	latentH, latentW := p.Height/8, p.Width/8
	isNHWC := inputsAttr[0].Fmt == RKNN_TENSOR_NHWC

	inputPixels := preprocessImageFloat32(img, p.Width, p.Height, 3, isNHWC)

	bufs, err := allocIOBuffers(vae, map[int]uint64{0: uint64(len(inputPixels) * 4)})
	if err != nil {
		return nil, fmt.Errorf("VAE encoder alloc buffers: %w", err)
	}
	defer bufs.free()

	if err := copyTensorFloat32ToMem(bufs.inMems[0], bufs.inputsAttr[0], inputPixels); err != nil {
		return nil, fmt.Errorf("VAE encoder input copy: %w", err)
	}
	runtime.KeepAlive(inputPixels)

	if err := bufs.runOnly(); err != nil {
		return nil, fmt.Errorf("VAE encoder run: %w", err)
	}

	rawOut, err := tensorMemToFloat32(bufs.outMems[0], bufs.outputsAttr[0])
	if err != nil {
		return nil, fmt.Errorf("VAE encoder read output: %w", err)
	}
	latents, err := p.formatLatentFromOutput(rawOut, bufs.outputsAttr[0], latentH, latentW)
	if err != nil {
		return nil, fmt.Errorf("VAE encoder format output latents: %w", err)
	}

	diagPrintf("[DIAG] encodeVAE output latents: %s\n", ComputeTensorStats(latents))

	return latents, nil
}

func (p *Pipeline) initLatentsFromImage(img image.Image, strength float32, seed int64) ([]float32, int, int, error) {
	latentH := p.Height / 8
	latentW := p.Width / 8

	z0, err := p.encodeVAE(img)
	if err != nil {
		return nil, 0, 0, err
	}

	if err := validateLatentSize(z0, latentH, latentW); err != nil {
		return nil, 0, 0, fmt.Errorf("encoded image latents invalid size: %w", err)
	}

	p.Sched.Reset(seed)
	if strength <= 0.0 {
		strength = 0.01
	}
	if strength > 1.0 {
		strength = 1.0
	}

	totalSteps := p.Sched.Steps
	startStep := int(math.Round(float64(totalSteps) * (1.0 - float64(strength))))
	if startStep < 0 {
		startStep = 0
	}
	if startStep >= totalSteps {
		startStep = totalSteps - 1
	}

	latents := make([]float32, len(z0))
	copy(latents, z0)

	if startStep >= 0 && startStep < len(p.Sched.Timesteps) {
		timestep := p.Sched.Timesteps[startStep]
		timestep = p.Sched.clampTimestep(timestep)
		alphaProdT := p.Sched.AlphasCumprod[timestep]
		sqrtAlphaT := math.Sqrt(alphaProdT)
		sqrtBetaT := math.Sqrt(1.0 - alphaProdT)

		descending := false
		if len(p.Sched.Timesteps) > 1 && p.Sched.Timesteps[0] > p.Sched.Timesteps[len(p.Sched.Timesteps)-1] {
			descending = true
		}

		diagPrintf("[DIAG] initLatentsFromImage: totalSteps=%d, startStep=%d, timestep=%d, alphaProdT=%f\n", totalSteps, startStep, timestep, alphaProdT)
		diagPrintf("[DIAG] initLatentsFromImage: len(Timesteps)=%d, descending=%v (Timesteps[0]=%d, Timesteps[last]=%d)\n", len(p.Sched.Timesteps), descending, p.Sched.Timesteps[0], p.Sched.Timesteps[len(p.Sched.Timesteps)-1])
		diagPrintf("[DIAG] initLatentsFromImage: sqrtAlphaT=%f, sqrtBetaT=%f\n", sqrtAlphaT, sqrtBetaT)

		if startStep > 0 {
			for i := range latents {
				noise := p.Sched.rng.NormFloat64()
				if (p.Sched.Mode == "euler" || len(p.Sched.Sigmas) > 0) && p.Sched.Mode != "lcm" && startStep < len(p.Sched.Sigmas) {
					sigma := p.Sched.Sigmas[startStep]
					latents[i] = float32(float64(z0[i]) + sigma*noise)
				} else {
					latents[i] = float32(sqrtAlphaT*float64(z0[i]) + sqrtBetaT*noise)
				}
			}
			p.Sched.stepIndex = startStep
		} else {
			p.Sched.stepIndex = 0
		}
	} else {
		p.Sched.stepIndex = 0
	}

	return latents, latentH, latentW, nil
}

func (p *Pipeline) GenerateWithImg2Img(ctx context.Context, prompt string, img image.Image, strength float32, seed int64, progressFn func(step, total int)) (*image.RGBA, error) {
	return p.GenerateWithImg2ImgAndNegative(ctx, prompt, "", img, strength, seed, progressFn)
}

func (p *Pipeline) GenerateWithImg2ImgAndNegative(ctx context.Context, prompt, negativePrompt string, img image.Image, strength float32, seed int64, progressFn func(step, total int)) (*image.RGBA, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	latents, latentH, latentW, err := p.initLatentsFromImage(img, strength, seed)
	if err != nil {
		return nil, fmt.Errorf("img2img latent initialization failed: %w", err)
	}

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

		latents, err = p.runDiffusionSD15WithLatents(ctx, condEmbeds, uncondEmbeds, latents, latentH, latentW, progressFn)
		if err != nil {
			return nil, fmt.Errorf("diffusion loop failed: %w", err)
		}
	} else {
		ids1, ids2 := p.Tok.EncodeDual(prompt)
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
			uncondPromptEmbeds, uncondPooledEmbeds, err = p.encodeDualText(ctx, uncondIDs1, uncondIDs2)
			if err != nil {
				return nil, fmt.Errorf("uncond text encoding failed: %w", err)
			}
		}

		latents, err = p.runDiffusionSDXLWithLatents(ctx, promptEmbeds, pooledEmbeds, uncondPromptEmbeds, uncondPooledEmbeds, latents, latentH, latentW, progressFn)
		if err != nil {
			return nil, fmt.Errorf("diffusion loop failed: %w", err)
		}
	}

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	return p.decodeVAE(latents)
}
