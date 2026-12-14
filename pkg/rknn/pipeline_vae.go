package rknn

import (
	"fmt"
	"image"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
)

func (p *Pipeline) decodeVAE(latents []float32) (*image.RGBA, error) {
	latentH, latentW := p.Height/8, p.Width/8
	if err := validateLatentSize(latents, latentH, latentW); err != nil {
		return nil, fmt.Errorf("VAE input: %w", err)
	}
	if p.Width <= 0 || p.Height <= 0 {
		return nil, fmt.Errorf("VAE decode failed: invalid image dimensions %dx%d", p.Width, p.Height)
	}

	plane := latentH * latentW
	if diagnosticsEnabled() {
		for c := 0; c < 4; c++ {
			var chSlice []float32
			if p.VAEInIsNHWC {
				chSlice = make([]float32, plane)
				for hw := 0; hw < plane; hw++ {
					chSlice[hw] = latents[hw*4+c]
				}
			} else if (c+1)*plane <= len(latents) {
				chSlice = latents[c*plane : (c+1)*plane]
			}
			if len(chSlice) > 0 {
				diagPrintf("[DIAG] decodeVAE input latent channel %d: %s\n", c, ComputeTensorStats(chSlice))
			}
		}
	}

	vae, err := p.openSubmodel("vae_decoder")
	if err != nil {
		return nil, fmt.Errorf("VAE decode failed: %w", err)
	}
	defer func() { _ = vae.Close() }()

	scaleFactor, _, err := p.effectiveVAEScale()
	if err != nil {
		return nil, fmt.Errorf("VAE decode failed: %w", err)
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
		diagPrintf("[DIAG] vae_decoder input [%d] name=%q dims=%s fmt=%s type=%s nElems=%d size=%d sizeWithPad=%d wStride=%d hStride=%d\n",
			a.Index, normalizedTensorName(a), formatDims(a), tensorFmtName(a.Fmt),
			tensorTypeName(a.Type), a.NElems, a.Size, a.SizeWithPad, a.WStride, a.HStride)
	}
	for _, a := range bufs.outputsAttr {
		diagPrintf("[DIAG] vae_decoder output [%d] name=%q dims=%s fmt=%s type=%s nElems=%d size=%d sizeWithPad=%d wStride=%d hStride=%d\n",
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

	if diagnosticsEnabled() {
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
					diagPrintf("[DIAG] vae_decoder raw output channel %d (RGB): %s | oob(<= -1.0)=%d oob(>= 1.0)=%d\n",
						c, st.String(), oobLess, oobGreater)
				}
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
