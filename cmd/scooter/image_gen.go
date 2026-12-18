package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"hash/crc32"
	"image"
	"image/png"
	"io"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"codeberg.org/indievisible/scooter/pkg/rkllm"
	"codeberg.org/indievisible/scooter/pkg/rknn"
)

var (
	sharedCLIPTok     *rknn.Tokenizer
	sharedCLIPTokDir  string
	sharedCLIPTokOnce sync.Mutex
)

func getCLIPTokenizer(modelDir string) (*rknn.Tokenizer, error) {
	sharedCLIPTokOnce.Lock()
	defer sharedCLIPTokOnce.Unlock()

	if sharedCLIPTok != nil && sharedCLIPTokDir == modelDir {
		return sharedCLIPTok, nil
	}
	vocabPath := filepath.Join(modelDir, "tokenizer", "vocab.json")
	mergesPath := filepath.Join(modelDir, "tokenizer", "merges.txt")
	tok, err := rknn.NewTokenizer(vocabPath, mergesPath)
	if err != nil {
		return nil, err
	}
	sharedCLIPTok = tok
	sharedCLIPTokDir = modelDir
	return tok, nil
}

func writePNGTextChunk(w io.Writer, keyword, text string) error {
	dataLen := len(keyword) + 1 + len(text)
	buf := make([]byte, 4+4+dataLen+4)

	binary.BigEndian.PutUint32(buf[0:4], uint32(dataLen))
	copy(buf[4:8], "tEXt")
	copy(buf[8:], keyword)
	buf[8+len(keyword)] = 0
	copy(buf[8+len(keyword)+1:], text)

	crc := crc32.ChecksumIEEE(buf[4 : 8+dataLen])
	binary.BigEndian.PutUint32(buf[8+dataLen:12+dataLen], crc)

	_, err := w.Write(buf)
	return err
}

func encodePNGWithMetadata(w io.Writer, img image.Image, prompt, negativePrompt string, steps int, seed int64, guidanceScale float32) error {
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		return err
	}

	data := buf.Bytes()
	if len(data) < 8 {
		return fmt.Errorf("invalid PNG data: too short")
	}

	signature := []byte{137, 80, 78, 71, 13, 10, 26, 10}
	for i := 0; i < 8; i++ {
		if data[i] != signature[i] {
			return fmt.Errorf("invalid PNG signature")
		}
	}

	if _, err := w.Write(signature); err != nil {
		return err
	}

	pos := 8
	hasWrittenMetadata := false

	writeMetadataChunks := func() error {
		if hasWrittenMetadata {
			return nil
		}
		hasWrittenMetadata = true

		neg := negativePrompt
		if neg == "" {
			neg = "none"
		}

		if err := writePNGTextChunk(w, "prompt", prompt); err != nil {
			return err
		}
		if err := writePNGTextChunk(w, "negative_prompt", neg); err != nil {
			return err
		}
		if err := writePNGTextChunk(w, "negative-prompt", neg); err != nil {
			return err
		}
		if err := writePNGTextChunk(w, "steps", fmt.Sprintf("%d", steps)); err != nil {
			return err
		}
		if err := writePNGTextChunk(w, "guidance", fmt.Sprintf("%f", guidanceScale)); err != nil {
			return err
		}
		if err := writePNGTextChunk(w, "seed", fmt.Sprintf("%d", seed)); err != nil {
			return err
		}

		var sb strings.Builder
		sb.WriteString(prompt)
		sb.WriteString("\n")
		if negativePrompt != "" && !strings.EqualFold(negativePrompt, "none") {
			sb.WriteString(fmt.Sprintf("Negative prompt: %s\n", negativePrompt))
		}
		sb.WriteString(fmt.Sprintf("Steps: %d, Guidance: %.1f, Seed: %d, Size: %dx%d, Model: LCM-SSD-1B",
			steps, guidanceScale, seed, img.Bounds().Dx(), img.Bounds().Dy()))

		if err := writePNGTextChunk(w, "parameters", sb.String()); err != nil {
			return err
		}
		return nil
	}

	for pos < len(data) {
		if pos+8 > len(data) {
			return fmt.Errorf("malformed PNG: truncated chunk header")
		}
		length := binary.BigEndian.Uint32(data[pos : pos+4])
		chunkType := string(data[pos+4 : pos+8])
		chunkSize := int(length) + 12

		if pos+chunkSize > len(data) {
			return fmt.Errorf("malformed PNG: chunk size exceeds data")
		}

		chunkData := data[pos : pos+chunkSize]
		if _, err := w.Write(chunkData); err != nil {
			return err
		}

		if chunkType == "IHDR" {
			if err := writeMetadataChunks(); err != nil {
				return err
			}
		}

		pos += chunkSize
		if chunkType == "IEND" {
			break
		}
	}

	if !hasWrittenMetadata {
		if err := writeMetadataChunks(); err != nil {
			return err
		}
	}

	return nil
}

func readPNGMetadata(r io.Reader) (map[string]string, error) {
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, err
	}
	if len(data) < 8 {
		return nil, fmt.Errorf("too short")
	}
	signature := []byte{137, 80, 78, 71, 13, 10, 26, 10}
	for i := 0; i < 8; i++ {
		if data[i] != signature[i] {
			return nil, fmt.Errorf("invalid signature")
		}
	}

	meta := make(map[string]string)
	pos := 8
	for pos < len(data) {
		if pos+8 > len(data) {
			break
		}
		length := binary.BigEndian.Uint32(data[pos : pos+4])
		chunkType := string(data[pos+4 : pos+8])
		chunkSize := int(length) + 12

		if pos+chunkSize > len(data) {
			break
		}

		if chunkType == "tEXt" {
			d := data[pos+8 : pos+8+int(length)]
			idx := -1
			for i, b := range d {
				if b == 0 {
					idx = i
					break
				}
			}
			if idx != -1 {
				keyword := string(d[:idx])
				text := string(d[idx+1:])
				meta[keyword] = text
			}
		}

		pos += chunkSize
		if chunkType == "IEND" {
			break
		}
	}
	return meta, nil
}

func generateImageFile(ctx context.Context, modelDir, vaeModel, unetModel string, vaeScale float32, prompt, negativePrompt, outputPath string, steps int, seed int64, guidanceScale float32, clipSkip int, img2imgPath string, strength float32, withPosePath string, progressFn func(step, total int)) (string, time.Duration, error) {
	prompt = strings.TrimSpace(prompt)
	if prompt == "" {
		return "", 0, fmt.Errorf("prompt is required")
	}

	if seed == 0 {
		rng := rand.New(rand.NewSource(time.Now().UnixNano()))
		seed = rng.Int63n(1<<31 - 1)
	}

	if strings.TrimSpace(outputPath) == "" {
		outputPath = fmt.Sprintf("scooter_%s.png", time.Now().Format("20060102_150405"))
	} else if strings.ToLower(filepath.Ext(outputPath)) != ".png" {
		outputPath += ".png"
	}

	absOutPath, err := validatePath(outputPath)
	if err != nil {
		return "", 0, err
	}

	if strings.TrimSpace(withPosePath) != "" {
		targetPosePath, err := validatePath(withPosePath)
		if err != nil {
			if info, statErr := os.Stat(withPosePath); statErr == nil && !info.IsDir() {
				if abs, absErr := filepath.Abs(withPosePath); absErr == nil {
					targetPosePath = abs
				} else {
					targetPosePath = withPosePath
				}
			} else {
				return "", 0, err
			}
		}
		posePipe, err := rknn.LoadPosePipeline("yolov8s-pose.rknn")
		if err != nil {
			return "", 0, fmt.Errorf("load pose pipeline for --with-pose %s: %w", targetPosePath, err)
		}
		defer posePipe.Close()

		res, err := posePipe.DetectImageFile(ctx, targetPosePath, 0.25, 0.45)
		if err != nil {
			return "", 0, fmt.Errorf("detect pose in %s: %w", targetPosePath, err)
		}
		if len(res.Detections) == 0 {
			return "", 0, fmt.Errorf("no human pose detected in %s", targetPosePath)
		}
		guidanceFile, err := os.CreateTemp("", "scooter-pose-guidance-*.png")
		if err != nil {
			return "", 0, fmt.Errorf("create temporary pose guidance image: %w", err)
		}
		guidancePath := guidanceFile.Name()
		if err := guidanceFile.Close(); err != nil {
			_ = os.Remove(guidancePath)
			return "", 0, fmt.Errorf("close temporary pose guidance image: %w", err)
		}
		defer os.Remove(guidancePath)
		drawnPath, err := rknn.DrawPoseGuidanceOnImageFile(targetPosePath, res, guidancePath, 0.25)
		if err != nil {
			_ = os.Remove(guidancePath)
			return "", 0, fmt.Errorf("draw pose guidance on image %s: %w", targetPosePath, err)
		}
		img2imgPath = drawnPath
		if strength <= 0 {
			strength = 0.75
		}
	}

	modelDir = rknn.GetRKNNModelPath(modelDir)
	tok, err := getCLIPTokenizer(modelDir)
	if err != nil {
		return "", 0, fmt.Errorf("load CLIP tokenizer from %s: %w", modelDir, err)
	}

	start := time.Now()

	// Release active RKLLM CMA memory before loading UNet/VAE
	rkllm.CloseRKLLMSession()

	pipe, err := rknn.LoadPipelineWithOverrides(modelDir, vaeModel, unetModel, vaeScale, tok, steps)
	if err != nil {
		return "", 0, fmt.Errorf("load RKNN pipeline from %s (vae: %s, unet: %s, scale: %.5f): %w", modelDir, vaeModel, unetModel, vaeScale, err)
	}
	if clipSkip > 0 {
		pipe.ClipSkip = clipSkip
	}
	defer pipe.Close()
	if os.Getenv("RKNN_DEBUG_CONFIG") == "1" || os.Getenv("RKNN_DEBUG_TENSORS") == "1" {
		if err := pipe.DumpEffectiveConfig(); err != nil {
			return "", 0, fmt.Errorf("dump effective RKNN config: %w", err)
		}
	}

	steps = pipe.EffectiveSteps(steps)
	guidanceScale = pipe.EffectiveGuidance(guidanceScale)
	pipe.GuidanceScale = guidanceScale

	neg := strings.TrimSpace(negativePrompt)
	if strings.EqualFold(neg, "none") {
		neg = ""
	} else if neg == "" && pipe.UseCFG {
		neg = DefaultCFGNegativePrompt
	}

	var generatedImg *image.RGBA
	if strings.TrimSpace(img2imgPath) != "" {
		targetImgPath, err := validatePath(img2imgPath)
		if err != nil {
			if info, statErr := os.Stat(img2imgPath); statErr == nil && !info.IsDir() {
				if abs, absErr := filepath.Abs(img2imgPath); absErr == nil {
					targetImgPath = abs
				} else {
					targetImgPath = img2imgPath
				}
			} else {
				return "", 0, err
			}
		}
		f, err := os.Open(targetImgPath)
		if err != nil {
			return "", 0, fmt.Errorf("open img2img source image %s: %w", targetImgPath, err)
		}
		srcImg, _, err := image.Decode(f)
		_ = f.Close()
		if err != nil {
			return "", 0, fmt.Errorf("decode img2img source image %s: %w", targetImgPath, err)
		}
		if strength <= 0 {
			strength = 0.75
		}
		generatedImg, err = pipe.GenerateWithImg2ImgAndNegative(ctx, prompt, neg, srcImg, strength, seed, progressFn)
		if err != nil {
			return "", 0, err
		}
	} else {
		generatedImg, err = pipe.GenerateWithNegative(ctx, prompt, neg, seed, progressFn)
		if err != nil {
			return "", 0, err
		}
	}
	img := generatedImg

	outDir := filepath.Dir(absOutPath)
	if err := os.MkdirAll(outDir, 0755); err != nil {
		return "", 0, fmt.Errorf("create output directory %s: %w", outDir, err)
	}

	tmpFile, err := os.CreateTemp(outDir, "scooter-img-*.png")
	if err != nil {
		return "", 0, fmt.Errorf("create temp image file: %w", err)
	}
	tmpName := tmpFile.Name()
	defer func() {
		_ = tmpFile.Close()
		_ = os.Remove(tmpName)
	}()

	if err := encodePNGWithMetadata(tmpFile, img, prompt, neg, steps, seed, guidanceScale); err != nil {
		return "", 0, fmt.Errorf("encode PNG with metadata: %w", err)
	}
	if err := tmpFile.Close(); err != nil {
		return "", 0, fmt.Errorf("close temp PNG: %w", err)
	}
	if err := os.Rename(tmpName, absOutPath); err != nil {
		return "", 0, fmt.Errorf("save PNG to %s: %w", absOutPath, err)
	}

	elapsed := time.Since(start)
	relOut := absOutPath
	if workingDir != "" {
		if rel, relErr := filepath.Rel(workingDir, absOutPath); relErr == nil {
			relOut = rel
		}
	}
	return fmt.Sprintf("%s (%dx%d, %d steps, guidance %.1f, seed %d)", relOut, img.Bounds().Dx(), img.Bounds().Dy(), steps, guidanceScale, seed), elapsed, nil
}
