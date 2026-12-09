package rknn

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestSDXLVAELatentCorpus(t *testing.T) {
	modelDir := os.Getenv("SDXL_MODEL_DIR")
	corpusDir := os.Getenv("SDXL_VAE_CORPUS_DIR")
	if modelDir == "" || corpusDir == "" {
		t.Skip("set SDXL_MODEL_DIR and SDXL_VAE_CORPUS_DIR to capture a fixed SDXL latent corpus")
	}

	tok, err := NewTokenizer(
		filepath.Join(modelDir, "tokenizer", "vocab.json"),
		filepath.Join(modelDir, "tokenizer", "merges.txt"),
	)
	if err != nil {
		t.Fatalf("NewTokenizer: %v", err)
	}

	pipe, err := LoadPipeline(modelDir, tok, 4)
	if err != nil {
		t.Fatalf("LoadPipeline: %v", err)
	}
	defer pipe.Close()

	cases := []struct {
		name   string
		prompt string
		seed   int64
	}{
		{
			name:   "portrait-seed-101",
			prompt: "a detailed natural-light portrait of an elderly fisherman, realistic skin texture",
			seed:   101,
		},
		{
			name:   "landscape-seed-202",
			prompt: "a cinematic mountain landscape at sunrise, mist, fine tree and rock detail",
			seed:   202,
		},
		{
			name:   "still-life-seed-303",
			prompt: "a colorful still life of flowers, fruit, and patterned fabric, intricate textures",
			seed:   303,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			caseDir := filepath.Join(corpusDir, tc.name)
			if _, err := pipe.GenerateWithDiagnostics(context.Background(), tc.prompt, tc.seed, caseDir); err != nil {
				t.Fatalf("GenerateWithDiagnostics(seed=%d): %v", tc.seed, err)
			}

			latentPath := filepath.Join(caseDir, "latents_final.bin")
			info, err := os.Stat(latentPath)
			if err != nil {
				t.Fatalf("expected final latent at %s: %v", latentPath, err)
			}
			expectedBytes := int64(4 * (pipe.Height / 8) * (pipe.Width / 8) * 4)
			if info.Size() != expectedBytes {
				t.Fatalf("final latent size %d bytes; want %d (%dx%d SDXL latent)", info.Size(), expectedBytes, pipe.Height/8, pipe.Width/8)
			}
			if _, err := os.Stat(filepath.Join(caseDir, "vae_raw_out.bin")); err != nil {
				t.Fatalf("expected raw RKNN VAE output in %s: %v", caseDir, err)
			}

			validateFloat32Bin := func(path string, wantElems int) {
				t.Helper()
				data, err := os.ReadFile(path)
				if err != nil {
					t.Fatalf("read float32 output %s: %v", path, err)
				}
				if len(data) != wantElems*4 {
					t.Fatalf("%s size = %d bytes, want %d bytes (%d float32 elements)",
						path, len(data), wantElems*4, wantElems)
				}
				nanCount, infCount := 0, 0
				for i := 0; i < wantElems; i++ {
					v := math.Float32frombits(binary.LittleEndian.Uint32(data[i*4 : i*4+4]))
					if math.IsNaN(float64(v)) {
						nanCount++
					}
					if math.IsInf(float64(v), 0) {
						infCount++
					}
				}
				if nanCount != 0 || infCount != 0 {
					t.Fatalf("%s contains non-finite values: nan=%d inf=%d", path, nanCount, infCount)
				}
			}

			validateFloat32Bin(latentPath, 4*(pipe.Height/8)*(pipe.Width/8))
			validateFloat32Bin(
				filepath.Join(caseDir, "vae_raw_out.bin"),
				3*pipe.Height*pipe.Width,
			)
			metadata := struct {
				Prompt           string  `json:"prompt"`
				Seed             int64   `json:"seed"`
				ModelDir         string  `json:"model_dir"`
				ScaleFactor      float32 `json:"vae_scale_factor"`
				Steps            int     `json:"steps"`
				Width            int     `json:"width"`
				Height           int     `json:"height"`
				RKNNOutputLayout string  `json:"rknn_output_layout"`
			}{
				Prompt:      tc.prompt,
				Seed:        tc.seed,
				ModelDir:    modelDir,
				ScaleFactor: pipe.VAEScale,
				Steps:       pipe.Sched.Steps,
				Width:       pipe.Width,
				Height:      pipe.Height,
			}
			if pipe.VAEIsNHWC {
				metadata.RKNNOutputLayout = "nhwc"
			} else {
				metadata.RKNNOutputLayout = "nchw"
			}
			metadataBytes, err := json.MarshalIndent(metadata, "", "  ")
			if err != nil {
				t.Fatalf("marshal corpus metadata: %v", err)
			}
			metadataPath := filepath.Join(caseDir, "case.json")
			if err := os.WriteFile(metadataPath, append(metadataBytes, '\n'), 0o644); err != nil {
				t.Fatalf("write corpus metadata %s: %v", metadataPath, err)
			}
			t.Logf("captured seed=%d latent=%s", tc.seed, latentPath)
		})
	}
}
