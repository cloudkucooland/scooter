package rknn

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"
)

type sdxlTextDiagnostic struct {
	Role                           string      `json:"role"`
	Prompt                         string      `json:"prompt"`
	TokenIDs1                      []int32     `json:"text_encoder_token_ids"`
	TokenIDs2                      []int32     `json:"text_encoder_2_token_ids"`
	UseCFG                         bool        `json:"use_cfg"`
	NegativePromptUsedByGeneration bool        `json:"negative_prompt_used_by_generation"`
	Clip1Scale                     string      `json:"clip1_scale"`
	Clip1MaxAbs                    string      `json:"clip1_max_abs"`
	Clip1HiddenStats               TensorStats `json:"clip1_hidden_stats"`
	Clip2HiddenStats               TensorStats `json:"clip2_hidden_stats"`
	PooledEmbeddingStats           TensorStats `json:"pooled_embedding_stats"`
	ConditioningEmbeddingStats     TensorStats `json:"conditioning_embedding_stats"`
	ConditioningCLIP1Stats         TensorStats `json:"conditioning_clip1_stats"`
	ConditioningCLIP2Stats         TensorStats `json:"conditioning_clip2_stats"`
}

// Run with SDXL_MODEL_DIR and RKNN_TEXT_DIAG_OUT_DIR set to capture the real
// tokenizer and text-encoder tensors from an SDXL RKNN model.
func TestSDXLTextConditioningDiagnostics(t *testing.T) {
	modelDir := os.Getenv("SDXL_MODEL_DIR")
	if modelDir == "" {
		t.Skip("set SDXL_MODEL_DIR to run SDXL text-conditioning diagnostics on RKNN")
	}
	outDir := os.Getenv("RKNN_TEXT_DIAG_OUT_DIR")
	if outDir == "" {
		t.Skip("set RKNN_TEXT_DIAG_OUT_DIR to persist tokenizer and CLIP diagnostic tensors")
	}

	prompt := os.Getenv("SDXL_DIAG_PROMPT")
	if prompt == "" {
		prompt = "a brass pocket watch with exposed gears on an old oak table sharp focus, natural window light, macro photography"
	}
	negativePrompt := os.Getenv("SDXL_DIAG_NEGATIVE")
	if negativePrompt == "" {
		negativePrompt = "illustration, people, human"
	}

	tok, err := NewTokenizer(
		filepath.Join(modelDir, "tokenizer", "vocab.json"),
		filepath.Join(modelDir, "tokenizer", "merges.txt"),
	)
	if err != nil {
		t.Fatalf("NewTokenizer: %v", err)
	}
	pipe, err := LoadPipeline(modelDir, tok, 1)
	if err != nil {
		t.Fatalf("LoadPipeline: %v", err)
	}
	defer pipe.Close()

	cases := []struct {
		name string
		text string
	}{
		{name: "positive", text: prompt},
		{name: "negative", text: negativePrompt},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ids1, ids2 := tok.EncodeDual(tc.text)
			if err := validateDualTokenIDs(ids1, ids2); err != nil {
				t.Fatalf("invalid dual tokenization: %v", err)
			}

			encoded, err := pipe.encodeDualTextDetailed(context.Background(), ids1, ids2)
			if err != nil {
				t.Fatalf("encodeDualTextDetailed: %v", err)
			}

			caseDir := filepath.Join(outDir, tc.name)
			if err := os.MkdirAll(caseDir, 0o755); err != nil {
				t.Fatalf("create diagnostic directory: %v", err)
			}
			diagnostic := sdxlTextDiagnostic{
				Role:                           tc.name,
				Prompt:                         tc.text,
				TokenIDs1:                      ids1,
				TokenIDs2:                      ids2,
				UseCFG:                         pipe.UseCFG,
				NegativePromptUsedByGeneration: pipe.UseCFG,
				Clip1Scale:                     os.Getenv("RKNN_CLIP1_SCALE"),
				Clip1MaxAbs:                    os.Getenv("RKNN_CLIP1_MAX_ABS"),
				Clip1HiddenStats:               ComputeTensorStats(encoded.hidden1),
				Clip2HiddenStats:               ComputeTensorStats(encoded.hidden2),
				PooledEmbeddingStats:           ComputeTensorStats(encoded.pooledEmbeds),
				ConditioningEmbeddingStats:     ComputeTensorStats(encoded.promptEmbeds),
			}
			if err := validateSDXLTextEncoding(encoded); err != nil {
				t.Fatal(err)
			}
			conditioned1, conditioned2, err := splitSDXLTextEmbeddings(encoded.promptEmbeds)
			if err != nil {
				t.Fatalf("split conditioning embeddings: %v", err)
			}
			diagnostic.ConditioningCLIP1Stats = ComputeTensorStats(conditioned1)
			diagnostic.ConditioningCLIP2Stats = ComputeTensorStats(conditioned2)

			tensors := map[string][]float32{
				"clip1_penultimate_hidden.bin": encoded.hidden1,
				"clip2_penultimate_hidden.bin": encoded.hidden2,
				"pooled_embeds.bin":            encoded.pooledEmbeds,
				"conditioning_embeds.bin":      encoded.promptEmbeds,
				"conditioning_clip1.bin":       conditioned1,
				"conditioning_clip2.bin":       conditioned2,
			}
			for name, values := range tensors {
				if err := SaveFloat32Bin(filepath.Join(caseDir, name), values); err != nil {
					t.Fatalf("save %s: %v", name, err)
				}
			}
			report, err := json.MarshalIndent(diagnostic, "", "  ")
			if err != nil {
				t.Fatalf("marshal diagnostic report: %v", err)
			}
			if err := os.WriteFile(filepath.Join(caseDir, "tokenizer_and_stats.json"), append(report, '\n'), 0o644); err != nil {
				t.Fatalf("save diagnostic report: %v", err)
			}

			t.Logf("CLIP1 hidden: %s", diagnostic.Clip1HiddenStats)
			t.Logf("CLIP2 hidden: %s", diagnostic.Clip2HiddenStats)
			t.Logf("pooled: %s", diagnostic.PooledEmbeddingStats)
			t.Logf("conditioning: %s", diagnostic.ConditioningEmbeddingStats)
			t.Logf("conditioning CLIP1: %s", diagnostic.ConditioningCLIP1Stats)
			t.Logf("conditioning CLIP2: %s", diagnostic.ConditioningCLIP2Stats)
			t.Logf("saved tokenizer and tensors to %s", caseDir)
		})
	}
}

func TestValidateDualTokenIDs(t *testing.T) {
	ids1 := make([]int32, clipMaxLength)
	ids2 := make([]int32, clipMaxLength)
	for i := range ids1 {
		ids1[i] = clipEOSID
	}
	ids1[0], ids1[1], ids1[2] = clipBOSID, 42, clipEOSID
	ids2[0], ids2[1], ids2[2] = clipBOSID, 42, clipEOSID
	for i := 3; i < len(ids2); i++ {
		ids2[i] = 0
	}
	if err := validateDualTokenIDs(ids1, ids2); err != nil {
		t.Fatalf("valid IDs rejected: %v", err)
	}

	ids1[2], ids2[2] = 256, 0
	ids1[3], ids2[3] = clipEOSID, clipEOSID
	for i := 4; i < clipMaxLength; i++ {
		ids1[i], ids2[i] = clipEOSID, 0
	}
	if err := validateDualTokenIDs(ids1, ids2); err != nil {
		t.Fatalf("valid encoder-specific exclamation token rejected: %v", err)
	}

	bad := append([]int32(nil), ids2...)
	bad[5] = clipEOSID
	if err := validateDualTokenIDs(ids1, bad); err == nil {
		t.Fatal("expected invalid padding to be rejected")
	}
}

func validateDualTokenIDs(ids1, ids2 []int32) error {
	if len(ids1) != clipMaxLength || len(ids2) != clipMaxLength {
		return fmt.Errorf("token lengths are %d and %d, want %d", len(ids1), len(ids2), clipMaxLength)
	}
	if ids1[0] != clipBOSID || ids2[0] != clipBOSID {
		return fmt.Errorf("BOS IDs are %d and %d, want %d", ids1[0], ids2[0], clipBOSID)
	}

	eos := -1
	for i := 1; i < clipMaxLength; i++ {
		if ids1[i] == clipEOSID && ids2[i] == clipEOSID {
			eos = i
			break
		}
	}
	if eos < 0 {
		return fmt.Errorf("no aligned EOS token found")
	}
	for i := 1; i < eos; i++ {
		if ids1[i] != ids2[i] && !(ids1[i] == 256 && ids2[i] == 0) {
			return fmt.Errorf("token IDs differ before EOS at position %d: %d != %d", i, ids1[i], ids2[i])
		}
	}
	for i := eos + 1; i < clipMaxLength; i++ {
		if ids1[i] != clipEOSID || ids2[i] != 0 {
			return fmt.Errorf("unexpected padding at position %d: ids1=%d ids2=%d", i, ids1[i], ids2[i])
		}
	}
	return nil
}

func validateSDXLTextEncoding(encoded sdxlTextEncoding) error {
	expected := map[string]struct {
		values []float32
		count  int
	}{
		"CLIP1 hidden":            {encoded.hidden1, clipMaxLength * 768},
		"CLIP2 hidden":            {encoded.hidden2, clipMaxLength * 1280},
		"pooled embeddings":       {encoded.pooledEmbeds, 1280},
		"conditioning embeddings": {encoded.promptEmbeds, clipMaxLength * 2048},
	}
	for name, item := range expected {
		if len(item.values) != item.count {
			return fmt.Errorf("%s has %d values, want %d", name, len(item.values), item.count)
		}
		for i, value := range item.values {
			if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
				return fmt.Errorf("%s has non-finite value at %d: %v", name, i, value)
			}
		}
	}
	return nil
}
