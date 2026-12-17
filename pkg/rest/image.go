package rest

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image/png"
	"math/rand"
	"net/http"
	"path/filepath"
	"time"

	"codeberg.org/indievisible/scooter/pkg/rkllm"
	"codeberg.org/indievisible/scooter/pkg/rknn"
)

type ImageGenerationRequest struct {
	Prompt         string  `json:"prompt"`
	N              int     `json:"n"`
	Size           string  `json:"size"`
	ResponseFormat string  `json:"response_format"` // b64_json or url
	Model          string  `json:"model"`
	Steps          int     `json:"steps"`
	Seed           int64   `json:"seed"`
	GuidanceScale  float32 `json:"guidance_scale"`
}

type ImageObject struct {
	URL     string `json:"url,omitempty"`
	B64JSON string `json:"b64_json,omitempty"`
}

type ImageGenerationResponse struct {
	Created int64         `json:"created"`
	Data    []ImageObject `json:"data"`
}

func HandleImageGenerations(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	var req ImageGenerationRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, fmt.Sprintf("Bad request: %v", err), http.StatusBadRequest)
		return
	}

	prompt := req.Prompt
	if prompt == "" {
		http.Error(w, "Prompt is required", http.StatusBadRequest)
		return
	}

	modelDir := req.Model
	if modelDir == "" {
		modelDir = "lcm-ssd-1b-rknn"
	}
	modelDir = rknn.GetRKNNModelPath(modelDir)

	vocabPath := filepath.Join(modelDir, "tokenizer", "vocab.json")
	mergesPath := filepath.Join(modelDir, "tokenizer", "merges.txt")
	tok, err := rknn.NewTokenizer(vocabPath, mergesPath)
	if err != nil {
		http.Error(w, fmt.Sprintf("Failed to load tokenizer: %v", err), http.StatusInternalServerError)
		return
	}

	steps := req.Steps
	if steps <= 0 {
		steps = 8
	}

	seed := req.Seed
	if seed == 0 {
		rng := rand.New(rand.NewSource(time.Now().UnixNano()))
		seed = rng.Int63n(1<<31 - 1)
	}

	// Release RKLLM CMA memory before loading pipeline
	rkllm.CloseRKLLMSession()

	pipe, err := rknn.LoadPipelineWithOverrides(modelDir, "", "", 0, tok, steps)
	if err != nil {
		http.Error(w, fmt.Sprintf("Failed to load RKNN pipeline: %v", err), http.StatusInternalServerError)
		return
	}
	defer pipe.Close()

	if req.GuidanceScale > 0 {
		pipe.GuidanceScale = req.GuidanceScale
	}

	generatedImg, err := pipe.GenerateWithNegative(r.Context(), prompt, "", seed, nil)
	if err != nil {
		http.Error(w, fmt.Sprintf("Image generation failed: %v", err), http.StatusInternalServerError)
		return
	}

	var buf bytes.Buffer
	if err := png.Encode(&buf, generatedImg); err != nil {
		http.Error(w, fmt.Sprintf("PNG encoding failed: %v", err), http.StatusInternalServerError)
		return
	}

	b64Data := base64.StdEncoding.EncodeToString(buf.Bytes())

	resp := ImageGenerationResponse{
		Created: time.Now().Unix(),
		Data: []ImageObject{
			{
				B64JSON: b64Data,
			},
		},
	}

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(resp)
}
