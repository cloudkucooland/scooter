package main

import (
	"bytes"
	"image"
	"testing"
)

func TestPNGMetadataEmbedding(t *testing.T) {
	// Create a small test image (10x10 RGBA)
	img := image.NewRGBA(image.Rect(0, 0, 10, 10))

	prompt := "a red scooter on a sunny beach"
	negativePrompt := "blurry, low quality"
	steps := 4
	seed := int64(123456)
	guidanceScale := float32(1.5)

	var buf bytes.Buffer
	err := encodePNGWithMetadata(&buf, img, prompt, negativePrompt, steps, seed, guidanceScale)
	if err != nil {
		t.Fatalf("encodePNGWithMetadata failed: %v", err)
	}

	meta, err := readPNGMetadata(&buf)
	if err != nil {
		t.Fatalf("readPNGMetadata failed: %v", err)
	}

	if meta["prompt"] != prompt {
		t.Errorf("expected prompt %q, got %q", prompt, meta["prompt"])
	}
	if meta["negative_prompt"] != negativePrompt {
		t.Errorf("expected negative_prompt %q, got %q", negativePrompt, meta["negative_prompt"])
	}
	if meta["negative-prompt"] != negativePrompt {
		t.Errorf("expected negative-prompt %q, got %q", negativePrompt, meta["negative-prompt"])
	}
	if meta["steps"] != "4" {
		t.Errorf("expected steps \"4\", got %q", meta["steps"])
	}
	if meta["seed"] != "123456" {
		t.Errorf("expected seed \"123456\", got %q", meta["seed"])
	}
	if meta["parameters"] == "" {
		t.Error("expected non-empty parameters chunk")
	}
}

func TestPNGMetadataEmbeddingDefaultNegative(t *testing.T) {
	img := image.NewRGBA(image.Rect(0, 0, 10, 10))
	prompt := "a blue scooter"
	var buf bytes.Buffer
	err := encodePNGWithMetadata(&buf, img, prompt, "", 4, 42, 2.0)
	if err != nil {
		t.Fatalf("encodePNGWithMetadata failed: %v", err)
	}

	meta, err := readPNGMetadata(&buf)
	if err != nil {
		t.Fatalf("readPNGMetadata failed: %v", err)
	}

	if meta["negative_prompt"] != "none" {
		t.Errorf("expected negative_prompt \"none\" for empty input, got %q", meta["negative_prompt"])
	}
}
