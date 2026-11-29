package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"codeberg.org/indievisible/scooter/pkg/config"
)

func TestConfigDefaults(t *testing.T) {
	orig := os.Getenv("SCOOTER_CONFIG_FILE")
	defer func() {
		os.Setenv("SCOOTER_CONFIG_FILE", orig)
		config.ReloadConfig()
	}()
	os.Setenv("SCOOTER_CONFIG_FILE", "/nonexistent/path/config.json")
	config.ReloadConfig()

	cfg := config.LoadConfig()
	if cfg.DefaultContextTokens != 4096 {
		t.Fatalf("expected DefaultContextTokens 4096, got %d", cfg.DefaultContextTokens)
	}
	if cfg.DefaultModel != "qwen3-4b" {
		t.Fatalf("expected DefaultModel 'qwen3-4b', got %q", cfg.DefaultModel)
	}
	if cfg.DefaultRKNNModel != "lcm-ssd-1b-rknn" {
		t.Fatalf("expected DefaultRKNNModel 'lcm-ssd-1b-rknn', got %q", cfg.DefaultRKNNModel)
	}
}

func TestConfigCustomFile(t *testing.T) {
	tmpDir := t.TempDir()
	configFile := filepath.Join(tmpDir, "config.json")

	customCfg := config.Config{
		DefaultContextTokens: 8192,
		DefaultModel:         "deepseek-8k",
		MaxGrepFileSize:      1024,
	}
	data, _ := json.Marshal(customCfg)
	if err := os.WriteFile(configFile, data, 0644); err != nil {
		t.Fatal(err)
	}

	orig := os.Getenv("SCOOTER_CONFIG_FILE")
	defer func() {
		os.Setenv("SCOOTER_CONFIG_FILE", orig)
		config.ReloadConfig()
	}()
	os.Setenv("SCOOTER_CONFIG_FILE", configFile)
	config.ReloadConfig()

	cfg := config.LoadConfig()
	if cfg.DefaultContextTokens != 8192 {
		t.Fatalf("expected DefaultContextTokens 8192, got %d", cfg.DefaultContextTokens)
	}
	if cfg.DefaultModel != "deepseek-8k" {
		t.Fatalf("expected DefaultModel 'deepseek-8k', got %q", cfg.DefaultModel)
	}
	if cfg.MaxGrepFileSize != 1024 {
		t.Fatalf("expected MaxGrepFileSize 1024, got %d", cfg.MaxGrepFileSize)
	}
}
