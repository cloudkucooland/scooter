package config

import (
	"os"
	"testing"
)

func TestConfigPrecedenceAndGetters(t *testing.T) {
	// Test environment variable overrides
	t.Setenv("RKNN_LIB", "/custom/path/librknnrt.so")
	t.Setenv("RKLLM_LIB", "/custom/path/librkllmrt.so")
	t.Setenv("SCOOTER_DB_PATH", "/custom/path/knowledge.sqlite")
	t.Setenv("RKLLM_CACHE_ENABLED", "false")

	ReloadConfig()

	if lib := GetRKNNLib(); lib != "/custom/path/librknnrt.so" {
		t.Errorf("Expected RKNNLib to be /custom/path/librknnrt.so, got %s", lib)
	}

	if lib := GetRKLLMLib(); lib != "/custom/path/librkllmrt.so" {
		t.Errorf("Expected RKLLMLib to be /custom/path/librkllmrt.so, got %s", lib)
	}

	if db := GetDBPath(); db != "/custom/path/knowledge.sqlite" {
		t.Errorf("Expected DBPath to be /custom/path/knowledge.sqlite, got %s", db)
	}

	if enabled := GetRKLLMCacheEnabled(); enabled != false {
		t.Errorf("Expected RKLLMCacheEnabled to be false, got %v", enabled)
	}

	t.Setenv("RKLLM_ENABLE_THINKING", "true")
	ReloadConfig()
	if enabled := GetRKLLMEnableThinking(); enabled != true {
		t.Errorf("Expected RKLLMEnableThinking to be true, got %v", enabled)
	}
}

func TestDefaultConfigValues(t *testing.T) {
	// Clear env vars
	os.Unsetenv("RKNN_LIB")
	os.Unsetenv("RKLLM_LIB")
	os.Unsetenv("SCOOTER_DB_PATH")
	os.Unsetenv("RKLLM_CACHE_ENABLED")

	ReloadConfig()

	if lib := GetRKNNLib(); lib != DefaultConfig.RKNNLib {
		t.Errorf("Expected default RKNNLib %s, got %s", DefaultConfig.RKNNLib, lib)
	}

	if lib := GetRKLLMLib(); lib != DefaultConfig.RKLLMLib {
		t.Errorf("Expected default RKLLMLib %s, got %s", DefaultConfig.RKLLMLib, lib)
	}
}
