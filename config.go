package main

import (
	"os"
	"strings"
	"sync"

	"codeberg.org/indievisible/scooter/pkg/config"
	"codeberg.org/indievisible/scooter/pkg/rknn"
)

type Config = config.Config

var (
	defaultConfig           = config.DefaultConfig
	activeRKNNModelMu       sync.RWMutex
	activeRKNNModel         string
	activeRKNNVisionModelMu sync.RWMutex
	activeRKNNVisionModel   string
)

func loadConfig() Config {
	return config.LoadConfig()
}

func reloadConfig() Config {
	return config.ReloadConfig()
}

func saveConfig(cfg Config) error {
	return config.SaveConfig(cfg)
}

func getDefaultContextTokens() int {
	return config.GetDefaultContextTokens()
}

func getMinContextTokens() int {
	return config.GetMinContextTokens()
}

func getMaxContextTokens() int {
	return config.GetMaxContextTokens()
}

func getContextSafetyTokens() int {
	return config.GetContextSafetyTokens()
}

func getSummaryReserveTokens() int {
	return config.GetSummaryReserveTokens()
}

func getHydrationTokenLimit() int {
	return config.GetHydrationTokenLimit()
}

func getMaxGrepFileSize() int64 {
	return config.GetMaxGrepFileSize()
}

func getMaxShellOutputSize() int {
	return config.GetMaxShellOutputSize()
}

func getGoogleAPIKey() string {
	return config.GetGoogleAPIKey()
}

func getGoogleGenAIModel() string {
	return config.GetGoogleGenAIModel()
}

func init() {
}

func getActiveRKNNModel() string {
	activeRKNNModelMu.RLock()
	defer activeRKNNModelMu.RUnlock()
	if activeRKNNModel != "" {
		return activeRKNNModel
	}
	return config.GetActiveRKNNModel()
}

func setActiveRKNNModel(m string) {
	activeRKNNModelMu.Lock()
	defer activeRKNNModelMu.Unlock()
	activeRKNNModel = m
}

func getActiveRKNNModelPath() string {
	return rknn.GetRKNNModelPath(getActiveRKNNModel())
}

func getActiveRKNNVisionModel() string {
	activeRKNNVisionModelMu.RLock()
	defer activeRKNNVisionModelMu.RUnlock()
	if activeRKNNVisionModel != "" {
		return activeRKNNVisionModel
	}
	return config.GetActiveRKNNVisionModel()
}

func setActiveRKNNVisionModel(m string) {
	activeRKNNVisionModelMu.Lock()
	defer activeRKNNVisionModelMu.Unlock()
	activeRKNNVisionModel = m
}

func getActiveRKNNVisionModelPath() string {
	return rknn.GetRKNNVisionModelPath(getActiveRKNNVisionModel())
}

func getRKNNModelsDir() string {
	return config.GetRKNNModelsDir()
}

func syncRKNNEnv() {
	if os.Getenv("RKNN_LIB") == "" {
		if lib := strings.TrimSpace(config.GetRKNNLib()); lib != "" {
			_ = os.Setenv("RKNN_LIB", lib)
		}
	}
}
