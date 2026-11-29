package main

import (
	"sync"

	"codeberg.org/indievisible/scooter/pkg/config"
	"codeberg.org/indievisible/scooter/pkg/rknn"
)

type Config = config.Config


var (
	activeRKNNModelMu       sync.RWMutex
	activeRKNNModel         string
	activeRKNNVisionModelMu sync.RWMutex
	activeRKNNVisionModel   string
)

func getActiveRKNNModel() string {
	activeRKNNModelMu.RLock()
	defer activeRKNNModelMu.RUnlock()
	if activeRKNNModel != "" {
		return activeRKNNModel
	}
	return config.GetConfiguredRKNNModel()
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
	return config.GetConfiguredRKNNVisionModel()
}

func setActiveRKNNVisionModel(m string) {
	activeRKNNVisionModelMu.Lock()
	defer activeRKNNVisionModelMu.Unlock()
	activeRKNNVisionModel = m
}
