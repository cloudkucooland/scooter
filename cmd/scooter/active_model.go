package main

import (
	"codeberg.org/indievisible/scooter/pkg/config"
	"codeberg.org/indievisible/scooter/pkg/rknn"
)

type Config = config.Config

var (
	activeRKNNModel       string
	activeRKNNVisionModel string
)

func getActiveRKNNModel() string {
	if activeRKNNModel != "" {
		return activeRKNNModel
	}
	return config.GetConfiguredRKNNModel()
}

func setActiveRKNNModel(m string) {
	activeRKNNModel = m
}

func getActiveRKNNModelPath() string {
	return rknn.GetRKNNModelPath(getActiveRKNNModel())
}

func getActiveRKNNVisionModel() string {
	if activeRKNNVisionModel != "" {
		return activeRKNNVisionModel
	}
	return config.GetConfiguredRKNNVisionModel()
}

func setActiveRKNNVisionModel(m string) {
	activeRKNNVisionModel = m
}
