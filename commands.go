package main

import (
	"context"
	"time"

	"codeberg.org/indievisible/scooter/pkg/config"
	"codeberg.org/indievisible/scooter/pkg/rkllm"
	"codeberg.org/indievisible/scooter/pkg/rknn"
	tea "github.com/charmbracelet/bubbletea"
)

func compressHistoryCmd(modelName string, history []Message, force bool, generation uint64) tea.Cmd {
	source, retained := planCompression(history, force)
	if len(source) == 0 {
		return func() tea.Msg {
			return SummaryMessage{Retained: retained, Generation: generation}
		}
	}
	return summarizeCmd(modelName, source, retained, generation)
}

func summarizeCmd(modelName string, messages, retained []Message, generation uint64) tea.Cmd {
	return func() tea.Msg {
		_, cancel := context.WithTimeout(context.Background(), 60*time.Minute)
		defer cancel()

		summaryText, err := rkllm.RunRKLLMSummary(modelName, messages)
		if err != nil {
			return SummaryMessage{Err: err, Generation: generation}
		}
		return SummaryMessage{
			Summary:    truncateToTokenBudget(summaryText, config.GetSummaryReserveTokens()),
			Retained:   retained,
			Generation: generation,
		}
	}
}

func listModelsCmd() tea.Cmd {
	return func() tea.Msg {
		models := rkllm.ListRKLLMModels()
		return ModelsMessage{Models: models}
	}
}

func listRKNNModelsCmd() tea.Cmd {
	return func() tea.Msg {
		models := rknn.ListRKNNModels()
		return RKNNModelsMessage{Models: models}
	}
}

func listRKNNVisionModelsCmd() tea.Cmd {
	return func() tea.Msg {
		models := rknn.ListRKNNVisionModels()
		return RKNNVisionModelsMessage{Models: models}
	}
}

func listToolsetsCmd() tea.Cmd {
	return func() tea.Msg {
		toolsets := listToolsetsNames()
		return ToolsetsMessage{Toolsets: toolsets}
	}
}

func statusCmd(modelName string) tea.Cmd {
	return func() tea.Msg {
		llmStatus := rkllm.CheckRKLLMStatus(modelName)
		rknnStatus := rknn.CheckRKNNStatus(getActiveRKNNModel())
		return StatusMessage{Status: llmStatus + "\n" + rknnStatus}
	}
}

func imagineCmd(prompt, negativePrompt, outputPath string, steps int, seed int64, guidanceScale float32) tea.Cmd {
	return func() tea.Msg {
		summary, elapsed, err := generateImageFile(prompt, negativePrompt, outputPath, steps, seed, guidanceScale)
		return ImageGeneratedMessage{
			Summary:  summary,
			Duration: elapsed,
			Err:      err,
		}
	}
}

func describeImageCmd(imagePath, modelName string) tea.Cmd {
	return func() tea.Msg {
		summary, elapsed, err := describeImageFile(imagePath, modelName)
		return ImageDescribedMessage{
			Summary:  summary,
			Duration: elapsed,
			Err:      err,
		}
	}
}
