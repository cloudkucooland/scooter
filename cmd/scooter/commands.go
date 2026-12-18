package main

import (
	"context"
	"time"

	tea "charm.land/bubbletea/v2"
	"codeberg.org/indievisible/scooter/pkg/config"
	"codeberg.org/indievisible/scooter/pkg/rkllm"
	"codeberg.org/indievisible/scooter/pkg/rknn"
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

func listToolsetsCmd() tea.Cmd {
	return func() tea.Msg {
		toolsets := listToolsetsNames()
		return ToolsetsMessage{Toolsets: toolsets}
	}
}

func statusCmd(modelName, imagegenmodel, visionmodel string) tea.Cmd {
	return func() tea.Msg {
		llmStatus := rkllm.CheckRKLLMStatus(modelName)
		rknnStatus := rknn.CheckRKNNStatus(imagegenmodel)
		visionStatus := rknn.CheckRKNNVisionStatus(visionmodel)
		return StatusMessage{Status: llmStatus + "\n" + rknnStatus + "\n" + visionStatus}
	}
}

func imagineCmd(prompt, negativePrompt, outputPath, modelDir, vaeModel, unetModel string, vaeScale float32, steps int, seed int64, guidanceScale float32, withPosePath string) tea.Cmd {
	return func() tea.Msg {
		summary, elapsed, err := generateImageFile(context.Background(), modelDir, vaeModel, unetModel, vaeScale, prompt, negativePrompt, outputPath, steps, seed, guidanceScale, 0, "", 0, withPosePath, nil)
		return ImageGeneratedMessage{
			Summary:  summary,
			Duration: elapsed,
			Err:      err,
		}
	}
}

func describeImageCmd(imagePath, modelName string) tea.Cmd {
	return func() tea.Msg {
		summary, elapsed, err := describeImageFile(context.Background(), imagePath, modelName)
		return ImageDescribedMessage{
			Summary:  summary,
			Duration: elapsed,
			Err:      err,
		}
	}
}
