package main

import (
	"context"
	"fmt"
	"reflect"
	"strings"

	"charm.land/bubbles/v2/textarea"
	"charm.land/bubbles/v2/viewport"
	"charm.land/lipgloss/v2"
	"codeberg.org/indievisible/scooter/pkg/config"
	"codeberg.org/indievisible/scooter/pkg/rkllm"
)

var (
	titleStyle = lipgloss.NewStyle().
			Foreground(lipgloss.Color("205")).
			Bold(true)
	statusBarStyle = lipgloss.NewStyle().
			Foreground(lipgloss.LightDark(true)(lipgloss.Color("#343433"), lipgloss.Color("#C7C6C5"))).
			Background(lipgloss.LightDark(true)(lipgloss.Color("#D9DCCF"), lipgloss.Color("#353533")))
)

type model struct {
	viewport            viewport.Model
	textarea            textarea.Model
	modelName           string
	rknnModel           string
	visionModel         string
	contextLen          int
	chatHistory         []Message
	isStreaming         bool
	streamCancel        context.CancelFunc
	currentBuffer       *strings.Builder
	streamChan          chan StreamMessage
	pendingTools        []ToolCall
	confirmingTool      *ToolCall
	markdownWidth       int
	markdownCache       map[string]string
	streamRenderPending bool
	isProcessingTool    bool
	isGeneratingImage   bool
	imageProgressText   string
	toolRounds          int
	toolCallCount       int
	seenToolCalls       map[string]bool
	historyGeneration   uint64
	activeCollection    string
	termWidth           int
	termHeight          int
	popupIndex          int
}

type streamRenderTick struct{}

type markdownRenderedMsg struct {
	width    int
	rendered map[string]string
}

func (m *model) saveMessage(msg Message) {
	if err := saveMessageObject(msg); err != nil {
		errorMessage := Message{
			Role:    "system",
			Content: fmt.Sprintf("Cache error: could not save %s message: %v", msg.Role, err),
		}
		m.chatHistory = append(m.chatHistory, errorMessage)
		if len(m.chatHistory) >= 2 && reflect.DeepEqual(m.chatHistory[len(m.chatHistory)-2], msg) {
			last := len(m.chatHistory) - 1
			m.chatHistory[last-1], m.chatHistory[last] = m.chatHistory[last], m.chatHistory[last-1]
		}
	}
}

func initialModel() model {
	ta := textarea.New()
	ta.Placeholder = PlaceholderText
	ta.Focus()
	ta.SetHeight(3)

	vp := viewport.New(viewport.WithWidth(80), viewport.WithHeight(0))

	chatHist := loadHistoryObjects()

	if len(chatHist) == 0 {
		if hydration := loadHydrationContext(); hydration != nil {
			chatHist = append(chatHist, *hydration)
			saveMessageObject(*hydration)
		}
	}

	modelName := rkllm.GetDefaultModelName()
	initialCtx := detectContextLength(modelName)
	setActiveContextLimit(initialCtx)

	m := model{
		textarea:         ta,
		viewport:         vp,
		modelName:        modelName,
		rknnModel:        config.GetConfiguredRKNNModel(),
		visionModel:      config.GetConfiguredRKNNVisionModel(),
		contextLen:       initialCtx,
		chatHistory:      chatHist,
		currentBuffer:    &strings.Builder{},
		activeCollection: config.GetConfiguredCollection(),
	}

	return m
}

func calculateCurrentTokens(history []Message, currentBuffer *strings.Builder) int {
	total := estimateTokens(buildToolInstructions(getSystemTools())) + 4
	for _, msg := range history {
		total += estimateMessageTokens(msg)
	}
	if currentBuffer != nil && currentBuffer.Len() > 0 {
		total += estimateTokens(currentBuffer.String())
	}
	return total
}
