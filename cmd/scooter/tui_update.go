package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"strconv"
	"strings"
	"time"

	"charm.land/bubbles/v2/textarea"
	tea "charm.land/bubbletea/v2"
	"codeberg.org/indievisible/scooter/pkg/config"
	"codeberg.org/indievisible/scooter/pkg/knowledge"
	"codeberg.org/indievisible/scooter/pkg/rkllm"
	"codeberg.org/indievisible/scooter/pkg/rknn"
)

func (m model) Init() tea.Cmd {
	return tea.Batch(textarea.Blink, renderMarkdownCmd(m.chatHistory, m.viewport.Width()))
}

func (m model) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	var (
		tiCmd tea.Cmd
		vpCmd tea.Cmd
	)

	switch msg := msg.(type) {
	case markdownRenderedMsg:
		if msg.width != m.viewport.Width() {
			return m, nil
		}
		if m.markdownCache == nil {
			m.markdownCache = make(map[string]string)
		}
		m.markdownWidth = msg.width
		for content, formatted := range msg.rendered {
			m.markdownCache[content] = formatted
		}
		m.refreshViewport()
		return m, nil

	case tea.WindowSizeMsg:
		headerHeight := 1
		statusBarHeight := 1
		textAreaHeight := 3

		m.termWidth = msg.Width
		m.termHeight = msg.Height
		m.viewport.SetWidth(msg.Width)
		m.viewport.SetHeight(msg.Height - headerHeight - statusBarHeight - textAreaHeight)
		m.viewport.Style = m.viewport.Style.Width(msg.Width)

		m.textarea.SetWidth(msg.Width)
		m.markdownWidth = -1
		m.markdownCache = make(map[string]string)
		return m, renderMarkdownCmd(m.chatHistory, msg.Width)

	case tea.KeyMsg:
		matches := m.getPopupMatches()
		keyStr := msg.String()
		if len(matches) > 0 {
			switch keyStr {
			case "up":
				m.popupIndex--
				if m.popupIndex < 0 {
					m.popupIndex = len(matches) - 1
				}
				return m, nil
			case "down":
				m.popupIndex++
				if m.popupIndex >= len(matches) {
					m.popupIndex = 0
				}
				return m, nil
			case "tab":
				if m.popupIndex >= 0 && m.popupIndex < len(matches) {
					selected := matches[m.popupIndex]
					val := strings.TrimSpace(m.textarea.Value())
					lowerVal := strings.ToLower(val)
					if strings.HasPrefix(lowerVal, "/model") {
						m.textarea.SetValue("/model " + selected)
					} else if strings.HasPrefix(lowerVal, "/imagegenmodel") {
						m.textarea.SetValue("/imagegenmodel " + selected)
					} else if strings.HasPrefix(lowerVal, "/visionmodel") {
						m.textarea.SetValue("/visionmodel " + selected)
					} else {
						m.textarea.SetValue(selected + " ")
					}
					m.textarea.CursorEnd()
					m.popupIndex = 0
					return m, nil
				}
			}
		}

		input := strings.TrimSpace(m.textarea.Value())
		keyStr = msg.String()
		isQuit := keyStr == "ctrl+c" ||
			(keyStr == "enter" && input != "" && strings.Fields(input)[0] == "/quit")
		if isQuit {
			m.pendingTools = nil
			m.confirmingTool = nil
			if m.isStreaming {
				cancel := m.streamCancel
				go func() {
					if cancel != nil {
						cancel()
					}
					rkllm.AbortRKLLM()
				}()
			}
			return m, tea.Quit
		}

		if m.confirmingTool != nil {
			switch keyStr {
			case "y", "Y":
				call := *m.confirmingTool
				m.confirmingTool = nil
				var args ShellArgs
				_ = json.Unmarshal(call.Function.Arguments, &args)

				logDebug("Dispatching confirmed shell tool: %s", args.Command)
				m.isProcessingTool = true
				return m, runToolCallCmd(call)

			case "n", "N", "esc", "q":
				call := *m.confirmingTool
				m.confirmingTool = nil
				m.pendingTools = nil // Clear all remaining pending tools on cancellation

				toolMsg := Message{Role: "tool", ToolName: call.Function.Name, Content: "Tool execution cancelled by user."}
				m.chatHistory = append(m.chatHistory, toolMsg)
				m.saveMessage(toolMsg)
				m.isProcessingTool = false
				m.refreshViewport()

				return m, nil
			}
			return m, nil
		}

		switch keyStr {
		case "tab":
			val := m.textarea.Value()
			lowerVal := strings.ToLower(strings.TrimSpace(val))
			if strings.HasPrefix(lowerVal, "/model") {
				query := ""
				if strings.HasPrefix(lowerVal, "/model ") {
					query = strings.TrimSpace(val[len("/model "):])
				}
				models := rkllm.ListRKLLMModels()
				for _, mdl := range models {
					if strings.HasPrefix(mdl, "No ") {
						continue
					}
					if query == "" || strings.Contains(strings.ToLower(mdl), strings.ToLower(query)) {
						m.textarea.SetValue("/model " + mdl)
						m.textarea.CursorEnd()
						return m, nil
					}
				}
			} else if strings.HasPrefix(lowerVal, "/imagegenmodel") {
				query := ""
				prefix := "/imagegenmodel "
				if strings.HasPrefix(lowerVal, prefix) {
					query = strings.TrimSpace(val[len(prefix):])
				}
				models := rknn.ListRKNNModels()
				for _, mdl := range models {
					if strings.HasPrefix(mdl, "No ") {
						continue
					}
					if query == "" || strings.Contains(strings.ToLower(mdl), strings.ToLower(query)) {
						m.textarea.SetValue(prefix + mdl)
						m.textarea.CursorEnd()
						return m, nil
					}
				}
			} else if strings.HasPrefix(lowerVal, "/visionmodel") && !strings.HasPrefix(lowerVal, "/visionmodels") {
				query := ""
				if strings.HasPrefix(lowerVal, "/visionmodel ") {
					query = strings.TrimSpace(val[len("/visionmodel "):])
				}
				models := rknn.ListRKNNVisionModels()
				for _, mdl := range models {
					if query == "" || strings.Contains(strings.ToLower(mdl), strings.ToLower(query)) {
						m.textarea.SetValue("/visionmodel " + mdl)
						m.textarea.CursorEnd()
						return m, nil
					}
				}
			} else if strings.HasPrefix(lowerVal, "/") {
				var matches []string
				for _, c := range availableCommands {
					if strings.HasPrefix(strings.ToLower(c.cmd), lowerVal) {
						matches = append(matches, c.cmd)
					}
				}
				if len(matches) > 0 {
					m.textarea.SetValue(matches[0] + " ")
					m.textarea.CursorEnd()
					return m, nil
				}
			}
		case "ctrl+l":
			m.refreshViewport()
			return m, tea.ClearScreen
		case "esc":
			if m.isStreaming {
				rkllm.AbortRKLLM()
				if m.streamCancel != nil {
					m.streamCancel()
					m.streamCancel = nil
				}
				m.isStreaming = false
				partial := strings.TrimSpace(m.currentBuffer.String())
				m.currentBuffer.Reset()
				m.pendingTools = nil
				if partial != "" {
					aiResponse := Message{Role: "assistant", Content: partial + " [aborted]"}
					m.chatHistory = append(m.chatHistory, aiResponse)
					m.saveMessage(aiResponse)
					m.refreshViewport()
					return m, renderMarkdownCmd([]Message{aiResponse}, m.viewport.Width())
				} else {
					m.chatHistory = append(m.chatHistory, Message{
						Role:    "system",
						Content: "[Prompt generation aborted by user]",
					})
				}
				m.refreshViewport()
				return m, nil
			}
		case "enter":
			if msg.Key().Mod.Contains(tea.ModAlt) {
				m.textarea, tiCmd = m.textarea.Update(msg)
				return m, tiCmd
			}

			input := strings.TrimSpace(m.textarea.Value())
			if input == "" {
				m.textarea.Reset()
				return m, nil
			}
			if m.isStreaming || m.isProcessingTool || m.isGeneratingImage {
				return m, nil
			}

			m.textarea.Reset()
			return m, m.handleCommand(input)
		}

	case StreamMessage:
		logDebug("Received StreamMessage: Content='%s', ToolCallsLen=%d, Done=%v", msg.Content, len(msg.ToolCalls), msg.Done)
		if !m.isStreaming {
			return m, nil
		}

		if msg.Err != nil {
			m.isStreaming = false
			m.isProcessingTool = false
			if m.streamCancel != nil {
				m.streamCancel()
				m.streamCancel = nil
			}
			m.currentBuffer.Reset()
			m.pendingTools = nil
			m.chatHistory = append(m.chatHistory, Message{Role: "system", Content: "Error: " + msg.Err.Error()})
			m.refreshViewport()
			return m, nil
		}

		if msg.Done {
			if m.streamCancel != nil {
				m.streamCancel()
				m.streamCancel = nil
			}
			var renderCmd tea.Cmd
			if m.currentBuffer.Len() > 0 || len(m.pendingTools) > 0 {
				aiResponse := Message{
					Role:      "assistant",
					Content:   m.currentBuffer.String(),
					ToolCalls: append([]ToolCall(nil), m.pendingTools...),
				}
				m.chatHistory = append(m.chatHistory, aiResponse)
				m.saveMessage(aiResponse)
				m.currentBuffer.Reset()
				renderCmd = renderMarkdownCmd([]Message{aiResponse}, m.viewport.Width())
			}
			m.isStreaming = false

			if len(m.pendingTools) > 0 {
				m.toolRounds++
				if m.toolRounds > MaxToolRoundsPerTurn {
					m.pendingTools = nil
					m.chatHistory = append(m.chatHistory, Message{
						Role:    "system",
						Content: fmt.Sprintf("Stopped tool execution after %d rounds. Review the results and send a new prompt to continue.", MaxToolRoundsPerTurn),
					})
					m.refreshViewport()
					return m, renderCmd
				}
				logDebug("Executing %d pending tool calls in round %d", len(m.pendingTools), m.toolRounds)
				return m, tea.Batch(renderCmd, m.resumeOrProcessNextTools())
			}

			m.refreshViewport()
			if historyNeedsCompression(m.chatHistory) {
				return m, tea.Batch(renderCmd, compressHistoryCmd(m.modelName, m.chatHistory, false, m.historyGeneration))
			}
			return m, renderCmd
		}

		m.currentBuffer.WriteString(msg.Content)
		if len(msg.ToolCalls) > 0 {
			m.pendingTools = append(m.pendingTools, msg.ToolCalls...)
		}

		if !m.streamRenderPending {
			m.streamRenderPending = true
			return m, tea.Batch(waitForStream(m.streamChan), tea.Tick(StreamRenderInterval, func(time.Time) tea.Msg {
				return streamRenderTick{}
			}))
		}
		return m, waitForStream(m.streamChan)

	case streamRenderTick:
		m.streamRenderPending = false
		if m.isStreaming {
			m.refreshViewport()
		}
		return m, nil

	case SummaryMessage:
		if msg.Generation != m.historyGeneration {
			return m, nil
		}
		if msg.Err != nil {
			m.chatHistory = append(m.chatHistory, Message{Role: "system", Content: "Summary Error: " + msg.Err.Error()})
		} else {
			m.chatHistory = msg.Retained
			if msg.Summary != "" {
				summaryMsg := Message{Role: "system", Content: conversationSummaryLabel + msg.Summary}
				m.chatHistory = append([]Message{summaryMsg}, m.chatHistory...)
			}
			clearCache()
			for _, historyMsg := range m.chatHistory {
				m.saveMessage(historyMsg)
			}
		}
		m.refreshViewport()
		return m, nil

	case ToolExecutionResult:
		m.isProcessingTool = false
		toolMsg := Message{Role: "tool", ToolName: msg.Call.Function.Name, Content: msg.Result}
		m.chatHistory = append(m.chatHistory, toolMsg)
		m.saveMessage(toolMsg)
		m.refreshViewport()
		return m, m.resumeOrProcessNextTools()

	case ModelsMessage:
		if msg.Err != nil {
			m.chatHistory = append(m.chatHistory, Message{Role: "system", Content: "Models Error: " + msg.Err.Error()})
		} else {
			m.chatHistory = append(m.chatHistory, Message{Role: "system", Content: "Available Models:\n" + strings.Join(msg.Models, "\n")})
		}
		m.refreshViewport()
		return m, nil

	case RKNNModelsMessage:
		if msg.Err != nil {
			m.chatHistory = append(m.chatHistory, Message{Role: "system", Content: "RKNN Models Error: " + msg.Err.Error()})
		} else {
			m.chatHistory = append(m.chatHistory, Message{Role: "system", Content: "Available RKNN Models:\n" + strings.Join(msg.Models, "\n")})
		}
		m.refreshViewport()
		return m, nil

	case RKNNVisionModelsMessage:
		if msg.Err != nil {
			m.chatHistory = append(m.chatHistory, Message{Role: "system", Content: "Vision Models Error: " + msg.Err.Error()})
		} else {
			m.chatHistory = append(m.chatHistory, Message{Role: "system", Content: "Available Vision Models:\n" + strings.Join(msg.Models, "\n")})
		}
		m.refreshViewport()
		return m, nil

	case ToolsetsMessage:
		if msg.Err != nil {
			m.chatHistory = append(m.chatHistory, Message{Role: "system", Content: "Toolsets Error: " + msg.Err.Error()})
		} else {
			m.chatHistory = append(m.chatHistory, Message{Role: "system", Content: "Available Toolsets:\n- " + strings.Join(msg.Toolsets, "\n- ")})
		}
		m.refreshViewport()
		return m, nil

	case StatusMessage:
		if msg.Err != nil {
			m.chatHistory = append(m.chatHistory, Message{Role: "system", Content: "Status Error: " + msg.Err.Error()})
		} else {
			m.chatHistory = append(m.chatHistory, Message{Role: "system", Content: msg.Status})
		}
		m.refreshViewport()
		return m, nil

	case ImageGeneratedMessage:
		m.isGeneratingImage = false
		if msg.Err != nil {
			m.chatHistory = append(m.chatHistory, Message{
				Role:    "system",
				Content: fmt.Sprintf("Image Generation Error: %v", msg.Err),
			})
		} else {
			sysMsg := Message{
				Role:    "system",
				Content: fmt.Sprintf("Generated image: %s (%.1fs)", msg.Summary, msg.Duration.Seconds()),
			}
			m.chatHistory = append(m.chatHistory, sysMsg)
			m.saveMessage(sysMsg)
		}
		m.refreshViewport()
		return m, nil

	case ImageDescribedMessage:
		m.isGeneratingImage = false
		if msg.Err != nil {
			m.chatHistory = append(m.chatHistory, Message{
				Role:    "system",
				Content: fmt.Sprintf("Image Description Error: %v", msg.Err),
			})
		} else {
			sysMsg := Message{
				Role:    "system",
				Content: fmt.Sprintf("Image Description (%.1fs):\n%s", msg.Duration.Seconds(), msg.Summary),
			}
			m.chatHistory = append(m.chatHistory, sysMsg)
			m.saveMessage(sysMsg)
		}
		m.refreshViewport()
		return m, nil
	}

	m.textarea, tiCmd = m.textarea.Update(msg)
	m.viewport, vpCmd = m.viewport.Update(msg)
	return m, tea.Batch(tiCmd, vpCmd)
}

func (m *model) handleCommand(input string) tea.Cmd {
	if input == "/quit" {
		return tea.Quit
	}

	if strings.HasPrefix(input, "!") {
		cmdStr := strings.TrimSpace(strings.TrimPrefix(input, "!"))
		userMsg := Message{Role: "user", Content: input}
		m.chatHistory = append(m.chatHistory, userMsg)
		m.saveMessage(userMsg)

		var result string
		if cmdStr == "" {
			result = "System Error: command is required after !"
		} else {
			result = runShell(cmdStr)
		}

		toolMsg := Message{Role: "tool", ToolName: "shell", Content: result}
		m.chatHistory = append(m.chatHistory, toolMsg)
		m.saveMessage(toolMsg)

		m.refreshViewport()
		return nil
	}

	if strings.HasPrefix(input, "/help") {
		helpText := `Commands:
- /help: Show this help message

- /model <name>: Switch active LLM model
- /imagegenmodel <name>: Switch active image generation model
- /visionmodel <name>: Switch active vision model
- /status: Check model status

- /toolsets: List available toolsets
- /toolset <name>: Switch active toolset (development, research, web, image, all)

- /context [size]: View or change context limit (e.g. /context 8k, /context 16384)
- /compress: Manually compress/summarize older conversation history
- /clear: Clear conversation history and session cache
- /cleartasks: Clear and reset active task checklist
- /disablecache: Disable prompt caching and remove cache files
- /enablecache: Enable prompt caching for the next request
- /thinking [on|off]: Enable or disable model thinking mode

- /file <path>: Load a local file into the conversation

- /knowledge <query>: Search knowledge base with active collection filter
- /collection [name]: View or change active knowledge collection (or 'all' for global)

- /imagine [--out FILE.png] [--steps N] [--seed N] [--guidance SCALE] [--negative "TEXT|none"] <prompt>
- /describe <path>: Describe an image's contents

- /quit: Exit Scooter
- !<command>: Execute a shell command directly (e.g. !ls, !/bin/ls)
- [Esc]: Abort generation or cancel pending tool confirmation`

		m.chatHistory = append(m.chatHistory, Message{
			Role:    "system",
			Content: helpText,
		})
		m.refreshViewport()
		return nil
	}

	if strings.HasPrefix(input, "/disablecache") {
		cfg := config.LoadConfig()
		cfg.RKLLMCacheEnabled = false
		_ = config.SaveConfig(cfg)
		removePromptCacheFiles()
		_ = os.Setenv("RKLLM_CACHE_ENABLED", "false")
		m.chatHistory = append(m.chatHistory, Message{
			Role:    "system",
			Content: "Prompt caching disabled (`rkllm_cache_enabled` set to false) and existing cache files removed.",
		})
		m.refreshViewport()
		return nil
	}

	if strings.HasPrefix(input, "/enablecache") {
		cfg := config.LoadConfig()
		cfg.RKLLMCacheEnabled = true
		_ = config.SaveConfig(cfg)
		_ = os.Setenv("RKLLM_CACHE_ENABLED", "true")

		m.chatHistory = append(m.chatHistory, Message{
			Role:    "system",
			Content: "Prompt caching enabled (`rkllm_cache_enabled` set to true); the cache will be built for the current system prompt on the next request.",
		})
		m.refreshViewport()
		return nil
	}

	if strings.HasPrefix(input, "/thinking") {
		arg := strings.TrimSpace(strings.TrimPrefix(input, "/thinking"))
		cfg := config.LoadConfig()
		var enabled bool
		if arg == "on" || arg == "true" {
			enabled = true
		} else if arg == "off" || arg == "false" {
			enabled = false
		} else {
			if arg == "" {
				enabled = !config.GetRKLLMEnableThinking()
			} else {
				m.chatHistory = append(m.chatHistory, Message{
					Role:    "system",
					Content: "Usage: /thinking [on|off]",
				})
				m.refreshViewport()
				return nil
			}
		}
		cfg.RKLLMEnableThinking = enabled
		_ = config.SaveConfig(cfg)
		if enabled {
			_ = os.Setenv("RKLLM_ENABLE_THINKING", "true")
		} else {
			_ = os.Setenv("RKLLM_ENABLE_THINKING", "false")
		}
		statusStr := "disabled"
		if enabled {
			statusStr = "enabled"
		}
		m.chatHistory = append(m.chatHistory, Message{
			Role:    "system",
			Content: fmt.Sprintf("Model thinking mode %s (`rkllm_enable_thinking` set to %v).", statusStr, enabled),
		})
		m.refreshViewport()
		return nil
	}

	if strings.HasPrefix(input, "/toolsets") {
		return listToolsetsCmd()
	}

	if strings.HasPrefix(input, "/status") {
		return statusCmd(m.modelName, m.rknnModel, m.visionModel)
	}

	if strings.HasPrefix(input, "/model ") {
		newModel := strings.TrimSpace(strings.TrimPrefix(input, "/model "))
		resolved := rkllm.GetRKLLMModelPath(newModel)
		m.modelName = resolved
		detected := detectContextLength(resolved)
		m.contextLen = detected
		setActiveContextLimit(detected)
		m.chatHistory = append(m.chatHistory, Message{
			Role:    "system",
			Content: fmt.Sprintf("Switched model to %s (Context: %dk / %d tokens)", resolved, detected/1024, detected),
		})
		m.refreshViewport()
		return nil
	}

	if strings.HasPrefix(input, "/imagegenmodel ") {
		newModel := strings.TrimSpace(strings.TrimPrefix(input, "/imagegenmodel "))
		resolved := rknn.GetRKNNModelPath(newModel)
		m.rknnModel = resolved
		m.chatHistory = append(m.chatHistory, Message{
			Role:    "system",
			Content: fmt.Sprintf("Switched RKNN model to %s", resolved),
		})
		m.refreshViewport()
		return nil
	}

	if strings.HasPrefix(input, "/visionmodel ") {
		newModel := strings.TrimSpace(strings.TrimPrefix(input, "/visionmodel "))
		resolved := rknn.GetRKNNVisionModelPath(newModel)
		m.visionModel = resolved
		m.chatHistory = append(m.chatHistory, Message{
			Role:    "system",
			Content: fmt.Sprintf("Switched vision model to %s", resolved),
		})
		m.refreshViewport()
		return nil
	}

	if strings.HasPrefix(input, "/toolset ") {
		newToolset := strings.TrimSpace(strings.TrimPrefix(input, "/toolset "))
		if err := SetActiveToolset(newToolset); err != nil {
			m.chatHistory = append(m.chatHistory, Message{
				Role:    "system",
				Content: fmt.Sprintf("Error switching toolset: %v. Available: development, research, web, image, all", err),
			})
		} else {
			removePromptCacheFiles()
			m.chatHistory = append(m.chatHistory, Message{
				Role:    "system",
				Content: fmt.Sprintf("Switched active toolset to %s (invalidated old prompt cache)", GetActiveToolset()),
			})
		}
		m.refreshViewport()
		return nil
	}

	if strings.HasPrefix(input, "/context") {
		arg := strings.TrimSpace(strings.TrimPrefix(input, "/context"))
		if arg == "" {
			used := 0
			for _, h := range m.chatHistory {
				used += estimateMessageTokens(h)
			}
			toolTokens := estimateTokens(buildToolInstructions(getSystemTools())) + 4
			totalUsed := used + toolTokens
			pct := 0
			if m.contextLen > 0 {
				pct = (totalUsed * 100) / m.contextLen
			}
			m.chatHistory = append(m.chatHistory, Message{
				Role: "system",
				Content: fmt.Sprintf("Context Configuration:\n- Limit: %d tokens (%dk)\n- Current conversation: %d tokens (%d%% of budget)\n- Tool instructions overhead: %d tokens\n- Use `/context <size>` (e.g. /context 4k, /context 8k, /context 16k, /context 16384) to adjust.",
					m.contextLen, m.contextLen/1024, used, pct, toolTokens),
			})
			m.refreshViewport()
			return nil
		}

		newSize, err := parseContextSize(arg)
		if err != nil {
			m.chatHistory = append(m.chatHistory, Message{
				Role:    "system",
				Content: fmt.Sprintf("Invalid context size %q. Examples: /context 4k, /context 8k, /context 16k, /context 16384", arg),
			})
			m.refreshViewport()
			return nil
		}

		m.contextLen = newSize
		setActiveContextLimit(newSize)
		m.chatHistory = append(m.chatHistory, Message{
			Role:    "system",
			Content: fmt.Sprintf("Context limit set to %d tokens (%dk). Next model run will allocate this buffer.", newSize, newSize/1024),
		})
		m.refreshViewport()
		return nil
	}

	if strings.HasPrefix(input, "/clear") {
		m.historyGeneration++
		m.chatHistory = nil
		m.currentBuffer.Reset()
		m.pendingTools = nil
		m.toolRounds = 0
		m.toolCallCount = 0
		m.seenToolCalls = nil
		clearCache()

		if hydration := loadHydrationContext(); hydration != nil {
			m.chatHistory = append(m.chatHistory, *hydration)
			m.saveMessage(*hydration)
		}

		m.refreshViewport()
		return nil
	}

	if strings.HasPrefix(input, "/cleartasks") {
		if err := ClearTasks(); err != nil {
			m.chatHistory = append(m.chatHistory, Message{
				Role:    "system",
				Content: fmt.Sprintf("Error clearing tasks: %v", err),
			})
		} else {
			m.chatHistory = append(m.chatHistory, Message{
				Role:    "system",
				Content: "Task checklist cleared successfully.",
			})
		}
		m.refreshViewport()
		return nil
	}

	if strings.HasPrefix(input, "/file ") {
		filePath := strings.TrimSpace(strings.TrimPrefix(input, "/file "))
		content, err := os.ReadFile(filePath)
		if err != nil {
			m.chatHistory = append(m.chatHistory, Message{Role: "system", Content: "Error reading file " + filePath + ": " + err.Error()})
		} else {
			fileMsg := Message{Role: "user", Content: fmt.Sprintf("File content (%s):\n%s", filePath, string(content))}
			m.chatHistory = append(m.chatHistory, fileMsg)
			m.saveMessage(fileMsg)
		}
		m.refreshViewport()
		return nil
	}

	if strings.HasPrefix(input, "/collection") {
		arg := strings.TrimSpace(strings.TrimPrefix(input, "/collection"))
		kdb, err := knowledge.Open()
		if err != nil {
			m.chatHistory = append(m.chatHistory, Message{Role: "system", Content: "Error opening knowledge db: " + err.Error()})
		} else {
			defer kdb.Close()
			if arg == "" {
				cols, _ := kdb.ListCollections()
				active := m.activeCollection
				if active == "" {
					active = "(all collections / global search)"
				}
				msg := fmt.Sprintf("Active knowledge collection: %s\nAvailable collections: %s", active, strings.Join(cols, ", "))
				if len(cols) == 0 {
					msg = fmt.Sprintf("Active knowledge collection: %s\nNo collections found in knowledge base.", active)
				}
				m.chatHistory = append(m.chatHistory, Message{Role: "system", Content: msg})
			} else {
				if arg == "all" || arg == "none" || arg == "-" || arg == "global" {
					m.activeCollection = ""
					m.chatHistory = append(m.chatHistory, Message{Role: "system", Content: "Active knowledge collection reset to global (all collections)."})
				} else {
					m.activeCollection = arg
					m.chatHistory = append(m.chatHistory, Message{Role: "system", Content: fmt.Sprintf("Active knowledge collection set to %q.", arg)})
				}
			}
		}
		m.refreshViewport()
		return nil
	}

	if strings.HasPrefix(input, "/ingest ") {
		filePath := strings.TrimSpace(strings.TrimPrefix(input, "/ingest "))
		rkllm.CloseRKLLMSession()
		kdb, err := knowledge.Open()
		if err != nil {
			m.chatHistory = append(m.chatHistory, Message{Role: "system", Content: "Error opening knowledge db: " + err.Error()})
		} else {
			defer kdb.Close()
			embedder, embedderErr := getKnowledgeEmbedder()
			if embedderErr != nil {
				m.chatHistory = append(m.chatHistory, Message{Role: "system", Content: "Error initializing knowledge embedder: " + embedderErr.Error()})
				m.refreshViewport()
				return nil
			}
			collection := m.activeCollection
			if collection == "" {
				collection = "main"
			}
			docID, err := kdb.IngestFileWithEmbedder(context.Background(), filePath, collection, embedder)
			if err != nil {
				m.chatHistory = append(m.chatHistory, Message{Role: "system", Content: "Error ingesting file " + filePath + ": " + err.Error()})
			} else {
				m.chatHistory = append(m.chatHistory, Message{Role: "system", Content: fmt.Sprintf("Successfully ingested %s into collection %q (Doc ID: %s)", filePath, collection, docID)})
			}
		}
		m.refreshViewport()
		return nil
	}

	if strings.HasPrefix(input, "/knowledge ") {
		query := strings.TrimSpace(strings.TrimPrefix(input, "/knowledge "))
		rkllm.CloseRKLLMSession()
		kdb, err := knowledge.Open()
		if err != nil {
			m.chatHistory = append(m.chatHistory, Message{Role: "system", Content: "Error opening knowledge db: " + err.Error()})
		} else {
			defer kdb.Close()
			// do we need to close the embedder?
			embedder, embedderErr := getKnowledgeEmbedder()
			if embedderErr != nil {
				m.chatHistory = append(m.chatHistory, Message{Role: "system", Content: "Knowledge search embedder error: " + embedderErr.Error()})
				m.refreshViewport()
				return nil
			}
			results, err := kdb.SearchWithEmbedder(context.Background(), query, m.activeCollection, 5, embedder)
			if err != nil {
				m.chatHistory = append(m.chatHistory, Message{Role: "system", Content: "Knowledge search error: " + err.Error()})
			} else if len(results) == 0 {
				m.chatHistory = append(m.chatHistory, Message{Role: "system", Content: fmt.Sprintf("No matching knowledge found for %q (collection: %q)", query, m.activeCollection)})
			} else {
				var sb strings.Builder
				collLabel := m.activeCollection
				if collLabel == "" {
					collLabel = "all"
				}
				sb.WriteString(fmt.Sprintf("Knowledge search results for %q (collection: %s):\n\n", query, collLabel))
				for i, r := range results {
					sb.WriteString(fmt.Sprintf("[%d] **%s** (%s)\n%s\n\n", i+1, r.Title, r.Collection, r.Content))
				}
				m.chatHistory = append(m.chatHistory, Message{Role: "system", Content: sb.String()})
			}
		}
		m.refreshViewport()
		return nil
	}

	if strings.HasPrefix(input, "/compress") {
		return compressHistoryCmd(m.modelName, m.chatHistory, true, m.historyGeneration)
	}

	if strings.HasPrefix(input, "/describe") {
		imagePath := strings.TrimSpace(strings.TrimPrefix(input, "/describe"))
		if imagePath == "" {
			m.chatHistory = append(m.chatHistory, Message{
				Role:    "system",
				Content: "Usage: /describe <image_path>",
			})
			m.refreshViewport()
			return nil
		}
		userMsg := Message{Role: "user", Content: input}
		m.chatHistory = append(m.chatHistory, userMsg)
		m.saveMessage(userMsg)
		m.isGeneratingImage = true
		m.refreshViewport()
		return describeImageCmd(imagePath, m.visionModel)
	}

	if strings.HasPrefix(input, "/imagine") || strings.HasPrefix(input, "/image ") || input == "/image" {
		raw := strings.TrimPrefix(input, "/imagine")
		if raw == input {
			raw = strings.TrimPrefix(input, "/image")
		}
		prompt, outPath, steps, seed, guidanceScale, negativePrompt, modelPath, vaeModelPath, unetModelPath, vaeScale, withPosePath, parseErr := parseImagineCommandArgs(strings.TrimSpace(raw))
		if parseErr != nil {
			m.chatHistory = append(m.chatHistory, Message{Role: "system", Content: parseErr.Error()})
			m.refreshViewport()
			return nil
		}
		if prompt == "" {
			m.chatHistory = append(m.chatHistory, Message{
				Role:    "system",
				Content: "Usage: /imagine [--model MODEL] [--vae-model VAE] [--unet-model UNET] [--vae-scale SCALE] [--out FILE.png] [--steps 4] [--seed 123] [--guidance 1.5] [--negative \"TEXT|none\"] [--with-pose FILE.png] <prompt>",
			})
			m.refreshViewport()
			return nil
		}
		userMsg := Message{Role: "user", Content: input}
		m.chatHistory = append(m.chatHistory, userMsg)
		m.saveMessage(userMsg)
		m.isGeneratingImage = true
		m.refreshViewport()
		if modelPath == "" {
			modelPath = m.rknnModel
		}
		return imagineCmd(prompt, negativePrompt, outPath, modelPath, vaeModelPath, unetModelPath, vaeScale, steps, seed, guidanceScale, withPosePath)
	}

	userMsg := Message{Role: "user", Content: input}
	m.chatHistory = append(m.chatHistory, userMsg)
	m.saveMessage(userMsg)
	m.toolRounds = 0
	m.toolCallCount = 0
	m.seenToolCalls = make(map[string]bool)

	m.refreshViewport()

	m.isStreaming = true
	m.currentBuffer.Reset()
	m.streamChan = make(chan StreamMessage, 10)

	ctx, cancel := context.WithCancel(context.Background())
	m.streamCancel = cancel

	var kdb *knowledge.KnowledgeDB
	var embedder knowledge.Embedder
	if k, err := knowledge.Open(); err == nil {
		kdb = k
		defer kdb.Close()
		/* embedder, err = getKnowledgeEmbedder()
		if err != nil {
			logDebug("Unable to load embedder: %s", err.Error())
		} */
	}
	turnMessages := buildTurnMessages(ctx, kdb, embedder, m.chatHistory[:len(m.chatHistory)-1], input, RAGTurnOptions{
		Collection: m.activeCollection,
		Limit:      5,
	})

	go rkllm.StreamRKLLM(ctx, m.modelName, turnMessages, m.streamChan)
	return waitForStream(m.streamChan)
}

func (m *model) resumeOrProcessNextTools() tea.Cmd {
	for len(m.pendingTools) > 0 {
		call := m.pendingTools[0]
		m.pendingTools = m.pendingTools[1:]
		if m.toolCallCount >= MaxToolCallsPerTurn {
			m.pendingTools = nil
			m.chatHistory = append(m.chatHistory, Message{
				Role:    "system",
				Content: fmt.Sprintf("Stopped tool execution after %d tool calls in this turn.", MaxToolCallsPerTurn),
			})
			m.refreshViewport()
			return nil
		}
		m.toolCallCount++
		key := toolCallDedupKey(call)
		if m.seenToolCalls == nil {
			m.seenToolCalls = make(map[string]bool)
		}
		if m.seenToolCalls[key] {
			toolMsg := Message{
				Role:     "tool",
				ToolName: call.Function.Name,
				Content:  "Duplicate call skipped within this turn.",
			}
			m.chatHistory = append(m.chatHistory, toolMsg)
			m.saveMessage(toolMsg)
			m.refreshViewport()
			continue
		}
		m.seenToolCalls[key] = true

		if call.Function.Name == "shell" {
			var args ShellArgs
			_ = json.Unmarshal(call.Function.Arguments, &args)
			m.confirmingTool = &call
			msg := Message{
				Role:    "system",
				Content: fmt.Sprintf("Execute shell command?\n  $ %s\nPress [y] to confirm, [n] to cancel.", args.Command),
			}
			m.chatHistory = append(m.chatHistory, msg)
			m.saveMessage(msg)
			m.refreshViewport()
			return nil
		}

		m.isProcessingTool = true
		return runToolCallCmd(call)
	}

	m.isProcessingTool = false
	m.isStreaming = true
	m.streamChan = make(chan StreamMessage, 10)
	ctx, cancel := context.WithCancel(context.Background())
	m.streamCancel = cancel
	go rkllm.StreamRKLLM(ctx, m.modelName, m.chatHistory, m.streamChan)
	return waitForStream(m.streamChan)
}

func runToolCallCmd(call ToolCall) tea.Cmd {
	return func() tea.Msg {
		logDebug("Dispatching tool: %s", call.Function.Name)
		result := dispatchToolCall(call.Function.Name, call.Function.Arguments)
		logDebug("Tool outcome: %s", result)
		return ToolExecutionResult{Call: call, Result: result}
	}
}

func toolCallDedupKey(call ToolCall) string {
	arguments := call.Function.Arguments
	var decoded any
	if json.Unmarshal(arguments, &decoded) == nil {
		if normalized, err := json.Marshal(decoded); err == nil {
			arguments = normalized
		}
	}
	return call.Function.Name + "\x00" + string(arguments)
}

func waitForStream(ch chan StreamMessage) tea.Cmd {
	return func() tea.Msg {
		msg, ok := <-ch
		if !ok {
			return StreamMessage{Done: true}
		}
		return msg
	}
}

func removePromptCacheFiles() {
	if err := rkllm.ClearPromptCacheFiles(); err != nil {
		logDebug("prompt cache removal failed: %v", err)
	}
}

func parseImagineCommandArgs(raw string) (prompt, outPath string, steps int, seed int64, guidanceScale float32, negativePrompt, modelPath, vaeModelPath, unetModelPath string, vaeScale float32, withPosePath string, err error) {
	steps = 0 // use model's default
	var promptParts []string
	for len(raw) > 0 {
		raw = strings.TrimSpace(raw)
		if raw == "" {
			break
		}
		if raw[0] == '\'' || raw[0] == '"' {
			value, rest, ok := consumeQuotedArg(raw)
			if !ok {
				return "", "", steps, 0, 0, "", "", "", "", 0, "", fmt.Errorf("unterminated quote in /imagine arguments")
			}
			promptParts = append(promptParts, value)
			raw = rest
			continue
		}
		field, rest := splitFirstField(raw)
		raw = rest
		switch field {
		case "--out", "-o", "--steps", "-s", "--seed", "--guidance", "-g", "--guidance-scale", "--negative", "-n", "--model", "-m", "--vae-model", "--vae", "--unet-model", "--unet", "--vae-scale", "--vaescale", "--with-pose", "--withpose":
			value, next, valueErr := consumeOptionValue(raw)
			if valueErr != nil {
				return "", "", steps, 0, 0, "", "", "", "", 0, "", fmt.Errorf("%s", valueErr)
			}
			raw = next
			switch field {
			case "--out", "-o":
				outPath = value
			case "--steps", "-s":
				steps, err = strconv.Atoi(value)
				if err != nil {
					return "", "", steps, 0, 0, "", "", "", "", 0, "", fmt.Errorf("invalid --steps value %q", value)
				}
			case "--seed":
				seed, err = strconv.ParseInt(value, 10, 64)
				if err != nil {
					return "", "", steps, 0, 0, "", "", "", "", 0, "", fmt.Errorf("invalid --seed value %q", value)
				}
			case "--guidance", "-g", "--guidance-scale":
				var parsed float64
				parsed, err = strconv.ParseFloat(value, 32)
				if err != nil {
					return "", "", steps, 0, 0, "", "", "", "", 0, "", fmt.Errorf("invalid --guidance value %q", value)
				}
				guidanceScale = float32(parsed)
			case "--negative", "-n":
				negativePrompt = value
			case "--model", "-m":
				modelPath = value
			case "--vae-model", "--vae":
				vaeModelPath = value
			case "--unet-model", "--unet":
				unetModelPath = value
			case "--vae-scale", "--vaescale":
				var parsed float64
				parsed, err = strconv.ParseFloat(value, 32)
				if err != nil {
					return "", "", steps, 0, 0, "", "", "", "", 0, "", fmt.Errorf("invalid --vae-scale value %q", value)
				}
				vaeScale = float32(parsed)
			case "--with-pose", "--withpose":
				withPosePath = value
			}
		default:
			promptParts = append(promptParts, field)
		}
	}
	return strings.Join(promptParts, " "), outPath, steps, seed, guidanceScale, negativePrompt, modelPath, vaeModelPath, unetModelPath, vaeScale, withPosePath, nil
}

func splitFirstField(raw string) (field, rest string) {
	i := strings.IndexAny(raw, " \t\n\r")
	if i < 0 {
		return raw, ""
	}
	return raw[:i], raw[i:]
}

func consumeQuotedArg(raw string) (value, rest string, ok bool) {
	quote := raw[0]
	for i := 1; i < len(raw); i++ {
		if raw[i] == quote && (i == 1 || raw[i-1] != '\\') {
			return strings.ReplaceAll(raw[1:i], "\\"+string(quote), string(quote)), raw[i+1:], true
		}
	}
	return "", "", false
}

func consumeOptionValue(raw string) (value, rest string, err error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return "", "", fmt.Errorf("option requires a value")
	}
	if raw[0] == '\'' || raw[0] == '"' {
		value, rest, ok := consumeQuotedArg(raw)
		if !ok {
			return "", "", fmt.Errorf("unterminated quoted option value")
		}
		return value, rest, nil
	}
	value, rest = splitFirstField(raw)
	return value, rest, nil
}
