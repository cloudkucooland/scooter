package main

import (
	"fmt"
	"path/filepath"
	"strings"

	tea "charm.land/bubbletea/v2"
	"charm.land/glamour/v2"
	"charm.land/lipgloss/v2"
	"codeberg.org/indievisible/scooter/pkg/config"
	"codeberg.org/indievisible/scooter/pkg/rkllm"
	"codeberg.org/indievisible/scooter/pkg/rknn"
)

func (m model) renderStatusBar() string {
	modelDisplay := filepath.Base(m.modelName)
	ctxLimit := getActiveContextLimit()
	currentTokens := calculateCurrentTokens(m.chatHistory, m.currentBuffer)

	ctxPercent := 0
	if ctxLimit > 0 {
		ctxPercent = (currentTokens * 100) / ctxLimit
		if ctxPercent > 100 {
			ctxPercent = 100
		}
	}

	barWidth := 10
	filled := (ctxPercent * barWidth) / 100
	if filled > barWidth {
		filled = barWidth
	}
	bar := strings.Repeat("█", filled) + strings.Repeat("░", barWidth-filled)

	tokenStr := fmt.Sprintf("%.1fk/%.1fk", float64(currentTokens)/1000.0, float64(ctxLimit)/1000.0)
	if ctxLimit < 1024 {
		tokenStr = fmt.Sprintf("%d/%dt", currentTokens, ctxLimit)
	}

	cacheDisplay := "Cache: ⚡"
	if !config.LoadConfig().RKLLMCacheEnabled {
		cacheDisplay = "Cache: off"
	}

	abortHint := "[Esc] Abort"
	if m.isGeneratingImage {
		abortHint = m.imageProgressText
		if abortHint == "" {
			abortHint = "🎨 Generating image..."
		}
		abortHint += " ([Esc] Abort)"
	} else if m.isStreaming {
		abortHint = "[Esc] ⏳ Generating..."
	}

	statusText := fmt.Sprintf(
		" Model: %s | Toolset: %s | %s | Ctx: %s [%s] %d%% | %s | /help",
		modelDisplay,
		GetActiveToolset(),
		cacheDisplay,
		tokenStr,
		bar,
		ctxPercent,
		abortHint,
	)
	return statusBarStyle.Render(statusText)
}

var availableCommands = []struct {
	cmd  string
	desc string
}{
	{"/help", "Show help message"},
	{"/model", "Switch active RKLLM model"},
	{"/imagegenmodel", "Switch active image generate model"},
	{"/visionmodel", "Switch active vision model"},
	{"/toolsets", "List available toolsets"},
	{"/toolset", "Switch active toolset (dev, web, image, all)"},
	{"/imagine", "Generate an image (--out, --steps, --seed, --guidance, --negative)"},
	{"/describe", "Describe an image file using RKNN vision model (<path>)"},
	{"/context", "View or change context size"},
	{"/compress", "Manually compress conversation history"},
	{"/clear", "Clear conversation history and cache"},
	{"/cleartasks", "Clear and reset task checklist"},
	{"/enablecache", "Enable prompt caching"},
	{"/disablecache", "Disable prompt caching"},
	{"/file", "Load a local file into context"},
	{"/ingest", "Ingest a file into knowledge base"},
	{"/knowledge", "Search knowledge base for content"},
	{"/status", "Check RKLLM backend status"},
	{"/quit", "Exit Scooter"},
}

func (m model) getPopupMatches() []string {
	val := m.textarea.Value()
	trimmed := strings.TrimSpace(val)
	if !strings.HasPrefix(trimmed, "/") {
		return nil
	}

	parts := strings.Fields(trimmed)
	if len(parts) == 0 {
		return nil
	}

	cmd := strings.ToLower(parts[0])

	if strings.Contains(val, " ") {
		if cmd == "/model" {
			query := strings.Join(parts[1:], " ")
			models := rkllm.ListRKLLMModels()
			var matches []string
			for _, mdl := range models {
				if query == "" || strings.Contains(strings.ToLower(mdl), strings.ToLower(query)) {
					matches = append(matches, mdl)
				}
			}
			if len(matches) == 0 {
				matches = models
			}
			return matches
		}
		if cmd == "/imagegenmodel" {
			query := strings.Join(parts[1:], " ")
			models := rknn.ListRKNNModels()
			var matches []string
			for _, mdl := range models {
				if strings.HasPrefix(mdl, "No ") {
					continue
				}
				if query == "" || strings.Contains(strings.ToLower(mdl), strings.ToLower(query)) {
					matches = append(matches, mdl)
				}
			}
			if len(matches) == 0 {
				matches = models
			}
			return matches
		}
		if cmd == "/visionmodel" {
			query := strings.Join(parts[1:], " ")
			models := rknn.ListRKNNVisionModels()
			var matches []string
			for _, mdl := range models {
				if query == "" || strings.Contains(strings.ToLower(mdl), strings.ToLower(query)) {
					matches = append(matches, mdl)
				}
			}
			if len(matches) == 0 {
				matches = models
			}
			return matches
		}
		return nil
	}

	prefix := strings.ToLower(trimmed)
	var matches []string
	for _, c := range availableCommands {
		if strings.HasPrefix(strings.ToLower(c.cmd), prefix) {
			matches = append(matches, c.cmd)
		}
	}
	return matches
}

func (m model) renderAutocompletePopup() string {
	val := strings.TrimSpace(m.textarea.Value())
	if !strings.HasPrefix(val, "/") {
		return ""
	}

	lowerVal := strings.ToLower(val)
	matches := m.getPopupMatches()
	if len(matches) == 0 {
		return ""
	}

	title := " ── Suggestions ── "
	maxItems := 8
	if strings.HasPrefix(lowerVal, "/model") {
		title = " ── RKLLM Models ── "
		maxItems = 6
	} else if strings.HasPrefix(lowerVal, "/imagegenmodel") {
		title = " ── RKNN Models ── "
		maxItems = 6
	} else if strings.HasPrefix(lowerVal, "/visionmodel") && !strings.HasPrefix(lowerVal, "/visionmodels") {
		title = " ── Vision Models ── "
		maxItems = 6
	}

	var popupLines []string
	popupLines = append(popupLines, lipgloss.NewStyle().Foreground(lipgloss.Color("205")).Bold(true).Render(title))

	total := len(matches)
	displayMatches := matches
	if total > maxItems {
		displayMatches = matches[:maxItems]
	}

	for idx, match := range displayMatches {
		displayMatch := match
		if (strings.HasPrefix(lowerVal, "/model") || strings.HasPrefix(lowerVal, "/imagegenmodel") || strings.HasPrefix(lowerVal, "/visionmodel")) && filepath.IsAbs(match) {
			displayMatch = filepath.Base(match) + " (" + match + ")"
		} else if !strings.HasPrefix(lowerVal, "/model") && !strings.HasPrefix(lowerVal, "/imagegenmodel") && !strings.HasPrefix(lowerVal, "/visionmodel") {
			desc := ""
			for _, ac := range availableCommands {
				if ac.cmd == match {
					desc = ac.desc
					break
				}
			}
			if desc != "" {
				displayMatch = fmt.Sprintf("%-12s - %s", match, desc)
			}
		}

		line := fmt.Sprintf("  %s ", displayMatch)
		if idx == m.popupIndex {
			line = fmt.Sprintf("> %s ", displayMatch)
			popupLines = append(popupLines, lipgloss.NewStyle().Foreground(lipgloss.Color("229")).Background(lipgloss.Color("62")).Bold(true).Render(line))
		} else {
			popupLines = append(popupLines, lipgloss.NewStyle().Foreground(lipgloss.Color("252")).Render(line))
		}
	}

	if total > maxItems {
		popupLines = append(popupLines, lipgloss.NewStyle().Foreground(lipgloss.Color("240")).Render(fmt.Sprintf(" ... and %d more (Up/Down to navigate, Tab to select) ", total-maxItems)))
	}

	popupBoxStyle := lipgloss.NewStyle().
		Border(lipgloss.RoundedBorder()).
		BorderForeground(lipgloss.Color("63")).
		Background(lipgloss.Color("235")).
		Padding(0, 1)

	return popupBoxStyle.Render(strings.Join(popupLines, "\n"))
}

func (m model) View() tea.View {
	statusBar := m.renderStatusBar()
	autocomplete := m.renderAutocompletePopup()

	middle := statusBar

	content := fmt.Sprintf(
		"%s\n%s\n%s\n%s",
		titleStyle.Render("Scooter"),
		m.viewport.View(),
		middle,
		m.textarea.View(),
	)

	if autocomplete != "" {
		w := m.termWidth
		if w <= 0 {
			w = 80
		}
		h := m.termHeight
		if h <= 0 {
			h = 24
		}
		content = lipgloss.Place(w, h, lipgloss.Center, lipgloss.Center, autocomplete)
	}

	v := tea.NewView(content)
	v.AltScreen = true
	return v
}

func (m *model) buildDisplayString() string {
	var sb strings.Builder
	for _, msg := range m.chatHistory {
		switch msg.Role {
		case "user":
			sb.WriteString("User: " + msg.Content + "\n\n")
		case "assistant":
			sb.WriteString("AI:\n")
			if msg.Content != "" {
				sb.WriteString(m.renderAssistantMessage(msg))
				sb.WriteString("\n")
			}
			for _, call := range msg.ToolCalls {
				sb.WriteString("Tool call: " + call.Function.Name + " " + string(call.Function.Arguments) + "\n")
			}
		case "system":
			sb.WriteString("System: " + msg.Content + "\n\n")
		case "tool":
			lines := strings.Split(strings.TrimSpace(msg.Content), "\n")
			preview := ""
			if len(lines) > 0 {
				preview = lines[0]
				if len(preview) > 70 {
					preview = preview[:70] + "..."
				}
			}
			toolBoxStyle := lipgloss.NewStyle().
				Border(lipgloss.RoundedBorder()).
				BorderForeground(lipgloss.Color("42")).
				Foreground(lipgloss.Color("42")).
				Padding(0, 1)
			toolLabel := "Tool Result"
			if msg.ToolName != "" {
				toolLabel += " [" + msg.ToolName + "]"
			}
			summary := fmt.Sprintf("⚙️  %s [%d lines / %d chars]\n  %s", toolLabel, len(lines), len(msg.Content), preview)
			sb.WriteString(toolBoxStyle.Render(summary) + "\n\n")
		}
	}
	if m.currentBuffer.Len() > 0 {
		sb.WriteString("AI: " + m.currentBuffer.String() + "\n")
	}
	return sb.String()
}

func (m *model) renderAssistantMessage(msg Message) string {
	if m.markdownWidth == m.viewport.Width() {
		if rendered, ok := m.markdownCache[msg.Content]; ok {
			return rendered
		}
	}
	return msg.Content
}

func renderMarkdownCmd(messages []Message, width int) tea.Cmd {
	if width <= 0 {
		width = 80
	}
	toRender := append([]Message(nil), messages...)
	return func() tea.Msg {
		renderer, err := glamour.NewTermRenderer(
			glamour.WithStandardStyle("dark"),
			glamour.WithWordWrap(width),
		)
		if err != nil {
			return markdownRenderedMsg{width: width}
		}
		rendered := make(map[string]string)
		for _, msg := range toRender {
			if msg.Role != "assistant" {
				continue
			}
			formatted, err := renderer.Render(msg.Content)
			if err == nil {
				rendered[msg.Content] = formatted
			}
		}
		return markdownRenderedMsg{width: width, rendered: rendered}
	}
}

func (m *model) refreshViewport() {
	if m.viewport.Width() > 0 {
		wrapped := lipgloss.NewStyle().Width(m.viewport.Width()).Render(m.buildDisplayString())
		m.viewport.SetContent(wrapped)
	} else {
		m.viewport.SetContent(m.buildDisplayString())
	}
	m.viewport.GotoBottom()
}
