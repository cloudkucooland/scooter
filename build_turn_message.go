package main

import (
	"context"
	"log"
	"strings"

	"codeberg.org/indievisible/scooter/pkg/config"
	"codeberg.org/indievisible/scooter/pkg/knowledge"
)

type RAGTurnOptions struct {
	Collection       string
	Limit            int
	MaxContextTokens int
}

// buildTurnMessages takes persisted conversation history (already containing or
// about to append the current user prompt) and returns a transient message slice
// with retrieved knowledge injected for this request only. The input history
// slice is never mutated or written to by this function.
func buildTurnMessages(
	ctx context.Context,
	kdb *knowledge.KnowledgeDB,
	embedder knowledge.Embedder,
	history []Message,
	userPrompt string,
	opts RAGTurnOptions,
) []Message {
	// Copy persisted history so transient RAG messages never enter session history.
	outgoing := make([]Message, 0, len(history)+2)
	outgoing = append(outgoing, history...)

	if kdb == nil || strings.TrimSpace(userPrompt) == "" || shouldSkipRAG(userPrompt) {
		return outgoing
	}

	limit := opts.Limit
	if limit <= 0 {
		limit = 3
	}

	maxTokens := opts.MaxContextTokens
	if maxTokens <= 0 {
		maxTokens = defaultRAGTokenBudget(history)
	}
	if maxTokens <= 0 {
		return outgoing
	}

	results, err := kdb.SearchWithEmbedder(ctx, userPrompt, opts.Collection, limit, embedder)
	if err != nil {
		log.Printf("knowledge retrieval failed for turn: %v", err)
		return outgoing
	}

	contextBlock, ok := buildKnowledgeContextMessage(results, maxTokens)
	if !ok {
		return outgoing
	}

	ragMsg := Message{
		Role:    "system", // or "user" if your prompt template prefers non-system reference blocks
		Content: contextBlock,
	}

	// Place the ephemeral context block right before the trailing user turn so
	// standing system/hydration messages stay first and the live prompt stays last.
	if len(outgoing) > 0 && outgoing[len(outgoing)-1].Role == "user" {
		lastUser := outgoing[len(outgoing)-1]
		outgoing[len(outgoing)-1] = ragMsg
		outgoing = append(outgoing, lastUser)
	} else {
		outgoing = append(outgoing, ragMsg)
	}

	return outgoing
}

// defaultRAGTokenBudget bounds RAG injection relative to the active context
// limit and current history size so retrieved snippets do not crowd out recent
// turns, summaries, or response/safety reserves.
func defaultRAGTokenBudget(history []Message) int {
	limit := getActiveContextLimit()
	reserve := getResponseReserveTokens(limit) + config.GetContextSafetyTokens() + config.GetSummaryReserveTokens()
	used := estimateTokens(buildToolInstructions(getSystemTools())) + 4
	for _, msg := range history {
		used += estimateMessageTokens(msg)
	}
	available := limit - reserve - used
	if available <= 64 {
		return 0
	}

	// Cap RAG at 600 tokens (or a quarter of remaining headroom, whichever is smaller).
	budget := available / 4
	if budget > 600 {
		budget = 600
	}
	if budget < 64 {
		budget = min(available, 128)
	}
	return budget
}

func shouldSkipRAG(prompt string) bool {
	trimmed := strings.TrimSpace(prompt)
	if trimmed == "" || strings.HasPrefix(trimmed, "/") {
		return true
	}
	normalized := strings.TrimRight(strings.ToLower(trimmed), "!.? ")
	switch normalized {
	case "hi", "hello", "hey", "thanks", "thank you", "ok", "okay", "yes", "no", "yep", "nope":
		return true
	default:
		return false
	}
}
