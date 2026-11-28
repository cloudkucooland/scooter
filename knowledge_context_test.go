package main

import (
	"strings"
	"testing"

	"codeberg.org/indievisible/scooter/pkg/knowledge"
)

func TestBuildKnowledgeContextMessage_Empty(t *testing.T) {
	msg, ok := buildKnowledgeContextMessage(nil, 1000)
	if ok || msg != "" {
		t.Fatalf("expected false and empty string for nil results, got ok=%v, msg=%q", ok, msg)
	}

	results := []knowledge.SearchResult{
		{Title: "Test", Content: "Some content"},
	}
	msg, ok = buildKnowledgeContextMessage(results, 0)
	if ok || msg != "" {
		t.Fatalf("expected false and empty string for zero maxTokens, got ok=%v, msg=%q", ok, msg)
	}
}

func TestBuildKnowledgeContextMessage_FormattingAndTruncation(t *testing.T) {
	results := []knowledge.SearchResult{
		{
			Title:      "Doc One",
			Collection: "sermons",
			Content:    "First document snippet content.",
		},
		{
			Title:      "Doc Two",
			Collection: "",
			Content:    "Second document snippet content.",
		},
	}

	// Test with a generous token budget
	msg, ok := buildKnowledgeContextMessage(results, 500)
	if !ok {
		t.Fatal("expected ok=true for sufficient budget")
	}
	if !strings.Contains(msg, "[1] Doc One (collection: sermons)") {
		t.Errorf("missing formatted first result title/collection, got: %s", msg)
	}
	if !strings.Contains(msg, "[2] Doc Two") {
		t.Errorf("missing formatted second result title, got: %s", msg)
	}
	if !strings.Contains(msg, "Retrieved knowledge snippets") {
		t.Errorf("missing header, got: %s", msg)
	}

	// Test with a very tight token budget that forces truncation or dropping
	tightMsg, tightOk := buildKnowledgeContextMessage(results, 15)
	if tightOk && tightMsg != "" {
		// If it fits at least one or truncates, verify it doesn't panic or exceed tokens drastically
		if estimateTokens(tightMsg) > 30 {
			t.Errorf("tightMsg tokens too high: %d", estimateTokens(tightMsg))
		}
	}
}
