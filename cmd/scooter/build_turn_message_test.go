package main

import (
	"context"
	"testing"
)

func TestShouldSkipRAG(t *testing.T) {
	tests := []struct {
		prompt string
		want   bool
	}{
		{"", true},
		{"   ", true},
		{"/help", true},
		{"/clear", true},
		{"hi", true},
		{"Hello!", true},
		{"thanks", true},
		{"OK", true},
		{"What is the doctrine of grace?", false},
		{"Tell me about the sermon on 2026-11-26.", false},
	}

	for _, tt := range tests {
		got := shouldSkipRAG(tt.prompt)
		if got != tt.want {
			t.Errorf("shouldSkipRAG(%q) = %v, want %v", tt.prompt, got, tt.want)
		}
	}
}

func TestBuildTurnMessages_SkippedOrNilDB(t *testing.T) {
	history := []Message{
		{Role: "system", Content: "System prompt"},
		{Role: "user", Content: "Hello"},
	}

	// With nil kdb, should return history unmodified (or copy)
	outgoing := buildTurnMessages(context.Background(), nil, nil, history, "Hello", RAGTurnOptions{})
	if len(outgoing) != len(history) {
		t.Fatalf("expected len %d, got %d", len(history), len(outgoing))
	}

	// With skipped RAG prompt ("hi"), should return history unmodified
	outgoing = buildTurnMessages(context.Background(), nil, nil, history, "hi", RAGTurnOptions{})
	if len(outgoing) != len(history) {
		t.Fatalf("expected len %d for skipped prompt, got %d", len(history), len(outgoing))
	}
}
