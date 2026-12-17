package rkllm

import (
	"strings"
	"testing"
	"unicode/utf8"
)

func TestGetPromptCacheFileDefaultsAndCustom(t *testing.T) {
	cacheFile := getPromptCacheFile("qwen3-4b.rkllm", 4096)
	if cacheFile == "" {
		t.Fatal("expected non-empty prompt cache file path")
	}
	if !strings.HasSuffix(cacheFile, ".rkllm_cache") {
		t.Errorf("expected prompt cache file to end with .rkllm_cache, got %q", cacheFile)
	}
}

func TestTruncateConversationPromptDropsOldLinesAndPreservesSystemAndLatest(t *testing.T) {
	system := "System: rules\n\n"
	conversation := "User: old question\nAssistant: old answer\nUser: latest question\nAssistant: "
	got := truncateConversationPrompt(system, conversation, 20)

	if !strings.HasPrefix(got, system) {
		t.Fatalf("system prompt was not preserved: %q", got)
	}
	if !strings.Contains(got, "latest question") {
		t.Fatalf("latest turn was not preserved: %q", got)
	}
	if strings.Contains(got, "old question") || strings.Contains(got, "old answer") {
		t.Fatalf("older turns were not discarded: %q", got)
	}
}

func TestTruncateConversationPromptBoundsAndPreservesUTF8(t *testing.T) {
	got := truncateConversationPrompt("System: 日本語の指示です\n", "User: 古い内容です\nUser: 最新の質問です é🙂\n", 8)
	if len(got) > 8*3 {
		t.Fatalf("prompt length %d exceeds budget %d", len(got), 8*3)
	}
	if !strings.HasPrefix(got, "System: ") {
		t.Fatalf("system prompt prefix was not retained: %q", got)
	}
	if !utf8.ValidString(got) {
		t.Fatalf("prompt contains invalid UTF-8: %q", got)
	}
}

func TestTruncateConversationPromptFallsBackForInvalidContextLength(t *testing.T) {
	oldLimit := GetActiveContextLimit
	GetActiveContextLimit = func() int { return 0 }
	t.Cleanup(func() { GetActiveContextLimit = oldLimit })

	got := truncateConversationPrompt("System:\n", "User: hello\n", -1)
	if got != "System:\nUser: hello\n" {
		t.Fatalf("unexpected prompt for invalid context length: %q", got)
	}
}
