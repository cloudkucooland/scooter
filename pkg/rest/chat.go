package rest

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"time"

	"codeberg.org/indievisible/scooter/pkg/rkllm"
)

type ChatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type ChatCompletionRequest struct {
	Model       string        `json:"model"`
	Messages    []ChatMessage `json:"messages"`
	Stream      bool          `json:"stream"`
	Temperature float32       `json:"temperature"`
}

type ChatCompletionResponseChoice struct {
	Index        int         `json:"index"`
	Message      ChatMessage `json:"message"`
	FinishReason string      `json:"finish_reason"`
}

type ChatCompletionResponse struct {
	ID      string                         `json:"id"`
	Object  string                         `json:"object"`
	Created int64                          `json:"created"`
	Model   string                         `json:"model"`
	Choices []ChatCompletionResponseChoice `json:"choices"`
}

type ChatCompletionChunkChoice struct {
	Index        int         `json:"index"`
	Delta        ChatMessage `json:"delta"`
	FinishReason *string     `json:"finish_reason"`
}

type ChatCompletionChunk struct {
	ID      string                      `json:"id"`
	Object  string                      `json:"object"`
	Created int64                       `json:"created"`
	Model   string                      `json:"model"`
	Choices []ChatCompletionChunkChoice `json:"choices"`
}

func HandleChatCompletions(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	var req ChatCompletionRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, fmt.Sprintf("Bad request: %v", err), http.StatusBadRequest)
		return
	}

	modelName := req.Model
	if modelName == "" {
		modelName = rkllm.GetDefaultModelName()
	}
	resolvedModel := rkllm.GetRKLLMModelPath(modelName)

	if len(req.Messages) == 0 {
		http.Error(w, "Bad request: 'messages' cannot be empty", http.StatusBadRequest)
		return
	}

	var history []rkllm.Message
	for i, m := range req.Messages {
		role := strings.ToLower(strings.TrimSpace(m.Role))
		if role != "system" && role != "user" && role != "assistant" {
			http.Error(w, fmt.Sprintf("Bad request: invalid message role %q at index %d (expected system, user, or assistant)", m.Role, i), http.StatusBadRequest)
			return
		}
		if strings.TrimSpace(m.Content) == "" && role != "assistant" {
			http.Error(w, fmt.Sprintf("Bad request: empty message content at index %d", i), http.StatusBadRequest)
			return
		}
		history = append(history, rkllm.Message{
			Role:    role,
			Content: m.Content,
		})
	}

	completionID := fmt.Sprintf("chatcmpl-%d", time.Now().UnixNano())
	created := time.Now().Unix()

	if req.Stream {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.Header().Set("Connection", "keep-alive")

		flusher, ok := w.(http.Flusher)
		if !ok {
			http.Error(w, "Streaming unsupported", http.StatusInternalServerError)
			return
		}

		ch := make(chan rkllm.StreamMessage, 100)
		go rkllm.StreamRKLLM(r.Context(), resolvedModel, history, ch)

		for sm := range ch {
			if sm.Err != nil {
				errChunk := map[string]any{
					"error": map[string]any{
						"message": sm.Err.Error(),
						"type":    "server_error",
					},
				}
				if data, err := json.Marshal(errChunk); err == nil {
					_, _ = fmt.Fprintf(w, "data: %s\n\n", string(data))
					flusher.Flush()
				}
				break
			}
			chunk := ChatCompletionChunk{
				ID:      completionID,
				Object:  "chat.completion.chunk",
				Created: created,
				Model:   modelName,
				Choices: []ChatCompletionChunkChoice{
					{
						Index: 0,
						Delta: ChatMessage{
							Role:    "assistant",
							Content: sm.Content,
						},
						FinishReason: nil,
					},
				},
			}
			if sm.Done {
				reason := "stop"
				chunk.Choices[0].FinishReason = &reason
			}

			data, err := json.Marshal(chunk)
			if err == nil {
				_, _ = fmt.Fprintf(w, "data: %s\n\n", string(data))
				flusher.Flush()
			}
			if sm.Done {
				break
			}
		}
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
		flusher.Flush()
		return
	}

	// Non-streaming response using RunRKLLMSummary
	fullText, err := rkllm.RunRKLLMSummary(resolvedModel, history)
	if err != nil {
		http.Error(w, fmt.Sprintf("Inference error: %v", err), http.StatusInternalServerError)
		return
	}

	// Clean up summary header if returned by run summary helper
	responseContent := strings.TrimSpace(fullText)

	resp := ChatCompletionResponse{
		ID:      completionID,
		Object:  "chat.completion",
		Created: created,
		Model:   modelName,
		Choices: []ChatCompletionResponseChoice{
			{
				Index: 0,
				Message: ChatMessage{
					Role:    "assistant",
					Content: responseContent,
				},
				FinishReason: "stop",
			},
		},
	}

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(resp)
}
