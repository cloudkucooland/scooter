package rest

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestHandleListModels(t *testing.T) {
	req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	rec := httptest.NewRecorder()

	HandleListModels(rec, req)

	res := rec.Result()
	defer res.Body.Close()

	if res.StatusCode != http.StatusOK {
		t.Errorf("expected status 200, got %d", res.StatusCode)
	}

	var mlr ModelListResponse
	if err := json.NewDecoder(res.Body).Decode(&mlr); err != nil {
		t.Fatalf("failed to decode response: %v", err)
	}

	if mlr.Object != "list" {
		t.Errorf("expected object 'list', got %q", mlr.Object)
	}
	if len(mlr.Data) == 0 {
		t.Errorf("expected non-empty model list")
	}
}

func TestRouterCORSAndNotFound(t *testing.T) {
	handler := NewRouter()

	// Test CORS options request
	req := httptest.NewRequest(http.MethodOptions, "/v1/models", nil)
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)

	if rec.Result().StatusCode != http.StatusOK {
		t.Errorf("expected 200 for OPTIONS, got %d", rec.Result().StatusCode)
	}
	if rec.Header().Get("Access-Control-Allow-Origin") != "*" {
		t.Errorf("expected CORS header *")
	}

	// Test 404 for unknown route
	req404 := httptest.NewRequest(http.MethodGet, "/v1/unknown", nil)
	rec404 := httptest.NewRecorder()
	handler.ServeHTTP(rec404, req404)

	if rec404.Result().StatusCode != http.StatusNotFound {
		t.Errorf("expected 404 for unknown route, got %d", rec404.Result().StatusCode)
	}
}

func TestHandleChatCompletionsValidation(t *testing.T) {
	// Empty messages
	body := `{"messages": []}`
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(body))
	rec := httptest.NewRecorder()
	HandleChatCompletions(rec, req)
	if rec.Result().StatusCode != http.StatusBadRequest {
		t.Errorf("expected 400 for empty messages, got %d", rec.Result().StatusCode)
	}

	// Invalid role
	bodyInvalidRole := `{"messages": [{"role": "invalid", "content": "hello"}]}`
	req2 := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(bodyInvalidRole))
	rec2 := httptest.NewRecorder()
	HandleChatCompletions(rec2, req2)
	if rec2.Result().StatusCode != http.StatusBadRequest {
		t.Errorf("expected 400 for invalid role, got %d", rec2.Result().StatusCode)
	}
}
