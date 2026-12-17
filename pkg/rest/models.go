package rest

import (
	"encoding/json"
	"net/http"
	"time"

	"codeberg.org/indievisible/scooter/pkg/rkllm"
	"codeberg.org/indievisible/scooter/pkg/rknn"
)

type ModelObject struct {
	ID      string `json:"id"`
	Object  string `json:"object"`
	Created int64  `json:"created"`
	OwnedBy string `json:"owned_by"`
}

type ModelListResponse struct {
	Object string        `json:"object"`
	Data   []ModelObject `json:"data"`
}

func HandleListModels(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	var models []ModelObject
	now := time.Now().Unix()

	// Add RKLLM models
	llmModels := rkllm.ListRKLLMModels()
	for _, m := range llmModels {
		models = append(models, ModelObject{
			ID:      m,
			Object:  "model",
			Created: now,
			OwnedBy: "scooter-rk3588",
		})
	}
	if len(llmModels) == 0 {
		models = append(models, ModelObject{
			ID:      rkllm.GetDefaultModelName(),
			Object:  "model",
			Created: now,
			OwnedBy: "scooter-rk3588",
		})
	}

	// Add RKNN default model
	models = append(models, ModelObject{
		ID:      rknn.GetRKNNModelPath("lcm-ssd-1b-rknn"),
		Object:  "model",
		Created: now,
		OwnedBy: "scooter-rk3588-rknn",
	})

	resp := ModelListResponse{
		Object: "list",
		Data:   models,
	}

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(resp)
}
