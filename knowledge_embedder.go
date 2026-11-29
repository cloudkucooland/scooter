package main

import (
	"log"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"codeberg.org/indievisible/scooter/pkg/config"
	"codeberg.org/indievisible/scooter/pkg/knowledge"
	"codeberg.org/indievisible/scooter/pkg/rknn"
)

var (
	knowledgeEmbedderOnce sync.Once
	knowledgeEmbedder     knowledge.Embedder
	knowledgeEmbedderErr  error
)

// getKnowledgeEmbedder enables local embeddings when a model directory is
// configured or the standard BGE-M3 model directory exists. With no model
// installed, ingestion continues with lexical indexing only.
func getKnowledgeEmbedder() (knowledge.Embedder, error) {
	knowledgeEmbedderOnce.Do(func() {
		modelDir := strings.TrimSpace(config.GetBGEM3ModelDir())
		if modelDir == "" {
			if cfgDir := strings.TrimSpace(config.LoadConfig().RKNNModelsDir); cfgDir != "" {
				directModel := filepath.Join(cfgDir, "bge-m3_dynamic.rknn")
				nestedDir := filepath.Join(cfgDir, rknn.BGEModelName)
				nestedModel := filepath.Join(nestedDir, "bge-m3_dynamic.rknn")
				if _, err := os.Stat(directModel); err == nil {
					modelDir = cfgDir
				} else if _, err := os.Stat(nestedModel); err == nil {
					modelDir = nestedDir
				} else {
					modelDir = nestedDir
				}
			}
		}
		if modelDir == "" {
			home, err := os.UserHomeDir()
			if err != nil {
				knowledgeEmbedderErr = err
				return
			}
			modelDir = filepath.Join(home, "rknn-models", rknn.BGEModelName)
		}
		if _, err := os.Stat(filepath.Join(modelDir, "bge-m3_dynamic.rknn")); err != nil {
			log.Printf("BGE-M3 model not found at %s; using lexical-only knowledge search", modelDir)
			return
		}
		embedder, err := rknn.NewBGEEmbedder(modelDir)
		if err != nil {
			log.Printf("BGE-M3 model initialization failed at %s (%v); falling back to lexical-only knowledge search", modelDir, err)
			knowledgeEmbedder = nil
			knowledgeEmbedderErr = nil
			return
		}
		knowledgeEmbedder = embedder
		knowledgeEmbedderErr = nil
	})
	return knowledgeEmbedder, knowledgeEmbedderErr
}
