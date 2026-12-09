package rknn

import (
	"context"
	"os"
	"testing"
)

func TestSDXLDiagnostics(t *testing.T) {
	modelDir := os.Getenv("SDXL_MODEL_DIR")
	if modelDir == "" {
		t.Skip("set SDXL_MODEL_DIR to run RKNN hardware diagnostics")
	}

	tok, err := NewTokenizer(modelDir+"/tokenizer/vocab.json", modelDir+"/tokenizer/merges.txt")
	if err != nil {
		t.Fatal(err)
	}

	p, err := LoadPipeline(modelDir, tok, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()

	if err := p.DumpSubmodelIO(); err != nil {
		t.Fatal(err)
	}

	if _, err := p.GenerateWithDiagnostics(context.Background(), "a fairy with glowing wings in a forest", 42, "/export/data/3588-debugging/sdxl_diag"); err != nil {
		t.Fatal(err)
	}
}
