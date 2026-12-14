package rknn

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// CheckSynchronizationIssues inspects the loaded submodels of the pipeline to verify
// whether models were converted with single_core_mode enabled and checks for potential
// NPU multi-core synchronization issues / artifacts.
func (p *Pipeline) CheckSynchronizationIssues() ([]string, error) {
	if p == nil {
		return nil, fmt.Errorf("pipeline is nil")
	}

	var warnings []string
	submodels := map[string]string{
		"unet":        p.UNetModelPath,
		"vae_decoder": p.VAEModelPath,
	}
	if !p.IsSD15 {
		submodels["text_encoder"] = filepath.Join(p.ModelDir, "text_encoder", "model.rknn")
		submodels["text_encoder_2"] = filepath.Join(p.ModelDir, "text_encoder_2", "model.rknn")
	} else {
		submodels["text_encoder"] = filepath.Join(p.ModelDir, "text_encoder", "model.rknn")
	}

	for name, path := range submodels {
		if path == "" {
			continue
		}
		if _, err := os.Stat(path); err != nil {
			continue
		}
		ctx, err := p.openSubmodelByName(path)
		if err != nil {
			warnings = append(warnings, fmt.Sprintf("%s (%s): failed to open context for sync check: %v", name, path, err))
			continue
		}
		customStr, queryErr := ctx.QueryCustomString()
		_ = ctx.Close()

		if queryErr == nil && customStr != "" {
			lower := strings.ToLower(customStr)
			if strings.Contains(lower, "single_core_mode") && (strings.Contains(lower, "false") || strings.Contains(lower, "0")) {
				warnings = append(warnings, fmt.Sprintf("%s (%s): compiled without single_core_mode=True; multi-core execution (e.g. RKNN_NPU_CORE_0_1_2) may cause synchronization artifacts (banding, grid noise). Recommend recompiling with single_core_mode=True.", name, path))
			}
		} else {
			if name == "vae_decoder" || name == "unet" {
				warnings = append(warnings, fmt.Sprintf("%s (%s): unable to query model conversion custom string; ensure model was compiled with single_core_mode=True to prevent NPU multi-core synchronization artifacts.", name, path))
			}
		}
	}

	return warnings, nil
}

func (p *Pipeline) openSubmodelByName(path string) (*RKNNContext, error) {
	ctx := &RKNNContext{}
	if err := ctx.Init(path); err != nil {
		return nil, err
	}
	return ctx, nil
}
