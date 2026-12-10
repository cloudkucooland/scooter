package rknn

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

const schedulerTraceDirEnv = "RKNN_SCHEDULER_TRACE_DIR"

type schedulerTraceMetadata struct {
	Step       int    `json:"step"`
	Timestep   int    `json:"timestep"`
	Steps      int    `json:"steps"`
	Elements   int    `json:"elements"`
	NoiseUsed  bool   `json:"noise_used"`
	NoiseDType string `json:"noise_dtype"`
}

func (p *Pipeline) stepSchedulerInto(dst, modelOutput []float32, timestep int, sample []float32) ([]float32, error) {
	if p.Sched == nil {
		return nil, fmt.Errorf("scheduler is not initialized")
	}

	traceDir := strings.TrimSpace(os.Getenv(schedulerTraceDirEnv))
	if traceDir == "" {
		return p.Sched.StepInto(dst, modelOutput, timestep, sample), nil
	}
	if p.Sched.Mode != "lcm" {
		return nil, fmt.Errorf("%s only supports the LCM scheduler, got %q", schedulerTraceDirEnv, p.Sched.Mode)
	}

	step := p.Sched.stepIndex
	prefix := filepath.Join(traceDir, fmt.Sprintf("step-%02d", step))
	sampleBefore := append([]float32(nil), sample...)
	modelOutputBefore := append([]float32(nil), modelOutput...)
	noise := p.Sched.nextLCMNoise(len(sample))
	metadata := schedulerTraceMetadata{
		Step:       step,
		Timestep:   timestep,
		Steps:      p.Sched.Steps,
		Elements:   len(sample),
		NoiseUsed:  len(noise) != 0,
		NoiseDType: "float32",
	}

	for name, tensor := range map[string][]float32{
		"sample":       sampleBefore,
		"model_output": modelOutputBefore,
		"noise":        noise,
	} {
		path := prefix + "_" + name + ".bin"
		if err := SaveFloat32Bin(path, tensor); err != nil {
			return nil, fmt.Errorf("save scheduler trace %s: %w", path, err)
		}
	}

	next := p.Sched.stepIntoWithNoise(dst, modelOutput, timestep, sample, noise)
	nextPath := prefix + "_next_sample.bin"
	if err := SaveFloat32Bin(nextPath, next); err != nil {
		return nil, fmt.Errorf("save scheduler trace %s: %w", nextPath, err)
	}

	metadataPath := prefix + ".json"
	metadataBytes, err := json.MarshalIndent(metadata, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("marshal scheduler trace metadata: %w", err)
	}
	if err := os.WriteFile(metadataPath, metadataBytes, 0o644); err != nil {
		return nil, fmt.Errorf("save scheduler trace %s: %w", metadataPath, err)
	}
	return next, nil
}
