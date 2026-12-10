package rknn

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func TestSchedulerTraceCapture(t *testing.T) {
	traceDir := t.TempDir()
	t.Setenv(schedulerTraceDirEnv, traceDir)

	p := &Pipeline{Sched: NewScheduler(2, "lcm")}
	originalSample := []float32{0.25, -0.5, 1}
	sample := append([]float32(nil), originalSample...)
	modelOutput := []float32{0.1, -0.2, 0.3}

	timestep, ok := p.Sched.NextTimestep()
	if !ok {
		t.Fatal("scheduler has no initial timestep")
	}
	next, err := p.stepSchedulerInto(sample, modelOutput, timestep, sample)
	if err != nil {
		t.Fatalf("stepSchedulerInto() error = %v", err)
	}
	for name, want := range map[string][]float32{
		"sample":       originalSample,
		"model_output": modelOutput,
		"next_sample":  next,
	} {
		got, err := LoadFloat32Bin(filepath.Join(traceDir, "step-00_"+name+".bin"))
		if err != nil {
			t.Fatalf("load %s trace: %v", name, err)
		}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("%s trace = %v, want %v", name, got, want)
		}
	}
	noise, err := LoadFloat32Bin(filepath.Join(traceDir, "step-00_noise.bin"))
	if err != nil {
		t.Fatalf("load noise trace: %v", err)
	}
	if len(noise) != len(sample) {
		t.Fatalf("noise trace has %d values, want %d", len(noise), len(sample))
	}
	var firstMetadata schedulerTraceMetadata
	metadataBytes, err := os.ReadFile(filepath.Join(traceDir, "step-00.json"))
	if err != nil {
		t.Fatalf("read first step metadata: %v", err)
	}
	if err := json.Unmarshal(metadataBytes, &firstMetadata); err != nil {
		t.Fatalf("parse first step metadata: %v", err)
	}
	if firstMetadata.Step != 0 || !firstMetadata.NoiseUsed || firstMetadata.Timestep != timestep {
		t.Errorf("first step metadata = %+v", firstMetadata)
	}

	timestep, ok = p.Sched.NextTimestep()
	if !ok {
		t.Fatal("scheduler has no final timestep")
	}
	_, err = p.stepSchedulerInto(sample, modelOutput, timestep, sample)
	if err != nil {
		t.Fatalf("final stepSchedulerInto() error = %v", err)
	}
	finalNoise, err := LoadFloat32Bin(filepath.Join(traceDir, "step-01_noise.bin"))
	if err != nil {
		t.Fatalf("load final noise trace: %v", err)
	}
	if len(finalNoise) != 0 {
		t.Fatalf("final noise trace has %d values, want none", len(finalNoise))
	}
}
