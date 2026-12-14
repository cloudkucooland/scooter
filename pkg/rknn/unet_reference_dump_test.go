package rknn

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func TestDumpSDXLUNetReference(t *testing.T) {
	dir := t.TempDir()
	p := &Pipeline{
		ModelDir:      "/models/test",
		UNetModelPath: "/models/test/unet/model.rknn",
		GuidanceScale: 1.5,
		Sched:         &Scheduler{stepIndex: 1},
	}
	inputs := []TensorAttr{
		makeTestTensorAttr(0, "sample", RKNN_TENSOR_FLOAT16, 1, 4, 2, 2),
		makeTestTensorAttr(1, "timestep", RKNN_TENSOR_FLOAT16, 1),
		makeTestTensorAttr(2, "encoder_hidden_states", RKNN_TENSOR_FLOAT16, 1, 77, 2048),
		makeTestTensorAttr(3, "text_embeds", RKNN_TENSOR_FLOAT16, 1, 1280),
		makeTestTensorAttr(4, "time_ids", RKNN_TENSOR_FLOAT16, 1, 6),
	}
	outputs := []TensorAttr{makeTestTensorAttr(0, "out_sample", RKNN_TENSOR_FLOAT16, 1, 4, 2, 2)}
	binding := sdxlUNetInputBinding{
		sampleIdx:              0,
		timestepIdx:            1,
		encoderHiddenStatesIdx: 2,
		textEmbedsIdx:          3,
		timeIDsIdx:             4,
		timestepCondIdx:        -1,
	}
	sample := []float32{1, 2, 3, 4}
	embeds := []float32{5}
	pooled := []float32{6}
	timeIDs := []float32{1024, 1024, 0, 0, 1024, 1024}
	output := []float32{7, 8, 9, 10}

	if err := dumpSDXLUNetReference(dir, p, inputs, outputs, binding, sample, 999, embeds, pooled, nil, timeIDs, output, 2, 2); err != nil {
		t.Fatal(err)
	}

	for name, want := range map[string][]float32{
		"sample_nchw.f32":           sample,
		"encoder_hidden_states.f32": embeds,
		"text_embeds.f32":           pooled,
		"time_ids.f32":              timeIDs,
		"rknn_output_nchw.f32":      output,
	} {
		got, err := LoadFloat32Bin(filepath.Join(dir, name))
		if err != nil {
			t.Fatalf("load %s: %v", name, err)
		}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("%s = %v, want %v", name, got, want)
		}
	}

	metadataBytes, err := os.ReadFile(filepath.Join(dir, "metadata.json"))
	if err != nil {
		t.Fatal(err)
	}
	var metadata unetReferenceDumpMetadata
	if err := json.Unmarshal(metadataBytes, &metadata); err != nil {
		t.Fatal(err)
	}
	if metadata.Timestep != 999 || metadata.LatentHeight != 2 || metadata.LatentWidth != 2 {
		t.Errorf("unexpected dump metadata: %+v", metadata)
	}
	if metadata.InputTypes["sample"] != "FLOAT16" || metadata.HasTimestepCond {
		t.Errorf("unexpected input metadata: %+v", metadata)
	}
}
