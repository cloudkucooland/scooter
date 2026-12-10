package rknn

import (
	"image"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"unsafe"
)

func TestCABIStructLayouts(t *testing.T) {
	if got := unsafe.Sizeof(InputOutputNum{}); got != 8 {
		t.Errorf("InputOutputNum size = %d, want 8", got)
	}
	if got := unsafe.Sizeof(Input{}); got != 32 {
		t.Errorf("Input size = %d, want 32", got)
	}
	if got := unsafe.Offsetof(Input{}.Buf); got != 8 {
		t.Errorf("Input.Buf offset = %d, want 8", got)
	}
	if got := unsafe.Sizeof(Output{}); got != 24 {
		t.Errorf("Output size = %d, want 24", got)
	}
	if got := unsafe.Offsetof(Output{}.Index); got != 4 {
		t.Errorf("Output.Index offset = %d, want 4", got)
	}
	if got := unsafe.Offsetof(Output{}.Buf); got != 8 {
		t.Errorf("Output.Buf offset = %d, want 8", got)
	}
	if got := unsafe.Sizeof(TensorAttr{}); got != 376 {
		t.Errorf("TensorAttr size = %d, want 376", got)
	}
	if got := unsafe.Sizeof(TensorMem{}); got != 40 {
		t.Errorf("TensorMem size = %d, want 40", got)
	}
}

func TestSchedulerMath(t *testing.T) {
	lcm := NewScheduler(4, "lcm")
	wantSteps := []int{999, 759, 499, 259}
	for i, want := range wantSteps {
		got, ok := lcm.NextTimestep()
		if !ok || got != want {
			t.Fatalf("step %d: got (%d, %v), want (%d, true)", i, got, ok, want)
		}
		sample := []float32{1.0, -1.0, 0.5, -0.5}
		eps := []float32{0.0, 0.0, 0.0, 0.0}
		next := lcm.Step(eps, got, sample)
		for j, v := range next {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("step %d produced invalid value at %d: %v", i, j, v)
			}
		}
	}
	if _, ok := lcm.NextTimestep(); ok {
		t.Error("expected NextTimestep to return false after 4 steps")
	}
}

func TestLCMSchedulerDefaultStepSchedule(t *testing.T) {
	lcm := NewScheduler(5, "lcm")
	wantSteps := []int{999, 799, 599, 399, 199}
	for i, want := range wantSteps {
		if got := lcm.Timesteps[i]; got != want {
			t.Errorf("step %d = %d, want %d", i, got, want)
		}
	}
}

func TestLCMSchedulerDiffusersReference(t *testing.T) {
	schedules := map[int][]int{
		1: {999},
		4: {999, 759, 499, 259},
		5: {999, 799, 599, 399, 199},
		8: {999, 879, 759, 639, 499, 379, 259, 139},
	}
	for steps, want := range schedules {
		s := NewScheduler(steps, "lcm")
		if len(s.Timesteps) != len(want) {
			t.Fatalf("%d-step schedule has %d timesteps, want %d", steps, len(s.Timesteps), len(want))
		}
		for i := range want {
			if s.Timesteps[i] != want[i] {
				t.Errorf("%d-step schedule[%d] = %d, want %d", steps, i, s.Timesteps[i], want[i])
			}
		}
	}

	s := NewScheduler(4, "lcm")
	sample := []float32{0.2, -0.5, 1.0}
	modelOutput := []float32{0.1, -0.2, 0.3}
	noises := [][]float32{
		{-0.1114671156, 0.1203629449, -0.3696345091},
		{-0.2404179722, -1.196924329, 0.2092693597},
		{-0.9723550081, -0.7550454736, 0.323902756},
		nil,
	}
	want := [][]float32{
		{0.2269903123, -0.8885657787, 1.985580087},
		{0.09462013841, -2.6173594, 4.083250999},
		{-0.552993834, -4.211190701, 6.086736202},
		{-0.7531554699, -5.043770313, 7.282263756},
	}

	maxDiff := 0.0
	for i, timestep := range s.Timesteps {
		next := s.stepLCMIntoWithNoise(make([]float32, len(sample)), modelOutput, timestep, sample, noises[i])
		s.stepIndex++
		for j := range next {
			diff := math.Abs(float64(next[j] - want[i][j]))
			if diff > maxDiff {
				maxDiff = diff
			}
			if diff > 2e-5 {
				t.Errorf("step %d output[%d] = %.9g, want %.9g (abs diff %.3g)", i, j, next[j], want[i][j], diff)
			}
		}
		sample = next
	}
	t.Logf("Diffusers reference maximum absolute error: %.3g", maxDiff)
}

func TestCLIPTokenizer(t *testing.T) {
	modelDir := os.Getenv("RKNN_MODEL_DIR")
	if modelDir == "" {
		t.Skip("set RKNN_MODEL_DIR to run CLIP tokenizer test with vocab.json and merges.txt")
	}

	vocabPath := filepath.Join(modelDir, "tokenizer", "vocab.json")
	mergesPath := filepath.Join(modelDir, "tokenizer", "merges.txt")
	tok, err := NewTokenizer(vocabPath, mergesPath)
	if err != nil {
		t.Fatalf("NewTokenizer failed: %v", err)
	}

	fixtures := []struct {
		text  string
		want1 []int32
		want2 []int32
	}{
		{
			text:  "a photo of a cat",
			want1: []int32{49406, 320, 1125, 539, 320, 2368, 49407},
			want2: []int32{49406, 320, 1125, 539, 320, 2368, 49407},
		},
		{
			text:  "I'm testing, isn't it?",
			want1: []int32{49406, 328, 880, 4967, 267, 2923, 713, 585, 286, 49407},
			want2: []int32{49406, 328, 880, 4967, 267, 2923, 713, 585, 286, 49407},
		},
		{
			text:  "Café — 東京!",
			want1: []int32{49406, 15304, 2005, 48338, 21078, 361, 256, 49407},
			want2: []int32{49406, 15304, 2005, 48338, 21078, 361, 0, 49407},
		},
	}
	for _, fixture := range fixtures {
		t.Run(fixture.text, func(t *testing.T) {
			ids1, ids2 := tok.EncodeDual(fixture.text)
			for i, want := range fixture.want1 {
				if ids1[i] != want {
					t.Errorf("ids1[%d] = %d, want %d", i, ids1[i], want)
				}
			}
			for i, want := range fixture.want2 {
				if ids2[i] != want {
					t.Errorf("ids2[%d] = %d, want %d", i, ids2[i], want)
				}
			}
		})
	}
	ids1, ids2 := tok.EncodeDual("a photo of a cat")
	if ids1[76] != 49407 {
		t.Errorf("ids1[76] pad = %d, want 49407", ids1[76])
	}
	if ids2[76] != 0 {
		t.Errorf("ids2[76] pad = %d, want 0", ids2[76])
	}
}

func TestInspectRKNNModels(t *testing.T) {
	modelDir := os.Getenv("RKNN_MODEL_DIR")
	if modelDir == "" {
		t.Skip("set RKNN_MODEL_DIR to inspect compiled .rknn tensor signatures on NPU")
	}

	submodels := []string{"text_encoder", "text_encoder_2", "unet", "vae_decoder"}
	for _, sub := range submodels {
		path := filepath.Join(modelDir, sub, "model.rknn")
		if _, err := os.Stat(path); err != nil {
			t.Logf("skipping %s: %v", sub, err)
			continue
		}

		var ctx RKNNContext
		if err := ctx.Init(path); err != nil {
			t.Fatalf("%s Init failed: %v", sub, err)
		}
		inputs, outputs, err := ctx.QueryIO()
		_ = ctx.Close()
		if err != nil {
			t.Fatalf("%s QueryIO failed: %v", sub, err)
		}
		if len(inputs) == 0 {
			t.Errorf("%s has no input tensors", sub)
		}
		if len(outputs) == 0 {
			t.Errorf("%s has no output tensors", sub)
		}

		t.Logf("=== %s ===", sub)
		for _, in := range inputs {
			name := strings.TrimRight(string(in.Name[:]), "\x00")
			t.Logf("  IN  [%d] %q dims=%v type=%d fmt=%d size=%d", in.Index, name, in.Dims[:in.NDims], in.Type, in.Fmt, in.Size)
		}
		for _, out := range outputs {
			name := strings.TrimRight(string(out.Name[:]), "\x00")
			t.Logf("  OUT [%d] %q dims=%v type=%d fmt=%d size=%d", out.Index, name, out.Dims[:out.NDims], out.Type, out.Fmt, out.Size)
		}
	}
}

func TestGenerateImage(t *testing.T) {
	modelDir := os.Getenv("RKNN_MODEL_DIR")
	if modelDir == "" {
		t.Skip("set RKNN_MODEL_DIR to run end-to-end NPU image generation test")
	}

	tok, err := NewTokenizer(
		filepath.Join(modelDir, "tokenizer", "vocab.json"),
		filepath.Join(modelDir, "tokenizer", "merges.txt"),
	)
	if err != nil {
		t.Fatalf("NewTokenizer failed: %v", err)
	}

	pipe, err := LoadPipeline(modelDir, tok, 4)
	if err != nil {
		t.Fatalf("LoadPipeline failed: %v", err)
	}
	defer pipe.Close()

	img, err := pipe.Generate("a cinematic photo of a red scooter parked on a cobblestone street at sunset", 42)
	if err != nil {
		t.Fatalf("Generate failed: %v", err)
	}
	if got, want := img.Bounds(), (image.Rectangle{}); got == want {
		t.Fatal("Generate returned an empty image")
	}
	if img.Bounds().Dx() != pipe.Width || img.Bounds().Dy() != pipe.Height {
		t.Fatalf("generated image size = %dx%d, want %dx%d",
			img.Bounds().Dx(), img.Bounds().Dy(), pipe.Width, pipe.Height)
	}

	outPath := filepath.Join(os.TempDir(), "rknn_test_out.png")
	f, err := os.Create(outPath)
	if err != nil {
		t.Fatalf("create output file: %v", err)
	}
	defer f.Close()

	if err := png.Encode(f, img); err != nil {
		t.Fatalf("png encode: %v", err)
	}
	t.Logf("Saved %dx%d image to %s", img.Bounds().Dx(), img.Bounds().Dy(), outPath)
}
