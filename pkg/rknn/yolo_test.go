package rknn

import (
	"context"
	"errors"
	"image"
	"image/color"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestVisionDetectReturnsCanceledContextBeforeAccessingImage(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	if _, err := (&YOLOPipeline{}).Detect(ctx, nil, 0, 0); !errors.Is(err, context.Canceled) {
		t.Fatalf("YOLO Detect error = %v, want context.Canceled", err)
	}
	if _, err := (&PosePipeline{}).Detect(ctx, nil, 0, 0); !errors.Is(err, context.Canceled) {
		t.Fatalf("Pose Detect error = %v, want context.Canceled", err)
	}
}

func TestVisionDetectRejectsNilAndEmptyImages(t *testing.T) {
	validInput := TensorAttr{NDims: 4, Fmt: RKNN_TENSOR_NCHW, Dims: [16]uint32{1, 3, 640, 640}}
	images := []struct {
		name string
		img  image.Image
	}{
		{name: "nil"},
		{name: "empty", img: image.NewRGBA(image.Rect(0, 0, 0, 10))},
	}
	for _, tc := range images {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := (&YOLOPipeline{ctx: &RKNNContext{}, inputs: []TensorAttr{validInput}, Width: 640, Height: 640}).Detect(context.Background(), tc.img, 0, 0); err == nil {
				t.Fatal("YOLO Detect() accepted invalid image")
			}
			if _, err := (&PosePipeline{ctx: &RKNNContext{}, inputs: []TensorAttr{validInput}, Width: 640, Height: 640}).Detect(context.Background(), tc.img, 0, 0); err == nil {
				t.Fatal("Pose Detect() accepted invalid image")
			}
		})
	}
}

func TestVisionDetectRejectsUnsupportedInputChannels(t *testing.T) {
	img := image.NewRGBA(image.Rect(0, 0, 32, 32))
	input := TensorAttr{NDims: 4, Fmt: RKNN_TENSOR_NHWC, Dims: [16]uint32{1, 640, 640, 1}}
	if _, _, err := validateVisionInput(img, []TensorAttr{input}, 640, 640); err == nil {
		t.Fatal("validateVisionInput() accepted a one-channel model input")
	}
}

func TestParseYOLODetectionsEmpty(t *testing.T) {
	dets := parseYOLODetections(nil, TensorAttr{}, 640, 640, 100, 100, 0.25, 0.45, COCOLabels[:])
	if len(dets) != 0 {
		t.Errorf("expected 0 detections for empty output, got %d", len(dets))
	}
}

func TestParseYOLODetectionsSynthetic(t *testing.T) {
	// 2 proposals, 5 channels (numClasses = 1)
	// Proposal 0: cx=320, cy=320, w=100, h=100, class0_logit=5.0
	// Proposal 1: cx=100, cy=100, w=50, h=50, class0_logit=-5.0 (low confidence)
	rawOut := make([]float32, 2*5)
	// Prop 0
	rawOut[0*5+0] = 320
	rawOut[0*5+1] = 320
	rawOut[0*5+2] = 100
	rawOut[0*5+3] = 100
	rawOut[0*5+4] = 5.0 // logit 5.0 -> sigmoid ~0.993
	// Prop 1
	rawOut[1*5+0] = 100
	rawOut[1*5+1] = 100
	rawOut[1*5+2] = 50
	rawOut[1*5+3] = 50
	rawOut[1*5+4] = -5.0 // logit -5.0 -> sigmoid ~0.006

	attr := TensorAttr{NDims: 2, Dims: [16]uint32{2, 5}}
	dets := parseYOLODetections(rawOut, attr, 640, 640, 640, 640, 0.25, 0.45, []string{"dog"})
	if len(dets) != 1 {
		t.Fatalf("expected 1 detection, got %d", len(dets))
	}
	if dets[0].Label != "dog" {
		t.Errorf("expected label dog, got %s", dets[0].Label)
	}
	if dets[0].Confidence < 0.99 {
		t.Errorf("expected confidence > 0.99, got %f", dets[0].Confidence)
	}
}

func TestParseYOLODetectionsRejectsMismatchedDimensions(t *testing.T) {
	tests := []struct {
		name   string
		attr   TensorAttr
		values []float32
	}{
		{name: "short row major", attr: TensorAttr{NDims: 2, Dims: [16]uint32{2, 5}}, values: make([]float32, 9)},
		{name: "long column major", attr: TensorAttr{NDims: 2, Dims: [16]uint32{5, 2}}, values: make([]float32, 11)},
		{name: "zero dimension", attr: TensorAttr{NDims: 2, Dims: [16]uint32{0, 5}}, values: make([]float32, 10)},
		{name: "rank exceeds dims capacity", attr: TensorAttr{NDims: 17}, values: make([]float32, 10)},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := parseYOLODetections(tt.values, tt.attr, 640, 640, 640, 640, 0.25, 0.45, nil); len(got) != 0 {
				t.Fatalf("got %d detections for malformed tensor", len(got))
			}
		})
	}
}

func TestParseMultiScaleYOLODetectionsSkipsTruncatedOutputs(t *testing.T) {
	outputs := make([][]float32, 12)
	outputs[0] = make([]float32, 10)    // too short for the 80x80x64 box distribution
	outputs[1] = make([]float32, 80*80) // class tensor is valid but box tensor is not
	outputs[2] = make([]float32, 80*80)
	if got := parseMultiScaleYOLODetections(outputs, 640, 640, 640, 640, 0.25, 0.45, COCOLabels[:]); len(got) != 0 {
		t.Fatalf("got %d detections for truncated multi-scale outputs", len(got))
	}
}

func TestApplyNMSOrdering(t *testing.T) {
	dets := []Detection{
		{ClassID: 0, Label: "person", Confidence: 0.5, X1: 0, Y1: 0, X2: 10, Y2: 10},
		{ClassID: 0, Label: "person", Confidence: 0.9, X1: 1, Y1: 1, X2: 11, Y2: 11},
	}
	filtered := applyNMS(dets, 0.5)
	if len(filtered) != 1 {
		t.Fatalf("expected 1 detection after NMS, got %d", len(filtered))
	}
	if filtered[0].Confidence != 0.9 {
		t.Errorf("expected highest confidence detection (0.9), got %f", filtered[0].Confidence)
	}
}

func TestPreprocessYOLOInputSynthetic(t *testing.T) {
	img := image.NewRGBA(image.Rect(0, 0, 320, 240))
	img.Set(100, 100, color.RGBA{R: 255, G: 0, B: 0, A: 255})

	tensor := preprocessYOLOInput(img, 640, 640, false)
	if len(tensor) != 640*640*3 {
		t.Errorf("expected tensor length %d, got %d", 640*640*3, len(tensor))
	}
}

func TestDrawPoseGuidanceOnImageFile(t *testing.T) {
	tmpDir := t.TempDir()
	inPath := filepath.Join(tmpDir, "input.png")
	outPath := filepath.Join(tmpDir, "output_guidance.png")

	img := image.NewRGBA(image.Rect(0, 0, 100, 100))
	f, err := os.Create(inPath)
	if err != nil {
		t.Fatalf("failed to create temp input image: %v", err)
	}
	if err := png.Encode(f, img); err != nil {
		f.Close()
		t.Fatalf("failed to encode temp input png: %v", err)
	}
	f.Close()

	res := &PoseResult{
		Detections: []PoseDetection{
			{
				ClassID:    0,
				Label:      "person",
				Confidence: 0.9,
				X1:         10,
				Y1:         10,
				X2:         50,
				Y2:         90,
				Keypoints: []Keypoint{
					{Index: 0, Label: "nose", X: 30, Y: 20, Confidence: 0.95},
					{Index: 5, Label: "left_shoulder", X: 20, Y: 40, Confidence: 0.90},
				},
			},
		},
	}

	drawn, err := DrawPoseGuidanceOnImageFile(inPath, res, outPath, 0.25)
	if err != nil {
		t.Fatalf("DrawPoseGuidanceOnImageFile error = %v", err)
	}
	if drawn != outPath {
		t.Errorf("expected output path %q, got %q", outPath, drawn)
	}

	if _, err := os.Stat(outPath); err != nil {
		t.Errorf("expected output file to exist: %v", err)
	}

	outFile, err := os.Open(outPath)
	if err != nil {
		t.Fatalf("open guidance image: %v", err)
	}
	got, _, err := image.Decode(outFile)
	_ = outFile.Close()
	if err != nil {
		t.Fatalf("decode guidance image: %v", err)
	}
	background := color.RGBAModel.Convert(got.At(70, 70)).(color.RGBA)
	if background == (color.RGBA{0, 0, 0, 255}) {
		t.Errorf("background pixel = %v, want random RGB noise", background)
	}
	nose := color.RGBAModel.Convert(got.At(30, 20)).(color.RGBA)
	if nose != (color.RGBA{0, 255, 0, 255}) {
		t.Errorf("nose keypoint pixel = %v, want green keypoint", nose)
	}
}

func TestParsePoseDetectionsRejectsInvalidOutputSizes(t *testing.T) {
	outputs := make([][]float32, 9)
	for i := range outputs {
		outputs[i] = []float32{float32(math.NaN())}
	}
	if got := parsePoseDetections(outputs, 640, 640, 640, 640, 0.25, 0.45); len(got) != 0 {
		t.Fatalf("parsePoseDetections() returned %d detections for truncated outputs", len(got))
	}
	if got := parsePoseDetections(outputs, 0, 640, 640, 640, 0.25, 0.45); len(got) != 0 {
		t.Fatalf("parsePoseDetections() returned detections for invalid model dimensions")
	}
}
