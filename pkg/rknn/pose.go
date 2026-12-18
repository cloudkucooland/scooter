package rknn

import (
	"context"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

var COCOKeypointLabels = [17]string{
	"nose", "left_eye", "right_eye", "left_ear", "right_ear",
	"left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
	"left_wrist", "right_wrist", "left_hip", "right_hip",
	"left_knee", "right_knee", "left_ankle", "right_ankle",
}

type Keypoint struct {
	Index      int     `json:"index"`
	Label      string  `json:"label"`
	X          float32 `json:"x"`
	Y          float32 `json:"y"`
	Confidence float32 `json:"confidence"`
}

type PoseDetection struct {
	ClassID    int        `json:"class_id"`
	Label      string     `json:"label"`
	Confidence float32    `json:"confidence"`
	X1         float32    `json:"x1"`
	Y1         float32    `json:"y1"`
	X2         float32    `json:"x2"`
	Y2         float32    `json:"y2"`
	Keypoints  []Keypoint `json:"keypoints"`
}

type PoseResult struct {
	ModelPath   string          `json:"model_path"`
	ImageWidth  int             `json:"image_width"`
	ImageHeight int             `json:"image_height"`
	Detections  []PoseDetection `json:"detections"`
	Summary     string          `json:"summary"`
}

type PosePipeline struct {
	ModelPath string
	ctx       *RKNNContext
	inputs    []TensorAttr
	outputs   []TensorAttr
	Width     int
	Height    int
}

func GetRKNNPoseModelPath(modelName string) string {
	clean := strings.TrimSpace(modelName)
	if clean == "" {
		clean = "yolov8s-pose.rknn"
	}
	if IsValidVisionModelFile(clean) {
		if abs, err := filepath.Abs(clean); err == nil {
			return abs
		}
		return clean
	}
	return GetRKNNVisionModelPath(clean)
}

func LoadPosePipeline(modelPath string) (*PosePipeline, error) {
	resolvedPath := GetRKNNPoseModelPath(modelPath)
	if resolvedPath == "" {
		resolvedPath = modelPath
	}
	if !filepath.IsAbs(resolvedPath) {
		if abs, err := filepath.Abs(resolvedPath); err == nil {
			resolvedPath = abs
		}
	}

	ctx := &RKNNContext{}
	if err := ctx.Init(resolvedPath); err != nil {
		return nil, fmt.Errorf("init pose model %s: %w", resolvedPath, err)
	}
	if err := ctx.SetCoreMask(RKNN_NPU_CORE_0_1_2); err != nil {
		_ = ctx.Close()
		return nil, fmt.Errorf("set core mask for pose model: %w", err)
	}

	inputs, outputs, err := ctx.QueryIO()
	if err != nil {
		_ = ctx.Close()
		return nil, fmt.Errorf("query pose IO: %w", err)
	}
	if len(inputs) == 0 || len(outputs) == 0 {
		_ = ctx.Close()
		return nil, fmt.Errorf("pose model %s has invalid IO tensors", resolvedPath)
	}

	in := inputs[0]
	var w, h int
	if in.Fmt == RKNN_TENSOR_NHWC {
		h = int(in.Dims[1])
		w = int(in.Dims[2])
	} else {
		h = int(in.Dims[2])
		w = int(in.Dims[3])
	}
	if w <= 0 || h <= 0 {
		w, h = 640, 640
	}

	return &PosePipeline{
		ModelPath: resolvedPath,
		ctx:       ctx,
		inputs:    inputs,
		outputs:   outputs,
		Width:     w,
		Height:    h,
	}, nil
}

func (pp *PosePipeline) Close() error {
	if pp.ctx != nil {
		err := pp.ctx.Close()
		pp.ctx = nil
		return err
	}
	return nil
}

func (pp *PosePipeline) DetectImageFile(ctx context.Context, imagePath string, confThreshold, iouThreshold float32) (*PoseResult, error) {
	f, err := os.Open(imagePath)
	if err != nil {
		return nil, fmt.Errorf("open image %s: %w", imagePath, err)
	}
	defer f.Close()

	img, _, err := image.Decode(f)
	if err != nil {
		return nil, fmt.Errorf("decode image %s: %w", imagePath, err)
	}
	return pp.Detect(ctx, img, confThreshold, iouThreshold)
}

func (pp *PosePipeline) Detect(ctx context.Context, img image.Image, confThreshold, iouThreshold float32) (*PoseResult, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if pp.ctx == nil {
		return nil, fmt.Errorf("pose pipeline closed")
	}
	imgW, imgH, err := validateVisionInput(img, pp.inputs, pp.Width, pp.Height)
	if err != nil {
		return nil, fmt.Errorf("invalid pose detection input: %w", err)
	}
	if confThreshold <= 0 {
		confThreshold = 0.25
	}
	if iouThreshold <= 0 {
		iouThreshold = 0.45
	}

	inputTensorData := preprocessYOLOInput(img, pp.Width, pp.Height, pp.inputs[0].Fmt == RKNN_TENSOR_NHWC)
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	outputs, _, err := runSubmodelZeroCopyContext(ctx, pp.ctx, func(mem *TensorMem, attr TensorAttr) error {
		return copyTensorFloat32ToMem(mem, attr, inputTensorData)
	})
	if err != nil {
		return nil, fmt.Errorf("pose inference failed: %w", err)
	}

	if len(outputs) == 0 {
		return nil, fmt.Errorf("pose model returned no output tensors")
	}

	detections := parsePoseDetections(outputs, pp.Width, pp.Height, imgW, imgH, confThreshold, iouThreshold)
	summary := formatPoseSummary(detections)

	return &PoseResult{
		ModelPath:   pp.ModelPath,
		ImageWidth:  imgW,
		ImageHeight: imgH,
		Detections:  detections,
		Summary:     summary,
	}, nil
}

func parsePoseDetections(outputs [][]float32, modelW, modelH, imgW, imgH int, confThresh, iouThresh float32) []PoseDetection {
	if len(outputs) == 0 || modelW <= 0 || modelH <= 0 || imgW <= 0 || imgH <= 0 {
		return nil
	}
	if math.IsNaN(float64(confThresh)) || math.IsInf(float64(confThresh), 0) || math.IsNaN(float64(iouThresh)) || math.IsInf(float64(iouThresh), 0) {
		return nil
	}
	if confThresh <= 0 {
		confThresh = 0.25
	}
	if iouThresh <= 0 {
		iouThresh = 0.45
	}

	if len(outputs) >= 9 {
		scales := []struct {
			boxIdx, clsIdx, kptIdx, stride, H, W int
		}{
			{0, 1, 2, 8, 80, 80},
			{3, 4, 5, 16, 40, 40},
			{6, 7, 8, 32, 20, 20},
		}
		if len(outputs) >= 12 {
			scales = []struct {
				boxIdx, clsIdx, kptIdx, stride, H, W int
			}{
				{0, 2, 3, 8, 80, 80},
				{4, 6, 7, 16, 40, 40},
				{8, 10, 11, 32, 20, 20},
			}
		}

		scaleFactor := float32(math.Min(float64(modelW)/float64(imgW), float64(modelH)/float64(imgH)))
		newW := float32(imgW) * scaleFactor
		newH := float32(imgH) * scaleFactor
		padX := (float32(modelW) - newW) / 2.0
		padY := (float32(modelH) - newH) / 2.0

		var detections []PoseDetection

		for _, sc := range scales {
			if sc.boxIdx >= len(outputs) || sc.clsIdx >= len(outputs) {
				continue
			}
			boxData := outputs[sc.boxIdx]
			clsData := outputs[sc.clsIdx]
			hw := sc.H * sc.W
			if len(boxData) < 64*hw || len(clsData) < hw {
				continue
			}
			var kptData []float32
			if sc.kptIdx < len(outputs) {
				kptData = outputs[sc.kptIdx]
				if len(kptData) < 51*hw {
					kptData = nil
				}
			}

			H, W, stride := sc.H, sc.W, sc.stride

			for y := 0; y < H; y++ {
				for x := 0; x < W; x++ {
					rawCls := clsData[y*W+x]
					score := 1.0 / (1.0 + float32(math.Exp(-float64(rawCls))))
					if score < confThresh {
						continue
					}

					l, t, r, b := decodeDFL(boxData, H, W, y, x)
					x1 := (float32(x) - l) * float32(stride)
					y1 := (float32(y) - t) * float32(stride)
					x2 := (float32(x) + r) * float32(stride)
					y2 := (float32(y) + b) * float32(stride)

					x1 = (x1 - padX) / scaleFactor
					y1 = (y1 - padY) / scaleFactor
					x2 = (x2 - padX) / scaleFactor
					y2 = (y2 - padY) / scaleFactor

					x1 = float32(math.Max(0, math.Min(float64(imgW), float64(x1))))
					y1 = float32(math.Max(0, math.Min(float64(imgH), float64(y1))))
					x2 = float32(math.Max(0, math.Min(float64(imgW), float64(x2))))
					y2 = float32(math.Max(0, math.Min(float64(imgH), float64(y2))))

					if x2 <= x1 || y2 <= y1 {
						continue
					}

					var kpts []Keypoint
					if len(kptData) >= 51*hw {
						for k := 0; k < 17; k++ {
							kxRaw := kptData[(k*3+0)*hw+y*W+x]
							kyRaw := kptData[(k*3+1)*hw+y*W+x]
							kcRaw := kptData[(k*3+2)*hw+y*W+x]
							kConf := 1.0 / (1.0 + float32(math.Exp(-float64(kcRaw))))

							kx := (float32(x) + 0.5 + kxRaw*2.0) * float32(stride)
							ky := (float32(y) + 0.5 + kyRaw*2.0) * float32(stride)
							kx = (kx - padX) / scaleFactor
							ky = (ky - padY) / scaleFactor

							kpts = append(kpts, Keypoint{
								Index:      k,
								Label:      COCOKeypointLabels[k],
								X:          kx,
								Y:          ky,
								Confidence: kConf,
							})
						}
					}

					detections = append(detections, PoseDetection{
						ClassID:    0,
						Label:      "person",
						Confidence: score,
						X1:         x1,
						Y1:         y1,
						X2:         x2,
						Y2:         y2,
						Keypoints:  kpts,
					})
				}
			}
		}

		return applyPoseNMS(detections, iouThresh)
	}

	return nil
}

func applyPoseNMS(detections []PoseDetection, iouThresh float32) []PoseDetection {
	if len(detections) <= 1 {
		return detections
	}
	sort.Slice(detections, func(i, j int) bool {
		return detections[i].Confidence > detections[j].Confidence
	})

	keep := make([]bool, len(detections))
	for i := range keep {
		keep[i] = true
	}

	for i := 0; i < len(detections); i++ {
		if !keep[i] {
			continue
		}
		for j := i + 1; j < len(detections); j++ {
			if !keep[j] {
				continue
			}
			if calculatePoseIoU(detections[i], detections[j]) > iouThresh {
				keep[j] = false
			}
		}
	}

	var filtered []PoseDetection
	for i, k := range keep {
		if k {
			filtered = append(filtered, detections[i])
		}
	}
	return filtered
}

func calculatePoseIoU(a, b PoseDetection) float32 {
	x1 := math.Max(float64(a.X1), float64(b.X1))
	y1 := math.Max(float64(a.Y1), float64(b.Y1))
	x2 := math.Min(float64(a.X2), float64(b.X2))
	y2 := math.Min(float64(a.Y2), float64(b.Y2))

	interW := math.Max(0, x2-x1)
	interH := math.Max(0, y2-y1)
	interArea := interW * interH

	areaA := (a.X2 - a.X1) * (a.Y2 - a.Y1)
	areaB := (b.X2 - b.X1) * (b.Y2 - b.Y1)
	unionArea := areaA + areaB - float32(interArea)

	if unionArea <= 0 {
		return 0
	}
	return float32(interArea) / unionArea
}

func formatPoseSummary(detections []PoseDetection) string {
	if len(detections) == 0 {
		return "No human poses detected."
	}
	var sb strings.Builder
	sb.WriteString(fmt.Sprintf("Detected %d human poses:\n", len(detections)))
	for _, d := range detections {
		sb.WriteString(fmt.Sprintf("- person (%.1f%% confidence) at [%.0f, %.0f, %.0f, %.0f] with %d keypoints\n",
			d.Confidence*100, d.X1, d.Y1, d.X2, d.Y2, len(d.Keypoints)))
		for _, kp := range d.Keypoints {
			if kp.Confidence > 0.25 {
				sb.WriteString(fmt.Sprintf("  • %s: (%.1f, %.1f) [conf: %.1f%%]\n", kp.Label, kp.X, kp.Y, kp.Confidence*100))
			}
		}
	}
	return sb.String()
}

var COCOSkeleton = [][2]string{
	{"left_ear", "left_eye"},
	{"left_eye", "nose"},
	{"nose", "right_eye"},
	{"right_eye", "right_ear"},
	{"left_shoulder", "right_shoulder"},
	{"left_shoulder", "left_elbow"},
	{"left_elbow", "left_wrist"},
	{"right_shoulder", "right_elbow"},
	{"right_elbow", "right_wrist"},
	{"left_shoulder", "left_hip"},
	{"right_shoulder", "right_hip"},
	{"left_hip", "right_hip"},
	{"left_hip", "left_knee"},
	{"left_knee", "left_ankle"},
	{"right_hip", "right_knee"},
	{"right_knee", "right_ankle"},
}

func drawLine(img *image.RGBA, x0, y0, x1, y1 int, col color.RGBA, thickness int) {
	dx := int(math.Abs(float64(x1 - x0)))
	dy := int(math.Abs(float64(y1 - y0)))
	sx := -1
	if x0 < x1 {
		sx = 1
	}
	sy := -1
	if y0 < y1 {
		sy = 1
	}
	err := dx - dy
	for {
		for t := -thickness / 2; t <= thickness/2; t++ {
			for u := -thickness / 2; u <= thickness/2; u++ {
				img.Set(x0+t, y0+u, col)
			}
		}
		if x0 == x1 && y0 == y1 {
			break
		}
		e2 := 2 * err
		if e2 > -dy {
			err -= dy
			x0 += sx
		}
		if e2 < dx {
			err += dx
			y0 += sy
		}
	}
}

func drawCircle(img *image.RGBA, cx, cy, radius int, col color.RGBA) {
	for y := -radius; y <= radius; y++ {
		for x := -radius; x <= radius; x++ {
			if x*x+y*y <= radius*radius {
				img.Set(cx+x, cy+y, col)
			}
		}
	}
}

func drawRect(img *image.RGBA, x1, y1, x2, y2 int, col color.RGBA, thickness int) {
	drawLine(img, x1, y1, x2, y1, col, thickness)
	drawLine(img, x2, y1, x2, y2, col, thickness)
	drawLine(img, x2, y2, x1, y2, col, thickness)
	drawLine(img, x1, y2, x1, y1, col, thickness)
}

func DrawPoseOnImageFile(imagePath string, res *PoseResult, outputPath string, minConf float32) (string, error) {
	f, err := os.Open(imagePath)
	if err != nil {
		return "", fmt.Errorf("open image %s: %w", imagePath, err)
	}
	defer f.Close()

	img, _, err := image.Decode(f)
	if err != nil {
		return "", fmt.Errorf("decode image %s: %w", imagePath, err)
	}

	bounds := img.Bounds()
	rgba := image.NewRGBA(bounds)
	draw.Draw(rgba, bounds, img, bounds.Min, draw.Src)

	if minConf <= 0 {
		minConf = 25.0
	} else if minConf <= 1.0 {
		minConf = minConf * 100.0
	}

	cyan := color.RGBA{0, 255, 255, 255}
	green := color.RGBA{0, 255, 0, 255}
	orange := color.RGBA{255, 160, 0, 255}

	for _, det := range res.Detections {
		x1, y1, x2, y2 := int(det.X1), int(det.Y1), int(det.X2), int(det.Y2)
		drawRect(rgba, x1, y1, x2, y2, orange, 2)

		kpMap := make(map[string]Keypoint)
		for _, kp := range det.Keypoints {
			kpMap[kp.Label] = kp
		}

		for _, pair := range COCOSkeleton {
			a, b := pair[0], pair[1]
			kpa, ok1 := kpMap[a]
			kpb, ok2 := kpMap[b]
			if ok1 && ok2 {
				confA := kpa.Confidence
				if confA <= 1.0 {
					confA *= 100.0
				}
				confB := kpb.Confidence
				if confB <= 1.0 {
					confB *= 100.0
				}
				if confA >= minConf && confB >= minConf {
					drawLine(rgba, int(kpa.X), int(kpa.Y), int(kpb.X), int(kpb.Y), cyan, 2)
				}
			}
		}

		for _, kp := range det.Keypoints {
			conf := kp.Confidence
			if conf <= 1.0 {
				conf *= 100.0
			}
			if conf >= minConf {
				drawCircle(rgba, int(kp.X), int(kp.Y), 4, green)
			}
		}
	}

	if outputPath == "" {
		ext := filepath.Ext(imagePath)
		stem := strings.TrimSuffix(filepath.Base(imagePath), ext)
		outputPath = filepath.Join(filepath.Dir(imagePath), stem+"_pose.png")
	}

	outF, err := os.Create(outputPath)
	if err != nil {
		return "", fmt.Errorf("create output image %s: %w", outputPath, err)
	}
	defer outF.Close()

	if err := png.Encode(outF, rgba); err != nil {
		return "", fmt.Errorf("encode png %s: %w", outputPath, err)
	}

	return outputPath, nil
}

func DrawPoseGuidanceOnImageFile(imagePath string, res *PoseResult, outputPath string, minConf float32) (string, error) {
	if res == nil {
		return "", fmt.Errorf("pose result is nil")
	}
	f, err := os.Open(imagePath)
	if err != nil {
		return "", fmt.Errorf("open image %s: %w", imagePath, err)
	}
	defer f.Close()

	img, _, err := image.Decode(f)
	if err != nil {
		return "", fmt.Errorf("decode image %s: %w", imagePath, err)
	}

	bounds := img.Bounds()
	rgba := image.NewRGBA(bounds)
	draw.Draw(rgba, bounds, &image.Uniform{C: color.Black}, image.Point{}, draw.Src)

	if minConf <= 0 {
		minConf = 25.0
	} else if minConf <= 1.0 {
		minConf = minConf * 100.0
	}

	cyan := color.RGBA{0, 255, 255, 255}
	green := color.RGBA{0, 255, 0, 255}
	orange := color.RGBA{255, 160, 0, 255}

	for _, det := range res.Detections {
		x1, y1 := clampPoseCoordinate(det.X1, bounds.Min.X, bounds.Max.X-1), clampPoseCoordinate(det.Y1, bounds.Min.Y, bounds.Max.Y-1)
		x2, y2 := clampPoseCoordinate(det.X2, bounds.Min.X, bounds.Max.X-1), clampPoseCoordinate(det.Y2, bounds.Min.Y, bounds.Max.Y-1)
		drawRect(rgba, x1, y1, x2, y2, orange, 2)

		kpMap := make(map[string]Keypoint)
		for _, kp := range det.Keypoints {
			kpMap[kp.Label] = kp
		}

		for _, pair := range COCOSkeleton {
			a, b := pair[0], pair[1]
			kpa, ok1 := kpMap[a]
			kpb, ok2 := kpMap[b]
			if ok1 && ok2 {
				confA := kpa.Confidence
				if confA <= 1.0 {
					confA *= 100.0
				}
				confB := kpb.Confidence
				if confB <= 1.0 {
					confB *= 100.0
				}
				if confA >= minConf && confB >= minConf {
					drawLine(rgba,
						clampPoseCoordinate(kpa.X, bounds.Min.X, bounds.Max.X-1),
						clampPoseCoordinate(kpa.Y, bounds.Min.Y, bounds.Max.Y-1),
						clampPoseCoordinate(kpb.X, bounds.Min.X, bounds.Max.X-1),
						clampPoseCoordinate(kpb.Y, bounds.Min.Y, bounds.Max.Y-1), cyan, 2)
				}
			}
		}

		for _, kp := range det.Keypoints {
			conf := kp.Confidence
			if conf <= 1.0 {
				conf *= 100.0
			}
			if conf >= minConf {
				drawCircle(rgba, clampPoseCoordinate(kp.X, bounds.Min.X, bounds.Max.X-1), clampPoseCoordinate(kp.Y, bounds.Min.Y, bounds.Max.Y-1), 4, green)
			}
		}
	}

	if outputPath == "" {
		ext := filepath.Ext(imagePath)
		stem := strings.TrimSuffix(filepath.Base(imagePath), ext)
		outputPath = filepath.Join(filepath.Dir(imagePath), stem+"_pose_guidance.png")
	}

	outF, err := os.Create(outputPath)
	if err != nil {
		return "", fmt.Errorf("create output image %s: %w", outputPath, err)
	}
	defer outF.Close()

	if err := png.Encode(outF, rgba); err != nil {
		return "", fmt.Errorf("encode png %s: %w", outputPath, err)
	}

	return outputPath, nil
}

func clampPoseCoordinate(value float32, minValue, maxValue int) int {
	if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
		return minValue
	}
	if value <= float32(minValue) {
		return minValue
	}
	if value >= float32(maxValue) {
		return maxValue
	}
	return int(value)
}
