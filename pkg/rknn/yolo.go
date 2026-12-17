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

	"codeberg.org/indievisible/scooter/pkg/config"
)

type Detection struct {
	ClassID    int     `json:"class_id"`
	Label      string  `json:"label"`
	Confidence float32 `json:"confidence"`
	X1         float32 `json:"x1"`
	Y1         float32 `json:"y1"`
	X2         float32 `json:"x2"`
	Y2         float32 `json:"y2"`
}

type DetectionResult struct {
	ModelPath   string      `json:"model_path"`
	ImageWidth  int         `json:"image_width"`
	ImageHeight int         `json:"image_height"`
	Detections  []Detection `json:"detections"`
	Summary     string      `json:"summary"`
}

type YOLOPipeline struct {
	ModelPath string
	ctx       *RKNNContext
	inputs    []TensorAttr
	outputs   []TensorAttr
	Width     int
	Height    int
	IsSegment bool
	Labels    []string
}

func GetRKNNYOLOModelPath(modelName string) string {
	clean := strings.TrimSpace(modelName)
	if clean == "" {
		clean = config.GetConfiguredRKNNYOLOModel()
	}
	if IsValidVisionModelFile(clean) {
		if abs, err := filepath.Abs(clean); err == nil {
			return abs
		}
		return clean
	}
	return GetRKNNVisionModelPath(clean)
}

func LoadYOLOPipeline(modelPath string) (*YOLOPipeline, error) {
	resolvedPath := GetRKNNYOLOModelPath(modelPath)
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
		return nil, fmt.Errorf("init YOLO model %s: %w", resolvedPath, err)
	}
	if err := ctx.SetCoreMask(RKNN_NPU_CORE_0_1_2); err != nil {
		_ = ctx.Close()
		return nil, fmt.Errorf("set core mask for YOLO model: %w", err)
	}

	inputs, outputs, err := ctx.QueryIO()
	if err != nil {
		_ = ctx.Close()
		return nil, fmt.Errorf("query YOLO IO: %w", err)
	}
	if len(inputs) == 0 || len(outputs) == 0 {
		_ = ctx.Close()
		return nil, fmt.Errorf("YOLO model %s has invalid IO tensors", resolvedPath)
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

	isSegment := len(outputs) > 1 || strings.Contains(strings.ToLower(resolvedPath), "seg")

	labels := make([]string, len(COCOLabels))
	copy(labels, COCOLabels[:])
	dir := filepath.Dir(resolvedPath)
	if lines, err := readLines(filepath.Join(dir, "labels.txt")); err == nil && len(lines) > 0 {
		labels = lines
	}

	return &YOLOPipeline{
		ModelPath: resolvedPath,
		ctx:       ctx,
		inputs:    inputs,
		outputs:   outputs,
		Width:     w,
		Height:    h,
		IsSegment: isSegment,
		Labels:    labels,
	}, nil
}

func (yp *YOLOPipeline) Close() error {
	if yp.ctx != nil {
		err := yp.ctx.Close()
		yp.ctx = nil
		return err
	}
	return nil
}

func (yp *YOLOPipeline) DetectImageFile(ctx context.Context, imagePath string, confThreshold, iouThreshold float32) (*DetectionResult, error) {
	f, err := os.Open(imagePath)
	if err != nil {
		return nil, fmt.Errorf("open image %s: %w", imagePath, err)
	}
	defer f.Close()

	img, _, err := image.Decode(f)
	if err != nil {
		return nil, fmt.Errorf("decode image %s: %w", imagePath, err)
	}
	return yp.Detect(ctx, img, confThreshold, iouThreshold)
}

func (yp *YOLOPipeline) Detect(ctx context.Context, img image.Image, confThreshold, iouThreshold float32) (*DetectionResult, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if yp.ctx == nil {
		return nil, fmt.Errorf("YOLO pipeline closed")
	}
	imgW, imgH, err := validateVisionInput(img, yp.inputs, yp.Width, yp.Height)
	if err != nil {
		return nil, fmt.Errorf("invalid YOLO detection input: %w", err)
	}
	if confThreshold <= 0 {
		confThreshold = 0.25
	}
	if iouThreshold <= 0 {
		iouThreshold = 0.45
	}

	inputTensorData := preprocessYOLOInput(img, yp.Width, yp.Height, yp.inputs[0].Fmt == RKNN_TENSOR_NHWC)
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	outputs, _, err := runSubmodelZeroCopyContext(ctx, yp.ctx, func(mem *TensorMem, attr TensorAttr) error {
		return copyTensorFloat32ToMem(mem, attr, inputTensorData)
	})
	if err != nil {
		return nil, fmt.Errorf("YOLO inference failed: %w", err)
	}

	if len(outputs) == 0 {
		return nil, fmt.Errorf("YOLO returned no output tensors")
	}

	var detections []Detection
	if len(outputs) >= 12 {
		detections = parseMultiScaleYOLODetections(outputs, yp.Width, yp.Height, imgW, imgH, confThreshold, iouThreshold, yp.Labels)
	} else {
		var outAttr TensorAttr
		if len(yp.outputs) > 0 {
			outAttr = yp.outputs[0]
		}
		detections = parseYOLODetections(outputs[0], outAttr, yp.Width, yp.Height, imgW, imgH, confThreshold, iouThreshold, yp.Labels)
	}

	summary := formatDetectionSummary(detections)

	return &DetectionResult{
		ModelPath:   yp.ModelPath,
		ImageWidth:  imgW,
		ImageHeight: imgH,
		Detections:  detections,
		Summary:     summary,
	}, nil
}

func validateVisionInput(img image.Image, inputs []TensorAttr, targetW, targetH int) (int, int, error) {
	if img == nil {
		return 0, 0, fmt.Errorf("image is nil")
	}
	bounds := img.Bounds()
	imgW, imgH := bounds.Dx(), bounds.Dy()
	if imgW <= 0 || imgH <= 0 {
		return 0, 0, fmt.Errorf("image has invalid dimensions %dx%d", imgW, imgH)
	}
	if targetW <= 0 || targetH <= 0 {
		return 0, 0, fmt.Errorf("model has invalid input dimensions %dx%d", targetW, targetH)
	}
	if len(inputs) == 0 {
		return 0, 0, fmt.Errorf("model has no input tensors")
	}
	in := inputs[0]
	if in.NDims != 4 {
		return 0, 0, fmt.Errorf("input tensor has unsupported rank %d; expected 4", in.NDims)
	}
	var channels, width, height int
	switch in.Fmt {
	case RKNN_TENSOR_NHWC:
		height, width, channels = int(in.Dims[1]), int(in.Dims[2]), int(in.Dims[3])
	case RKNN_TENSOR_NCHW:
		channels, height, width = int(in.Dims[1]), int(in.Dims[2]), int(in.Dims[3])
	default:
		return 0, 0, fmt.Errorf("input tensor has unsupported format %d", in.Fmt)
	}
	if channels != 3 {
		return 0, 0, fmt.Errorf("input tensor has %d channels; RGB input requires 3", channels)
	}
	if width <= 0 || height <= 0 || width != targetW || height != targetH {
		return 0, 0, fmt.Errorf("model input dimensions %dx%d do not match pipeline dimensions %dx%d", width, height, targetW, targetH)
	}
	return imgW, imgH, nil
}

func preprocessYOLOInput(img image.Image, targetW, targetH int, isNHWC bool) []float32 {
	if img == nil || targetW <= 0 || targetH <= 0 {
		return nil
	}
	bounds := img.Bounds()
	srcW := bounds.Dx()
	srcH := bounds.Dy()
	if srcW <= 0 || srcH <= 0 {
		return nil
	}

	scale := float32(math.Min(float64(targetW)/float64(srcW), float64(targetH)/float64(srcH)))
	newW := int(float32(srcW) * scale)
	newH := int(float32(srcH) * scale)

	padX := (targetW - newW) / 2
	padY := (targetH - newH) / 2

	plane := targetW * targetH
	tensor := make([]float32, plane*3)
	for i := range tensor {
		tensor[i] = 114.0 / 255.0
	}

	for y := 0; y < newH; y++ {
		for x := 0; x < newW; x++ {
			srcX := int(float32(x) / scale)
			srcY := int(float32(y) / scale)
			col := img.At(bounds.Min.X+srcX, bounds.Min.Y+srcY)
			r, g, b, _ := col.RGBA()
			rf := float32(r>>8) / 255.0
			gf := float32(g>>8) / 255.0
			bf := float32(b>>8) / 255.0

			dstX := x + padX
			dstY := y + padY
			if dstX >= 0 && dstX < targetW && dstY >= 0 && dstY < targetH {
				hw := dstY*targetW + dstX
				if isNHWC {
					idx := hw * 3
					tensor[idx+0] = rf
					tensor[idx+1] = gf
					tensor[idx+2] = bf
				} else {
					tensor[0*plane+hw] = rf
					tensor[1*plane+hw] = gf
					tensor[2*plane+hw] = bf
				}
			}
		}
	}
	return tensor
}

func parseYOLODetections(rawOut []float32, attr TensorAttr, modelW, modelH, imgW, imgH int, confThresh, iouThresh float32, labels []string) []Detection {
	if len(rawOut) == 0 || modelW <= 0 || modelH <= 0 || imgW <= 0 || imgH <= 0 {
		return nil
	}
	if attr.NDims > uint32(len(attr.Dims)) {
		return nil
	}

	numProposals := 8400
	numChannels := 0
	isRowMajor := false

	if attr.NDims >= 2 && attr.NDims <= uint32(len(attr.Dims)) {
		ndims := int(attr.NDims)
		d1, d2 := 0, 0
		if ndims == 2 {
			d1, d2 = int(attr.Dims[0]), int(attr.Dims[1])
		} else {
			d1, d2 = int(attr.Dims[ndims-2]), int(attr.Dims[ndims-1])
		}

		isKnownChannel := func(n int) bool {
			for _, ch := range []int{84, 116, 85, 6, 5} {
				if n == ch {
					return true
				}
			}
			return false
		}

		if d1 <= 0 || d2 <= 0 {
			return nil
		}
		if isKnownChannel(d2) || (d2 < 200 && d1 >= d2) {
			numProposals = d1
			numChannels = d2
			isRowMajor = true
		} else if isKnownChannel(d1) || (d1 < 200 && d2 >= d1) {
			numChannels = d1
			numProposals = d2
			isRowMajor = false
		}
	}
	if numChannels == 0 {
		if len(rawOut)%8400 == 0 {
			numProposals = 8400
			numChannels = len(rawOut) / 8400
			isRowMajor = false
		} else if len(rawOut)%84 == 0 {
			numProposals = len(rawOut) / 84
			numChannels = 84
			isRowMajor = true
		} else {
			for _, ch := range []int{84, 116, 85, 6, 5} {
				if ch > 0 && len(rawOut)%ch == 0 {
					numProposals = len(rawOut) / ch
					numChannels = ch
					isRowMajor = true
					break
				}
			}
			if numChannels == 0 {
				numProposals = 8400
				numChannels = len(rawOut) / 8400
			}
		}
	}

	if numProposals <= 0 || numChannels < 5 || numProposals > len(rawOut)/numChannels || numProposals*numChannels != len(rawOut) {
		return nil
	}

	numClasses := numChannels - 4
	if numChannels > 84 {
		numClasses = numChannels - 4 - 32 // YOLOv8-seg has 32 mask coefficients at the end
	}

	scale := float32(math.Min(float64(modelW)/float64(imgW), float64(modelH)/float64(imgH)))
	newW := float32(imgW) * scale
	newH := float32(imgH) * scale
	padX := (float32(modelW) - newW) / 2.0
	padY := (float32(modelH) - newH) / 2.0

	var detections []Detection

	for i := 0; i < numProposals; i++ {
		maxScore := float32(0.0)
		bestClass := -1
		for c := 4; c < 4+numClasses; c++ {
			var rawScore float32
			if isRowMajor {
				rawScore = rawOut[i*numChannels+c]
			} else {
				rawScore = rawOut[c*numProposals+i]
			}

			score := 1.0 / (1.0 + float32(math.Exp(-float64(rawScore))))
			if score > maxScore {
				maxScore = score
				bestClass = c - 4
			}
		}

		if maxScore < confThresh {
			continue
		}

		var cx, cy, w, h float32
		if isRowMajor {
			cx = rawOut[i*numChannels+0]
			cy = rawOut[i*numChannels+1]
			w = rawOut[i*numChannels+2]
			h = rawOut[i*numChannels+3]
		} else {
			cx = rawOut[0*numProposals+i]
			cy = rawOut[1*numProposals+i]
			w = rawOut[2*numProposals+i]
			h = rawOut[3*numProposals+i]
		}

		x1 := cx - w/2.0
		y1 := cy - h/2.0
		x2 := cx + w/2.0
		y2 := cy + h/2.0

		x1 = (x1 - padX) / scale
		y1 = (y1 - padY) / scale
		x2 = (x2 - padX) / scale
		y2 = (y2 - padY) / scale

		x1 = float32(math.Max(0, math.Min(float64(imgW), float64(x1))))
		y1 = float32(math.Max(0, math.Min(float64(imgH), float64(y1))))
		x2 = float32(math.Max(0, math.Min(float64(imgW), float64(x2))))
		y2 = float32(math.Max(0, math.Min(float64(imgH), float64(y2))))

		if x2 <= x1 || y2 <= y1 {
			continue
		}

		label := "unknown"
		if bestClass >= 0 && bestClass < len(labels) {
			label = labels[bestClass]
		}

		detections = append(detections, Detection{
			ClassID:    bestClass,
			Label:      label,
			Confidence: maxScore,
			X1:         x1,
			Y1:         y1,
			X2:         x2,
			Y2:         y2,
		})
	}

	return applyNMS(detections, iouThresh)
}

func applyNMS(detections []Detection, iouThresh float32) []Detection {
	if len(detections) <= 1 {
		return detections
	}

	byClass := make(map[int][]Detection)
	for _, d := range detections {
		byClass[d.ClassID] = append(byClass[d.ClassID], d)
	}

	var filtered []Detection
	for _, classDets := range byClass {
		sort.Slice(classDets, func(i, j int) bool {
			return classDets[i].Confidence > classDets[j].Confidence
		})

		keep := make([]bool, len(classDets))
		for i := range keep {
			keep[i] = true
		}

		for i := 0; i < len(classDets); i++ {
			if !keep[i] {
				continue
			}
			for j := i + 1; j < len(classDets); j++ {
				if !keep[j] {
					continue
				}
				if calculateIoU(classDets[i], classDets[j]) > iouThresh {
					keep[j] = false
				}
			}
		}

		for i, k := range keep {
			if k {
				filtered = append(filtered, classDets[i])
			}
		}
	}

	sort.Slice(filtered, func(i, j int) bool {
		return filtered[i].Confidence > filtered[j].Confidence
	})

	return filtered
}

func calculateIoU(a, b Detection) float32 {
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

func formatDetectionSummary(detections []Detection) string {
	if len(detections) == 0 {
		return "No objects detected."
	}
	var sb strings.Builder
	sb.WriteString(fmt.Sprintf("Detected %d objects:\n", len(detections)))
	for _, d := range detections {
		sb.WriteString(fmt.Sprintf("- %s (%.1f%% confidence) at [%.0f, %.0f, %.0f, %.0f]\n",
			d.Label, d.Confidence*100, d.X1, d.Y1, d.X2, d.Y2))
	}
	return sb.String()
}

func parseMultiScaleYOLODetections(outputs [][]float32, modelW, modelH, imgW, imgH int, confThresh, iouThresh float32, labels []string) []Detection {
	if modelW <= 0 || modelH <= 0 || imgW <= 0 || imgH <= 0 {
		return nil
	}
	scales := []struct {
		boxIdx, clsIdx, objIdx, stride, H, W int
	}{
		{0, 1, 2, 8, 80, 80},
		{4, 5, 6, 16, 40, 40},
		{8, 9, 10, 32, 20, 20},
	}

	scaleFactor := float32(math.Min(float64(modelW)/float64(imgW), float64(modelH)/float64(imgH)))
	newW := float32(imgW) * scaleFactor
	newH := float32(imgH) * scaleFactor
	padX := (float32(modelW) - newW) / 2.0
	padY := (float32(modelH) - newH) / 2.0

	var detections []Detection
	var highestScore float32

	for _, sc := range scales {
		if sc.boxIdx >= len(outputs) || sc.clsIdx >= len(outputs) {
			continue
		}
		boxData := outputs[sc.boxIdx]
		clsData := outputs[sc.clsIdx]
		var objData []float32
		if sc.objIdx < len(outputs) {
			objData = outputs[sc.objIdx]
		}

		H, W, stride := sc.H, sc.W, sc.stride
		spatial := H * W
		if len(boxData) < 4*16*spatial || len(clsData) == 0 || len(clsData)%spatial != 0 {
			continue
		}
		if len(objData) != 0 && len(objData) < spatial {
			continue
		}
		numClasses := len(clsData) / spatial
		if numClasses > len(labels) {
			numClasses = len(labels)
		}
		if numClasses == 0 {
			continue
		}

		for y := 0; y < H; y++ {
			for x := 0; x < W; x++ {
				objScore := float32(1.0)
				if len(objData) >= H*W {
					rawObj := objData[y*W+x]
					objScore = 1.0 / (1.0 + float32(math.Exp(-float64(rawObj))))
				}

				maxScore := float32(0.0)
				bestClass := -1
				for c := 0; c < numClasses; c++ {
					rawCls := clsData[c*(H*W)+y*W+x]
					clsProb := 1.0 / (1.0 + float32(math.Exp(-float64(rawCls))))
					score := objScore * clsProb
					if score > maxScore {
						maxScore = score
						bestClass = c
					}
				}

				if maxScore > highestScore {
					highestScore = maxScore
				}

				if maxScore < confThresh {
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

				label := "unknown"
				if bestClass >= 0 && bestClass < len(labels) {
					label = labels[bestClass]
				}

				detections = append(detections, Detection{
					ClassID:    bestClass,
					Label:      label,
					Confidence: maxScore,
					X1:         x1,
					Y1:         y1,
					X2:         x2,
					Y2:         y2,
				})
			}
		}
	}

	return applyNMS(detections, iouThresh)
}

func decodeDFL(boxSlice []float32, h, w, y, x int) (float32, float32, float32, float32) {
	latents := [4]float32{}
	hw := h * w
	for c := 0; c < 4; c++ {
		var maxVal float32 = -1e9
		for i := 0; i < 16; i++ {
			val := boxSlice[(c*16+i)*hw+y*w+x]
			if val > maxVal {
				maxVal = val
			}
		}
		var sumExp float32
		expVals := [16]float32{}
		for i := 0; i < 16; i++ {
			val := boxSlice[(c*16+i)*hw+y*w+x]
			expVals[i] = float32(math.Exp(float64(val - maxVal)))
			sumExp += expVals[i]
		}
		var expected float32
		if sumExp > 0 {
			for i := 0; i < 16; i++ {
				expected += float32(i) * (expVals[i] / sumExp)
			}
		}
		latents[c] = expected
	}
	return latents[0], latents[1], latents[2], latents[3]
}

func DrawDetectionOnImageFile(imagePath string, res *DetectionResult, outputPath string, minConf float32) (string, error) {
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

	orange := color.RGBA{255, 160, 0, 255}

	for _, det := range res.Detections {
		conf := det.Confidence
		if conf <= 1.0 {
			conf *= 100.0
		}
		if conf < minConf {
			continue
		}

		x1, y1, x2, y2 := int(det.X1), int(det.Y1), int(det.X2), int(det.Y2)
		drawRect(rgba, x1, y1, x2, y2, orange, 2)
	}

	if outputPath == "" {
		ext := filepath.Ext(imagePath)
		stem := strings.TrimSuffix(filepath.Base(imagePath), ext)
		outputPath = filepath.Join(filepath.Dir(imagePath), stem+"_detect.png")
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
