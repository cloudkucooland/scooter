package main

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"codeberg.org/indievisible/scooter/pkg/rkllm"
	"codeberg.org/indievisible/scooter/pkg/rknn"
)

func poseImageFile(ctx context.Context, imagePath, modelName, confThreshStr, iouThreshStr string) (string, time.Duration, error) {
	return poseImageFileWithOptions(ctx, imagePath, modelName, confThreshStr, iouThreshStr, false, "")
}

func poseImageFileWithOptions(ctx context.Context, imagePath, modelName, confThreshStr, iouThreshStr string, drawPose bool, outputPath string) (string, time.Duration, error) {
	cleanPath := strings.TrimSpace(imagePath)
	if cleanPath == "" {
		return "", 0, fmt.Errorf("image_path is required")
	}

	targetPath, err := validatePath(cleanPath)
	if err != nil {
		if info, statErr := os.Stat(cleanPath); statErr == nil && !info.IsDir() {
			if abs, absErr := filepath.Abs(cleanPath); absErr == nil {
				targetPath = abs
			} else {
				targetPath = cleanPath
			}
		} else {
			return "", 0, err
		}
	}

	rkllm.CloseRKLLMSession()

	start := time.Now()

	resolvedModel := strings.TrimSpace(modelName)
	if resolvedModel == "" {
		resolvedModel = "yolov8s-pose.rknn"
	}

	confThresh := float32(0.25)
	if confThreshStr != "" {
		if parsed, err := strconv.ParseFloat(confThreshStr, 32); err == nil && parsed > 0 && parsed <= 1 {
			confThresh = float32(parsed)
		}
	}

	iouThresh := float32(0.45)
	if iouThreshStr != "" {
		if parsed, err := strconv.ParseFloat(iouThreshStr, 32); err == nil && parsed > 0 && parsed <= 1 {
			iouThresh = float32(parsed)
		}
	}

	pipe, err := rknn.LoadPosePipeline(resolvedModel)
	if err != nil {
		return "", 0, fmt.Errorf("load pose model: %w", err)
	}
	defer pipe.Close()

	res, err := pipe.DetectImageFile(ctx, targetPath, confThresh, iouThresh)
	if err != nil {
		return "", 0, fmt.Errorf("detect poses in image %s: %w", targetPath, err)
	}

	if drawPose || outputPath != "" {
		drawnPath, err := rknn.DrawPoseOnImageFile(targetPath, res, outputPath, confThresh)
		if err != nil {
			return "", 0, fmt.Errorf("draw pose on image: %w", err)
		}
		if workingDir != "" {
			if rel, relErr := filepath.Rel(workingDir, drawnPath); relErr == nil && !strings.HasPrefix(rel, "..") {
				drawnPath = rel
			}
		}
		res.Summary += fmt.Sprintf("\nSaved pose overlay to %s", drawnPath)
	}

	elapsed := time.Since(start)

	relOut := targetPath
	if workingDir != "" {
		if rel, relErr := filepath.Rel(workingDir, targetPath); relErr == nil && !strings.HasPrefix(rel, "..") {
			relOut = rel
		}
	}

	resultText := fmt.Sprintf("%s (%dx%d, model: %s)\n%s", relOut, res.ImageWidth, res.ImageHeight, filepath.Base(res.ModelPath), res.Summary)
	return resultText, elapsed, nil
}
