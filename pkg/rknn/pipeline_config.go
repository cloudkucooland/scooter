package rknn

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

func configurePipelineFromUNetIO(p *Pipeline, unetIn, unetOut []TensorAttr, steps int) error {
	if len(unetIn) == 0 {
		return fmt.Errorf("unet has no inputs")
	}
	if len(unetOut) == 0 {
		return fmt.Errorf("unet has no outputs")
	}
	p.UNetInCount = len(unetIn)
	p.UNetOutSize = len(unetOut)

	sampleAttr, ok := findUNetSampleInput(unetIn)
	if !ok {
		return fmt.Errorf("unet has no 4D sample input")
	}
	if sampleAttr.Fmt == RKNN_TENSOR_NHWC {
		p.UNetInIsNHWC = true
		p.Height = int(sampleAttr.Dims[1]) * 8
		p.Width = int(sampleAttr.Dims[2]) * 8
	} else {
		p.UNetInIsNHWC = false
		p.Height = int(sampleAttr.Dims[2]) * 8
		p.Width = int(sampleAttr.Dims[3]) * 8
	}
	if p.Width <= 0 || p.Height <= 0 || p.Width%8 != 0 || p.Height%8 != 0 {
		return fmt.Errorf("unet sample input produced invalid image dimensions %dx%d", p.Width, p.Height)
	}

	unetConfigPath := p.unetConfigPath
	if unetConfigPath == "" && p.ModelDir != "" {
		unetConfigPath = filepath.Join(p.ModelDir, "unet", "config.json")
	}
	if !p.IsSD15 {
		latentElems := 4 * (p.Height / 8) * (p.Width / 8)
		binding, err := resolveSDXLUNetInputs(unetIn, latentElems, clipMaxLength*2048, 256, 6, 1280)
		if err != nil {
			return fmt.Errorf("invalid SDXL UNet signature: %w", err)
		}
		if unetConfigPath != "" &&
			hasNonZeroTimeCondProjDim(unetConfigPath) &&
			binding.timestepCondIdx < 0 {
			return fmt.Errorf("invalid SDXL UNet signature: config requires timestep_cond input")
		}
	}

	// Select scheduler mode:
	// - 3-input SD 1.5 UNet -> standard Euler with CFG
	// - 4-input SD 1.5 UNet (+ timestep_cond) -> LCM
	// - 5-input SDXL UNet without LCM metadata/timestep_cond -> standard Euler with CFG
	// - 6-input or LCM-configured SDXL UNet -> LCM
	schedMode := "lcm"
	if p.IsSD15 {
		if p.UNetInCount == 3 {
			schedMode = "euler"
			p.UseCFG = true
			p.SchedulerModeReason = "SD 1.5 UNet with three inputs uses Euler with CFG"
		} else {
			p.UseCFG = false
			p.SchedulerModeReason = "SD 1.5 UNet input signature selects LCM without CFG"
		}
	} else {
		useLCM, reason := detectLCMSDXLModel(p.ModelDir, unetIn, unetConfigPath)
		p.SchedulerModeReason = reason
		if !useLCM {
			schedMode = "euler"
			p.UseCFG = true
		} else {
			p.UseCFG = false
		}
	}
	steps = p.EffectiveSteps(steps)
	if p.ModelDir != "" {
		p.SchedulerConfigPath = filepath.Join(p.ModelDir, "scheduler", "scheduler_config.json")
		schedCfg, err := LoadSchedulerConfig(p.SchedulerConfigPath)
		if err != nil {
			return fmt.Errorf("load scheduler config: %w", err)
		}
		p.SchedulerConfig = schedCfg
		p.Sched = NewSchedulerWithConfig(steps, schedMode, schedCfg)
	} else {
		p.SchedulerConfig = defaultSchedulerConfig()
		p.Sched = NewSchedulerWithConfig(steps, schedMode, p.SchedulerConfig)
	}
	return nil
}

func resolveUNetConfigPath(modelDir, unetPath string) string {
	overrideConfig := filepath.Join(filepath.Dir(unetPath), "config.json")
	if _, err := os.Stat(overrideConfig); err == nil {
		return overrideConfig
	}
	return filepath.Join(modelDir, "unet", "config.json")
}

func detectLCMSDXLModel(modelDir string, unetIn []TensorAttr, unetConfigPath string) (bool, string) {
	for _, attr := range unetIn {
		if normalizedTensorName(attr) == "timestep_cond" || tensorAttrElementCount(attr) == 256 {
			return true, "UNet input signature includes timestep conditioning"
		}
	}
	if modelDir != "" {
		if unetConfigPath == "" {
			unetConfigPath = filepath.Join(modelDir, "unet", "config.json")
		}
		if hasNonZeroTimeCondProjDim(unetConfigPath) {
			return true, "UNet config declares a non-zero time_cond_proj_dim"
		}
		if isLCMUNetConfig(unetConfigPath) {
			return true, "UNet config _name_or_path identifies an LCM/Turbo model"
		}
		schedClass := readSchedulerClassName(filepath.Join(modelDir, "scheduler", "scheduler_config.json"))
		if strings.Contains(strings.ToLower(schedClass), "lcm") {
			return true, "scheduler config class identifies LCM"
		}
		base := strings.ToLower(filepath.Base(filepath.Clean(modelDir)))
		if strings.Contains(base, "lcm") || strings.Contains(base, "turbo") {
			return true, "model directory name identifies LCM/Turbo"
		}
		if schedClass != "" {
			return false, fmt.Sprintf("scheduler config class %q does not identify LCM", schedClass)
		}
	}
	return true, "LCM is the fallback when no scheduler mode metadata is available"
}

func isLCMUNetConfig(configPath string) bool {
	data, err := os.ReadFile(configPath)
	if err != nil {
		return false
	}
	var cfg struct {
		NameOrPath string `json:"_name_or_path"`
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return false
	}
	name := strings.ToLower(cfg.NameOrPath)
	return strings.Contains(name, "lcm") || strings.Contains(name, "turbo")
}

func hasNonZeroTimeCondProjDim(configPath string) bool {
	data, err := os.ReadFile(configPath)
	if err != nil {
		return false
	}
	var cfg struct {
		TimeCondProjDim *int `json:"time_cond_proj_dim"`
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return false
	}
	return cfg.TimeCondProjDim != nil && *cfg.TimeCondProjDim > 0
}

func readSchedulerClassName(schedConfigPath string) string {
	data, err := os.ReadFile(schedConfigPath)
	if err != nil {
		return ""
	}
	var cfg struct {
		ClassName string `json:"_class_name"`
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return ""
	}
	return strings.TrimSpace(cfg.ClassName)
}

func configurePipelineFromVAEIO(p *Pipeline, vaeIn, vaeOut []TensorAttr) error {
	if len(vaeIn) == 0 {
		return fmt.Errorf("vae_decoder has no inputs")
	}
	if len(vaeOut) == 0 {
		return fmt.Errorf("vae_decoder has no outputs")
	}

	p.VAEInIsNHWC = vaeIn[0].Fmt == RKNN_TENSOR_NHWC
	p.VAEOutSize = len(vaeOut)
	p.VAEIsNHWC = vaeOut[0].Fmt == RKNN_TENSOR_NHWC

	if err := validateVAE4DTensorDims(vaeIn[0], 4, p.Height/8, p.Width/8, "input"); err != nil {
		return err
	}
	if err := validateSpatialTensorAttr(vaeIn[0]); err != nil {
		return fmt.Errorf("vae_decoder input layout: %w", err)
	}
	if err := validateVAE4DTensorDims(vaeOut[0], 3, p.Height, p.Width, "output"); err != nil {
		return err
	}
	if err := validateSpatialTensorAttr(vaeOut[0]); err != nil {
		return fmt.Errorf("vae_decoder output layout: %w", err)
	}
	return nil
}

func validateVAE4DTensorDims(attr TensorAttr, wantC, wantH, wantW int, kind string) error {
	if attr.NDims != 4 {
		return fmt.Errorf("vae_decoder %s has rank %d, expected 4", kind, attr.NDims)
	}
	if attr.Fmt != RKNN_TENSOR_NCHW && attr.Fmt != RKNN_TENSOR_NHWC {
		return fmt.Errorf("vae_decoder %s has unsupported format %d", kind, attr.Fmt)
	}
	var gotC, gotH, gotW int
	if attr.Fmt == RKNN_TENSOR_NHWC {
		gotH, gotW, gotC = int(attr.Dims[1]), int(attr.Dims[2]), int(attr.Dims[3])
	} else {
		gotC, gotH, gotW = int(attr.Dims[1]), int(attr.Dims[2]), int(attr.Dims[3])
	}
	if gotC == 0 || gotH == 0 || gotW == 0 {
		return nil
	}
	if gotC != wantC || gotH != wantH || gotW != wantW {
		return fmt.Errorf("vae_decoder %s has shape CxHxW=%dx%dx%d, expected %dx%dx%d", kind, gotC, gotH, gotW, wantC, wantH, wantW)
	}
	return nil
}

func (p *Pipeline) openSubmodel(sub string) (*RKNNContext, error) {
	ctx := &RKNNContext{}
	var path string
	switch sub {
	case "unet":
		if p.UNetModel != "" {
			path = resolveSubmodelPath(p.ModelDir, p.UNetModel, "unet")
		} else {
			path = filepath.Join(p.ModelDir, "unet", "model.rknn")
		}
	case "vae_decoder":
		if p.VAEModel != "" {
			path = resolveSubmodelPath(p.ModelDir, p.VAEModel, "vae_decoder")
		} else {
			path = filepath.Join(p.ModelDir, "vae_decoder", "model.rknn")
		}
	case "vae_encoder":
		path = filepath.Join(p.ModelDir, "vae_encoder", "model.rknn")
	default:
		path = filepath.Join(p.ModelDir, sub, "model.rknn")
	}
	if err := ctx.Init(path); err != nil {
		return nil, err
	}
	if err := ctx.SetCoreMask(RKNN_NPU_CORE_0_1_2); err != nil {
		_ = ctx.Close()
		return nil, err
	}
	return ctx, nil
}

func resolveSubmodelPath(baseDir, override, subName string) string {
	clean := strings.TrimSpace(override)
	if clean == "" {
		return filepath.Join(baseDir, subName, "model.rknn")
	}
	if info, err := os.Stat(clean); err == nil {
		if !info.IsDir() {
			abs, _ := filepath.Abs(clean)
			return abs
		}
		subPath := filepath.Join(clean, subName, "model.rknn")
		if _, err := os.Stat(subPath); err == nil {
			abs, _ := filepath.Abs(subPath)
			return abs
		}
		modelPath := filepath.Join(clean, "model.rknn")
		if _, err := os.Stat(modelPath); err == nil {
			abs, _ := filepath.Abs(modelPath)
			return abs
		}
	}
	relPath := filepath.Join(baseDir, clean)
	if info, err := os.Stat(relPath); err == nil {
		if !info.IsDir() {
			abs, _ := filepath.Abs(relPath)
			return abs
		}
		subPath := filepath.Join(relPath, subName, "model.rknn")
		if _, err := os.Stat(subPath); err == nil {
			abs, _ := filepath.Abs(subPath)
			return abs
		}
		modelPath := filepath.Join(relPath, "model.rknn")
		if _, err := os.Stat(modelPath); err == nil {
			abs, _ := filepath.Abs(modelPath)
			return abs
		}
	}
	resolvedModel := GetRKNNModelPath(clean)
	subPath := filepath.Join(resolvedModel, subName, "model.rknn")
	if _, err := os.Stat(subPath); err == nil {
		return subPath
	}
	abs, _ := filepath.Abs(clean)
	return abs
}

func (p *Pipeline) effectiveVAEScale() (float32, string, error) {
	if p.VAEScaleOverride > 0 {
		return p.VAEScaleOverride, "CLI --vae-scale override", nil
	}
	if rawScale := strings.TrimSpace(os.Getenv("RKNN_VAE_SCALE_FACTOR")); rawScale != "" {
		value, err := strconv.ParseFloat(rawScale, 32)
		if err != nil || value <= 0 {
			return 0, "", fmt.Errorf("invalid RKNN_VAE_SCALE_FACTOR %q", rawScale)
		}
		return float32(value), "RKNN_VAE_SCALE_FACTOR environment override", nil
	}
	scale := p.VAEScale
	if scale <= 0 {
		if p.IsSD15 {
			scale = sd15VAEScaleFactor
		} else {
			scale = sdxlVAEScaleFactor
		}
		return scale, "built-in architecture default", nil
	}
	source := p.VAEScaleSource
	if source == "" {
		source = "pipeline config/default"
	}
	return scale, source, nil
}
