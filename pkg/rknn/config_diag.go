package rknn

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
)

// DumpEffectiveConfig writes the selected model files and effective pipeline
// settings, including the config sources and runtime overrides.
func (p *Pipeline) DumpEffectiveConfig() error {
	return p.WriteEffectiveConfig(os.Stderr)
}

// WriteEffectiveConfig writes the selected model files and effective pipeline
// settings to w.
func (p *Pipeline) WriteEffectiveConfig(w io.Writer) error {
	if p == nil {
		return fmt.Errorf("pipeline is nil")
	}

	arch := "SDXL"
	if p.IsSD15 {
		arch = "SD 1.5"
	}
	if _, err := fmt.Fprintf(w, "=== Effective RKNN pipeline ===\nModel root: %s\nArchitecture: %s\n",
		p.ModelDir, arch); err != nil {
		return err
	}

	writePath := func(label, path string) error {
		if path == "" {
			path = "(not set)"
		}
		_, err := fmt.Fprintf(w, "%s: %s\n", label, path)
		return err
	}
	for _, entry := range []struct{ label, path string }{
		{"text_encoder", filepath.Join(p.ModelDir, "text_encoder", "model.rknn")},
		{"text_encoder_2", filepath.Join(p.ModelDir, "text_encoder_2", "model.rknn")},
		{"UNet model", p.UNetModelPath},
		{"VAE model", p.VAEModelPath},
	} {
		if entry.label == "text_encoder_2" && p.IsSD15 {
			continue
		}
		if err := writePath(entry.label, entry.path); err != nil {
			return err
		}
	}

	if _, err := fmt.Fprintf(w, "UNet config: %s\n", configPathDescription(p.unetConfigPath)); err != nil {
		return err
	}
	if err := writeConfigFields(w, p.unetConfigPath,
		"_class_name", "_name_or_path", "in_channels", "out_channels",
		"cross_attention_dim", "time_cond_proj_dim", "addition_time_embed_dim",
		"projection_class_embeddings_input_dim", "sample_size"); err != nil {
		return err
	}

	if _, err := fmt.Fprintf(w, "VAE config: %s\n", configPathDescription(p.vaeConfigPath)); err != nil {
		return err
	}
	if err := writeConfigFields(w, p.vaeConfigPath,
		"_class_name", "_name_or_path", "scaling_factor", "shift_factor",
		"latents_mean", "latents_std"); err != nil {
		return err
	}
	scale, scaleSource, err := p.effectiveVAEScale()
	if err != nil {
		return err
	}
	if _, err := fmt.Fprintf(w,
		"VAE effective: scale=%.8g (source: %s), shift=%.8g, latents_mean=%v, latents_std=%v, input_NHWC=%t, output_NHWC=%t\n",
		scale, scaleSource, p.VAEShiftFactor, p.VAELatentsMean, p.VAELatentsStd,
		p.VAEInIsNHWC, p.VAEIsNHWC); err != nil {
		return err
	}

	if _, err := fmt.Fprintf(w, "Scheduler config: %s\n", configPathDescription(p.SchedulerConfigPath)); err != nil {
		return err
	}
	if err := writeConfigFields(w, p.SchedulerConfigPath,
		"_class_name", "num_train_timesteps", "beta_start", "beta_end",
		"beta_schedule", "original_inference_steps", "timestep_scaling",
		"prediction_type"); err != nil {
		return err
	}
	cfg := p.SchedulerConfig
	if cfg.NumTrainTimesteps == 0 {
		cfg = defaultSchedulerConfig()
	}
	mode, steps, timesteps := "(not initialized)", 0, []int(nil)
	initNoiseSigma := 0.0
	if p.Sched != nil {
		mode, steps, timesteps = p.Sched.Mode, p.Sched.Steps, p.Sched.Timesteps
		initNoiseSigma = p.Sched.InitNoiseSigma()
	}
	betaSchedule := cfg.BetaSchedule
	if betaSchedule != "linear" && betaSchedule != "scaled_linear" {
		betaSchedule = fmt.Sprintf("scaled_linear (fallback from %q)", betaSchedule)
	}
	predictionType := cfg.PredictionType
	switch predictionType {
	case "epsilon", "v_prediction", "sample":
	default:
		predictionType = fmt.Sprintf("epsilon (fallback from %q)", predictionType)
	}
	if _, err := fmt.Fprintf(w,
		"Scheduler effective: mode=%s (selection: %s), steps=%d, prediction_type=%s, train_timesteps=%d, beta_start=%.8g, beta_end=%.8g, beta_schedule=%s, original_inference_steps=%d, timestep_scaling=%.8g, init_noise_sigma=%.8g, timesteps=%v\n",
		mode, p.SchedulerModeReason, steps, predictionType, cfg.NumTrainTimesteps,
		cfg.BetaStart, cfg.BetaEnd, betaSchedule, cfg.OriginalInferenceSteps,
		cfg.TimestepScaling, initNoiseSigma, timesteps); err != nil {
		return err
	}
	if _, err := fmt.Fprintf(w,
		"Pipeline effective: UseCFG=%t size=%dx%d latent_channels=4 UNet_inputs=%d UNet_input_NHWC=%t, ClipSkip=%d\n",
		p.UseCFG, p.Width, p.Height, p.UNetInCount, p.UNetInIsNHWC, p.effectiveClipSkip()); err != nil {
		return err
	}

	for _, name := range []string{
		"RKNN_CLIP1_MAX_ABS", "RKNN_CLIP1_SCALE",
		"RKNN_CLIP_SKIP", "RKNN_SKIP_CLIP_STEPS",
		"RKNN_VAE_SCALE_FACTOR", "RKNN_VAE_CLAMP_MAX",
	} {
		if value, ok := os.LookupEnv(name); ok {
			if _, err := fmt.Fprintf(w, "Runtime env set: %s=%s\n", name, value); err != nil {
				return err
			}
		}
	}
	return nil
}

func configPathDescription(path string) string {
	if path == "" {
		return "(not found; built-in defaults where applicable)"
	}
	if _, err := os.Stat(path); os.IsNotExist(err) {
		return path + " (not found; built-in defaults used where applicable)"
	}
	return path
}

func writeConfigFields(w io.Writer, path string, fields ...string) error {
	if path == "" {
		return nil
	}
	data, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return fmt.Errorf("read diagnostic config %s: %w", path, err)
	}
	var values map[string]json.RawMessage
	if err := json.Unmarshal(data, &values); err != nil {
		_, writeErr := fmt.Fprintf(w, "  config parse warning: %v\n", err)
		return writeErr
	}
	for _, key := range fields {
		value, ok := values[key]
		if !ok {
			continue
		}
		if _, err := fmt.Fprintf(w, "  %s=%s\n", key, strings.TrimSpace(string(value))); err != nil {
			return err
		}
	}
	return nil
}
