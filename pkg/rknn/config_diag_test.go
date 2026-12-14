package rknn

import (
	"os"
	"strings"
	"testing"
)

func TestWriteEffectiveConfigShowsSelectedModelsAndSources(t *testing.T) {
	dir := t.TempDir()
	unetConfig := dir + "/unet-config.json"
	vaeConfig := dir + "/vae-config.json"
	schedulerConfig := dir + "/scheduler_config.json"
	for path, data := range map[string]string{
		unetConfig:      `{"_name_or_path":"lcm-ssd-1b/unet","in_channels":4,"time_cond_proj_dim":256}`,
		vaeConfig:       `{"scaling_factor":0.13025,"shift_factor":0.1,"force_upcast":true}`,
		schedulerConfig: `{"_class_name":"EulerDiscreteScheduler","num_train_timesteps":1000}`,
	} {
		if err := os.WriteFile(path, []byte(data), 0o600); err != nil {
			t.Fatal(err)
		}
	}

	t.Setenv("RKNN_VAE_SCALE_FACTOR", "0.25")
	t.Setenv("RKNN_CLIP1_SCALE", "0.5")
	p := &Pipeline{
		ModelDir:            dir,
		UNetModelPath:       dir + "/selected-unet/model.rknn",
		VAEModelPath:        dir + "/selected-vae/model.rknn",
		unetConfigPath:      unetConfig,
		vaeConfigPath:       vaeConfig,
		SchedulerConfigPath: schedulerConfig,
		VAEScale:            0.13025,
		VAEScaleSource:      "VAE config: " + vaeConfig,
		SchedulerConfig: SchedulerConfig{
			ClassName:              "EulerDiscreteScheduler",
			NumTrainTimesteps:      1000,
			BetaStart:              0.00085,
			BetaEnd:                0.012,
			BetaSchedule:           "scaled_linear",
			OriginalInferenceSteps: 50,
			TimestepScaling:        10,
			PredictionType:         "epsilon",
		},
		SchedulerModeReason: "UNet config _name_or_path identifies an LCM/Turbo model",
		Width:               512,
		Height:              512,
		UseCFG:              false,
		Sched:               NewScheduler(4, "lcm"),
	}
	var report strings.Builder
	if err := p.WriteEffectiveConfig(&report); err != nil {
		t.Fatal(err)
	}

	for _, want := range []string{
		"UNet model: " + p.UNetModelPath,
		"VAE model: " + p.VAEModelPath,
		"UNet config: " + unetConfig,
		"_name_or_path=\"lcm-ssd-1b/unet\"",
		"VAE config: " + vaeConfig,
		"VAE effective: scale=0.25 (source: RKNN_VAE_SCALE_FACTOR environment override)",
		"Scheduler config: " + schedulerConfig,
		"mode=lcm (selection: UNet config _name_or_path identifies an LCM/Turbo model)",
		"Runtime env set: RKNN_CLIP1_SCALE=0.5",
	} {
		if !strings.Contains(report.String(), want) {
			t.Errorf("effective config report missing %q:\n%s", want, report.String())
		}
	}
}

func TestEffectiveVAEScaleCLIOverrideTakesPrecedence(t *testing.T) {
	t.Setenv("RKNN_VAE_SCALE_FACTOR", "0.25")
	p := &Pipeline{VAEScale: 0.13025, VAEScaleOverride: 0.4}

	scale, source, err := p.effectiveVAEScale()
	if err != nil {
		t.Fatal(err)
	}
	if scale != 0.4 || source != "CLI --vae-scale override" {
		t.Fatalf("effectiveVAEScale() = (%v, %q), want (0.4, CLI override)", scale, source)
	}
}
