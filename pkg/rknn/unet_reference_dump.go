package rknn

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
)

type unetReferenceDumpMetadata struct {
	ModelDir        string            `json:"model_dir"`
	UNetModelPath   string            `json:"unet_model_path"`
	Step            int               `json:"step"`
	Timestep        int               `json:"timestep"`
	LatentHeight    int               `json:"latent_height"`
	LatentWidth     int               `json:"latent_width"`
	UseCFG          bool              `json:"use_cfg"`
	GuidanceScale   float32           `json:"guidance_scale"`
	HasTimestepCond bool              `json:"has_timestep_cond"`
	InputTypes      map[string]string `json:"input_types"`
	InputFormats    map[string]string `json:"input_formats"`
	OutputType      string            `json:"output_type"`
	OutputFormat    string            `json:"output_format"`
}

func dumpSDXLUNetReference(
	dir string,
	p *Pipeline,
	inputsAttr, outputsAttr []TensorAttr,
	binding sdxlUNetInputBinding,
	sample []float32,
	timestep int,
	embeds, pooled, timestepCond, timeIDs, output []float32,
	latentH, latentW int,
) error {
	if binding.sampleIdx >= len(inputsAttr) ||
		binding.timestepIdx >= len(inputsAttr) ||
		binding.encoderHiddenStatesIdx >= len(inputsAttr) ||
		binding.textEmbedsIdx >= len(inputsAttr) ||
		binding.timeIDsIdx >= len(inputsAttr) ||
		len(outputsAttr) == 0 {
		return fmt.Errorf("invalid UNet input binding or missing output")
	}

	inputTypes := map[string]string{
		"sample":                tensorTypeName(inputsAttr[binding.sampleIdx].Type),
		"timestep":              tensorTypeName(inputsAttr[binding.timestepIdx].Type),
		"encoder_hidden_states": tensorTypeName(inputsAttr[binding.encoderHiddenStatesIdx].Type),
		"text_embeds":           tensorTypeName(inputsAttr[binding.textEmbedsIdx].Type),
		"time_ids":              tensorTypeName(inputsAttr[binding.timeIDsIdx].Type),
	}
	inputFormats := map[string]string{
		"sample":                tensorFmtName(inputsAttr[binding.sampleIdx].Fmt),
		"timestep":              tensorFmtName(inputsAttr[binding.timestepIdx].Fmt),
		"encoder_hidden_states": tensorFmtName(inputsAttr[binding.encoderHiddenStatesIdx].Fmt),
		"text_embeds":           tensorFmtName(inputsAttr[binding.textEmbedsIdx].Fmt),
		"time_ids":              tensorFmtName(inputsAttr[binding.timeIDsIdx].Fmt),
	}
	if binding.timestepCondIdx >= 0 {
		if binding.timestepCondIdx >= len(inputsAttr) {
			return fmt.Errorf("timestep condition input index %d out of range", binding.timestepCondIdx)
		}
		inputTypes["timestep_cond"] = tensorTypeName(inputsAttr[binding.timestepCondIdx].Type)
		inputFormats["timestep_cond"] = tensorFmtName(inputsAttr[binding.timestepCondIdx].Fmt)
	}

	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	tensors := map[string][]float32{
		"sample_nchw.f32":           sample,
		"encoder_hidden_states.f32": embeds,
		"text_embeds.f32":           pooled,
		"time_ids.f32":              timeIDs,
		"rknn_output_nchw.f32":      output,
	}
	if binding.timestepCondIdx >= 0 {
		tensors["timestep_cond.f32"] = timestepCond
	}
	for name, tensor := range tensors {
		if err := SaveFloat32Bin(filepath.Join(dir, name), tensor); err != nil {
			return fmt.Errorf("save %s: %w", name, err)
		}
	}

	metadata := unetReferenceDumpMetadata{
		ModelDir:        p.ModelDir,
		UNetModelPath:   p.UNetModelPath,
		Step:            p.Sched.stepIndex,
		Timestep:        timestep,
		LatentHeight:    latentH,
		LatentWidth:     latentW,
		UseCFG:          p.UseCFG,
		GuidanceScale:   p.EffectiveGuidance(p.GuidanceScale),
		HasTimestepCond: binding.timestepCondIdx >= 0,
		InputTypes:      inputTypes,
		InputFormats:    inputFormats,
		OutputType:      tensorTypeName(outputsAttr[0].Type),
		OutputFormat:    tensorFmtName(outputsAttr[0].Fmt),
	}
	metadataBytes, err := json.MarshalIndent(metadata, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal metadata: %w", err)
	}
	if err := os.WriteFile(filepath.Join(dir, "metadata.json"), append(metadataBytes, '\n'), 0o644); err != nil {
		return fmt.Errorf("save metadata: %w", err)
	}
	return nil
}
