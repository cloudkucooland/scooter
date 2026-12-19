package rknn

import (
	"context"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
)

func logSDXLTokenizationDebug(label, text string, ids1, ids2 []int32) {
	if os.Getenv("RKNN_DEBUG_TENSORS") != "1" {
		return
	}
	fmt.Fprintf(os.Stderr, "[DEBUG] %s text=%q\n", label, text)
	fmt.Fprintf(os.Stderr, "[DEBUG] %s text_encoder token_ids=%v\n", label, ids1)
	fmt.Fprintf(os.Stderr, "[DEBUG] %s text_encoder_2 token_ids=%v\n", label, ids2)
}

func (p *Pipeline) effectiveClipSkip() int {
	if p != nil && p.ClipSkip > 0 {
		return p.ClipSkip
	}
	if raw := strings.TrimSpace(os.Getenv("RKNN_CLIP_SKIP")); raw != "" {
		if val, err := strconv.Atoi(raw); err == nil && val > 0 {
			return val
		}
	}
	if raw := strings.TrimSpace(os.Getenv("RKNN_SKIP_CLIP_STEPS")); raw != "" {
		if val, err := strconv.Atoi(raw); err == nil && val > 0 {
			return val
		}
	}
	return 2
}

func (p *Pipeline) encodeSingleText(ctx context.Context, ids []int32) ([]float32, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(ids) != clipMaxLength {
		return nil, fmt.Errorf("text_encoder input has %d token IDs, expected %d", len(ids), clipMaxLength)
	}
	enc, err := p.openSubmodel("text_encoder")
	if err != nil {
		return nil, err
	}
	defer func() { _ = enc.Close() }()

	outs, attrs, err := runSubmodelZeroCopyContext(ctx, enc, func(mem *TensorMem, attr TensorAttr) error {
		return writeTokenIDsToMem(mem, attr, ids)
	})
	if err != nil {
		return nil, err
	}
	if os.Getenv("RKNN_DEBUG_TENSORS") == "1" {
		for i, a := range attrs {
			fmt.Fprintf(os.Stderr, "[DEBUG] text_encoder out[%d]: name=%q dims=%v len=%d\n", i, normalizedTensorName(a), a.Dims[:a.NDims], len(outs[i]))
		}
		if selected, selErr := p.selectCLIP1HiddenOutput(outs, attrs); selErr == nil {
			var spikes []string
			for idx, v := range selected {
				if v > 50 || v < -50 {
					tok := idx / 768
					ch := idx % 768
					spikes = append(spikes, fmt.Sprintf("tok=%d ch=%d val=%.2f", tok, ch, v))
				}
			}
			fmt.Fprintf(os.Stderr, "[DEBUG] hidden1 |v|>50 count=%d (sample: %v)\n", len(spikes), spikes[:min(10, len(spikes))])
		}
	}
	return p.selectCLIP1HiddenOutput(outs, attrs)
}

func (p *Pipeline) selectCLIP1HiddenOutput(outs [][]float32, attrs []TensorAttr) ([]float32, error) {
	return selectCLIP1HiddenOutputWithSkip(outs, attrs, p.effectiveClipSkip())
}

func selectCLIP1HiddenOutput(outs [][]float32, attrs []TensorAttr) ([]float32, error) {
	return selectCLIP1HiddenOutputWithSkip(outs, attrs, 2)
}

func selectCLIP1HiddenOutputWithSkip(outs [][]float32, attrs []TensorAttr, skip int) ([]float32, error) {
	if len(outs) == 0 {
		return nil, fmt.Errorf("text_encoder returned no outputs")
	}
	if len(outs) == 1 {
		if len(outs[0]) == 0 || len(outs[0])%clipMaxLength != 0 {
			return nil, fmt.Errorf("text_encoder output has %d values, expected a non-zero multiple of %d", len(outs[0]), clipMaxLength)
		}
		return outs[0], nil
	}

	const sdxlCLIP1HiddenSize = clipMaxLength * 768
	if penult, ok := selectPenultimateHiddenStateWithSkip(outs, attrs, sdxlCLIP1HiddenSize, skip); ok {
		return penult, nil
	}
	for i, out := range outs {
		if len(out) == sdxlCLIP1HiddenSize && i < len(attrs) {
			switch normalizedTensorName(attrs[i]) {
			case "penultimate_hidden_state", "last_hidden_state", "hidden_states", "encoder_hidden_states":
				return out, nil
			}
		}
	}
	for _, out := range outs {
		if len(out) == sdxlCLIP1HiddenSize {
			return out, nil
		}
	}
	for i, out := range outs {
		if i < len(attrs) && attrs[i].NDims == 3 && len(out) > 0 && len(out)%clipMaxLength == 0 {
			return out, nil
		}
	}
	return nil, fmt.Errorf("text_encoder returned %d outputs with no %d-token sequence hidden state", len(outs), clipMaxLength)
}

func selectCLIP2Outputs(outs [][]float32, attrs []TensorAttr) (hidden2, pooled []float32, err error) {
	return selectCLIP2OutputsWithSkip(outs, attrs, 2)
}

func selectCLIP2OutputsWithSkip(outs [][]float32, attrs []TensorAttr, skip int) (hidden2, pooled []float32, err error) {
	const (
		wantPooled  = 1280
		wantHidden2 = clipMaxLength * 1280
	)
	if len(outs) < 2 {
		return nil, nil, fmt.Errorf("text_encoder_2 returned %d outputs, expected at least 2", len(outs))
	}

	pooledIdx := -1
	hiddenIdx := -1
	for i, out := range outs {
		if i >= len(attrs) {
			continue
		}
		switch normalizedTensorName(attrs[i]) {
		case "text_embeds", "pooled_embeds", "pooler_output":
			if pooledIdx < 0 && len(out) == wantPooled {
				pooledIdx = i
			}
		case "penultimate_hidden_state":
			if hiddenIdx < 0 && len(out) == wantHidden2 {
				hiddenIdx = i
			}
		}
	}
	if hiddenIdx < 0 {
		if penult, ok := selectPenultimateHiddenStateWithSkip(outs, attrs, wantHidden2, skip); ok {
			for i, out := range outs {
				if len(out) == wantHidden2 && &out[0] == &penult[0] {
					hiddenIdx = i
					break
				}
			}
		}
	}
	if hiddenIdx < 0 {
		for i, out := range outs {
			if i >= len(attrs) {
				continue
			}
			switch normalizedTensorName(attrs[i]) {
			case "last_hidden_state", "hidden_states", "encoder_hidden_states":
				if len(out) == wantHidden2 {
					hiddenIdx = i
				}
			}
			if hiddenIdx >= 0 {
				break
			}
		}
	}
	if pooledIdx < 0 {
		for i, out := range outs {
			if i != hiddenIdx && len(out) == wantPooled {
				pooledIdx = i
				break
			}
		}
	}
	if hiddenIdx < 0 {
		for i, out := range outs {
			if i != pooledIdx && len(out) == wantHidden2 {
				hiddenIdx = i
				break
			}
		}
	}
	if pooledIdx < 0 || hiddenIdx < 0 {
		sizes := make([]int, len(outs))
		for i, out := range outs {
			sizes[i] = len(out)
		}
		return nil, nil, fmt.Errorf("text_encoder_2 outputs %v do not contain expected pooled (%d) and hidden (%d) embeddings", sizes, wantPooled, wantHidden2)
	}
	return outs[hiddenIdx], outs[pooledIdx], nil
}

func concatSDXLTextEmbeddings(hidden1, hidden2 []float32) ([]float32, error) {
	const seqLen = clipMaxLength
	if want := seqLen * 768; len(hidden1) != want {
		return nil, fmt.Errorf("text_encoder hidden output has %d values, expected %d (77x768)", len(hidden1), want)
	}
	if want := seqLen * 1280; len(hidden2) != want {
		return nil, fmt.Errorf("text_encoder_2 hidden output has %d values, expected %d (77x1280)", len(hidden2), want)
	}

	var maxAbs float32
	if rawMax := strings.TrimSpace(os.Getenv("RKNN_CLIP1_MAX_ABS")); rawMax != "" {
		v, err := strconv.ParseFloat(rawMax, 32)
		if err != nil || v <= 0 {
			return nil, fmt.Errorf("invalid RKNN_CLIP1_MAX_ABS %q", rawMax)
		}
		maxAbs = float32(v)
	}

	scale1 := float32(1.0)
	if rawScale := strings.TrimSpace(os.Getenv("RKNN_CLIP1_SCALE")); rawScale != "" {
		v, err := strconv.ParseFloat(rawScale, 32)
		if err != nil || v <= 0 {
			return nil, fmt.Errorf("invalid RKNN_CLIP1_SCALE %q", rawScale)
		}
		scale1 = float32(v)
	}

	promptEmbeds := make([]float32, seqLen*(768+1280))
	for t := 0; t < seqLen; t++ {
		h1Src := hidden1[t*768 : (t+1)*768]
		h1Dst := promptEmbeds[t*2048 : t*2048+768]
		for i, v := range h1Src {
			val := v * scale1
			if maxAbs > 0 {
				if val > maxAbs {
					val = maxAbs
				} else if val < -maxAbs {
					val = -maxAbs
				}
			}
			h1Dst[i] = val
		}
		copy(promptEmbeds[t*2048+768:(t+1)*2048], hidden2[t*1280:(t+1)*1280])
	}
	return promptEmbeds, nil
}

func splitSDXLTextEmbeddings(embeds []float32) (clip1, clip2 []float32, err error) {
	const (
		clip1Width = 768
		clip2Width = 1280
		totalWidth = clip1Width + clip2Width
	)
	if len(embeds) != clipMaxLength*totalWidth {
		return nil, nil, fmt.Errorf("conditioning embeddings have %d values, expected %d (77x2048)",
			len(embeds), clipMaxLength*totalWidth)
	}

	clip1 = make([]float32, clipMaxLength*clip1Width)
	clip2 = make([]float32, clipMaxLength*clip2Width)
	for token := 0; token < clipMaxLength; token++ {
		src := embeds[token*totalWidth : (token+1)*totalWidth]
		copy(clip1[token*clip1Width:(token+1)*clip1Width], src[:clip1Width])
		copy(clip2[token*clip2Width:(token+1)*clip2Width], src[clip1Width:])
	}
	return clip1, clip2, nil
}

type sdxlTextEncoding struct {
	hidden1      []float32
	hidden2      []float32
	pooledEmbeds []float32
	promptEmbeds []float32
}

func (p *Pipeline) encodeDualText(ctx context.Context, ids1, ids2 []int32) (promptEmbeds []float32, pooledEmbeds []float32, err error) {
	encoded, err := p.encodeDualTextDetailed(ctx, ids1, ids2)
	if err != nil {
		return nil, nil, err
	}
	return encoded.promptEmbeds, encoded.pooledEmbeds, nil
}

func (p *Pipeline) encodeDualTextDetailed(ctx context.Context, ids1, ids2 []int32) (sdxlTextEncoding, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return sdxlTextEncoding{}, err
	}
	if len(ids2) != clipMaxLength {
		return sdxlTextEncoding{}, fmt.Errorf("text_encoder_2 input has %d token IDs, expected %d", len(ids2), clipMaxLength)
	}
	hidden1, err := p.encodeSingleText(ctx, ids1)
	if err != nil {
		return sdxlTextEncoding{}, err
	}

	enc2, err := p.openSubmodel("text_encoder_2")
	if err != nil {
		return sdxlTextEncoding{}, err
	}
	defer func() { _ = enc2.Close() }()

	outs2, attrs2, err := runSubmodelZeroCopyContext(ctx, enc2, func(mem *TensorMem, attr TensorAttr) error {
		return writeTokenIDsToMem(mem, attr, ids2)
	})
	if err != nil {
		return sdxlTextEncoding{}, err
	}

	hidden2, pooledEmbeds, err := selectCLIP2Outputs(outs2, attrs2)
	if err != nil {
		return sdxlTextEncoding{}, err
	}

	if os.Getenv("RKNN_DEBUG_TENSORS") == "1" {
		logTensorStats := func(label string, v []float32) {
			if len(v) == 0 {
				return
			}
			minV, maxV, sum, sumSq := v[0], v[0], 0.0, 0.0
			for _, x := range v {
				if x < minV {
					minV = x
				}
				if x > maxV {
					maxV = x
				}
				fx := float64(x)
				sum += fx
				sumSq += fx * fx
			}
			mean := sum / float64(len(v))
			std := math.Sqrt(math.Max(0, sumSq/float64(len(v))-mean*mean))
			fmt.Fprintf(os.Stderr, "[DEBUG] %s: len=%d min=%.4f max=%.4f mean=%.4f std=%.4f\n", label, len(v), minV, maxV, mean, std)
		}
		for i, a := range attrs2 {
			fmt.Fprintf(os.Stderr, "[DEBUG] text_encoder_2 out[%d]: name=%q dims=%v len=%d\n", i, normalizedTensorName(a), a.Dims[:a.NDims], len(outs2[i]))
		}
		logTensorStats("hidden1", hidden1)
		logTensorStats("hidden2", hidden2)
		logTensorStats("pooledEmbeds", pooledEmbeds)
	}

	promptEmbeds, err := concatSDXLTextEmbeddings(hidden1, hidden2)
	if err != nil {
		return sdxlTextEncoding{}, err
	}
	if os.Getenv("RKNN_DEBUG_TENSORS") == "1" {
		fmt.Fprintf(os.Stderr, "[DEBUG] conditioning prompt_embeds: %s\n", ComputeTensorStats(promptEmbeds))
		fmt.Fprintf(os.Stderr, "[DEBUG] conditioning pooled_embeds: %s\n", ComputeTensorStats(pooledEmbeds))
		conditioned1, conditioned2, err := splitSDXLTextEmbeddings(promptEmbeds)
		if err != nil {
			return sdxlTextEncoding{}, err
		}
		fmt.Fprintf(os.Stderr, "[DEBUG] conditioning CLIP1 (after scale/clamp): %s\n", ComputeTensorStats(conditioned1))
		fmt.Fprintf(os.Stderr, "[DEBUG] conditioning CLIP2: %s\n", ComputeTensorStats(conditioned2))
	}
	return sdxlTextEncoding{
		hidden1:      hidden1,
		hidden2:      hidden2,
		pooledEmbeds: pooledEmbeds,
		promptEmbeds: promptEmbeds,
	}, nil
}

func parseHiddenStateLayerIndex(name string) (int, bool) {
	const prefix = "hidden_states."
	if !strings.HasPrefix(name, prefix) {
		return -1, false
	}
	suffix := strings.TrimPrefix(name, prefix)
	if suffix == "" || strings.Contains(suffix, ".") {
		return -1, false
	}
	idx, err := strconv.Atoi(suffix)
	if err != nil || idx < 0 {
		return -1, false
	}
	return idx, true
}

func (p *Pipeline) selectPenultimateHiddenState(outs [][]float32, attrs []TensorAttr, wantLen int) ([]float32, bool) {
	return selectPenultimateHiddenStateWithSkip(outs, attrs, wantLen, p.effectiveClipSkip())
}

func selectPenultimateHiddenStateWithSkip(outs [][]float32, attrs []TensorAttr, wantLen int, skip int) ([]float32, bool) {
	maxIdx := -1
	for i, out := range outs {
		if i >= len(attrs) || len(out) != wantLen {
			continue
		}
		if idx, ok := parseHiddenStateLayerIndex(normalizedTensorName(attrs[i])); ok && idx > maxIdx {
			maxIdx = idx
		}
	}
	if maxIdx < 0 {
		return nil, false
	}
	if skip <= 0 {
		skip = 2
	}
	wantIdx := maxIdx - skip
	if wantIdx < 0 {
		wantIdx = 0
	}
	for i, out := range outs {
		if i >= len(attrs) || len(out) != wantLen {
			continue
		}
		if idx, ok := parseHiddenStateLayerIndex(normalizedTensorName(attrs[i])); ok && idx == wantIdx {
			return out, true
		}
	}
	return nil, false
}
