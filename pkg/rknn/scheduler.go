package rknn

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"strings"
)

const (
	defaultNumTrainTimesteps      = 1000
	defaultBetaStart              = 0.00085
	defaultBetaEnd                = 0.012
	defaultOriginalInferenceSteps = 50
	sigmaData                     = 0.5
	defaultTimestepScaling        = 10.0
)

type SchedulerConfig struct {
	ClassName              string  `json:"_class_name"`
	NumTrainTimesteps      int     `json:"num_train_timesteps"`
	BetaStart              float64 `json:"beta_start"`
	BetaEnd                float64 `json:"beta_end"`
	BetaSchedule           string  `json:"beta_schedule"`
	OriginalInferenceSteps int     `json:"original_inference_steps"`
	TimestepScaling        float64 `json:"timestep_scaling"`
	PredictionType         string  `json:"prediction_type"`
}

func defaultSchedulerConfig() SchedulerConfig {
	return SchedulerConfig{
		NumTrainTimesteps:      defaultNumTrainTimesteps,
		BetaStart:              defaultBetaStart,
		BetaEnd:                defaultBetaEnd,
		BetaSchedule:           "scaled_linear",
		OriginalInferenceSteps: defaultOriginalInferenceSteps,
		TimestepScaling:        defaultTimestepScaling,
		PredictionType:         "epsilon",
	}
}

// LoadSchedulerConfig reads a Diffusers scheduler_config.json file, falling back
// to standard SD/SDXL defaults when the file is absent or fields are omitted.
func LoadSchedulerConfig(path string) (SchedulerConfig, error) {
	cfg := defaultSchedulerConfig()
	data, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return cfg, nil
		}
		return cfg, fmt.Errorf("read %s: %w", path, err)
	}

	var raw SchedulerConfig
	if err := json.Unmarshal(data, &raw); err != nil {
		return cfg, fmt.Errorf("parse %s: %w", path, err)
	}
	cfg.ClassName = strings.TrimSpace(raw.ClassName)
	if raw.NumTrainTimesteps > 0 {
		cfg.NumTrainTimesteps = raw.NumTrainTimesteps
	}
	if raw.BetaStart > 0 {
		cfg.BetaStart = raw.BetaStart
	}
	if raw.BetaEnd > 0 {
		cfg.BetaEnd = raw.BetaEnd
	}
	if s := strings.TrimSpace(raw.BetaSchedule); s != "" {
		cfg.BetaSchedule = strings.ToLower(s)
	}
	if raw.OriginalInferenceSteps > 0 {
		cfg.OriginalInferenceSteps = raw.OriginalInferenceSteps
	}
	if raw.TimestepScaling > 0 {
		cfg.TimestepScaling = raw.TimestepScaling
	}
	if p := strings.TrimSpace(raw.PredictionType); p != "" {
		cfg.PredictionType = strings.ToLower(p)
	}
	return cfg, nil
}

type Scheduler struct {
	Mode                   string // "lcm" or "euler"
	Steps                  int
	AlphasCumprod          []float64
	Sigmas                 []float64
	Timesteps              []int
	numTrainTimesteps      int
	originalInferenceSteps int
	timestepScaling        float64
	predictionType         string
	stepIndex              int
	rng                    *rand.Rand
}

func NewScheduler(steps int, mode string) *Scheduler {
	return NewSchedulerWithConfig(steps, mode, defaultSchedulerConfig())
}

func NewSchedulerWithConfig(steps int, mode string, cfg SchedulerConfig) *Scheduler {
	if steps < 1 {
		steps = 4
	}
	if mode == "" {
		mode = "lcm"
	}
	def := defaultSchedulerConfig()
	if cfg.NumTrainTimesteps <= 0 {
		cfg.NumTrainTimesteps = def.NumTrainTimesteps
	}
	if cfg.BetaStart <= 0 {
		cfg.BetaStart = def.BetaStart
	}
	if cfg.BetaEnd <= 0 {
		cfg.BetaEnd = def.BetaEnd
	}
	if cfg.BetaSchedule == "" {
		cfg.BetaSchedule = def.BetaSchedule
	}
	if cfg.OriginalInferenceSteps <= 0 {
		cfg.OriginalInferenceSteps = def.OriginalInferenceSteps
	}
	if cfg.TimestepScaling <= 0 {
		cfg.TimestepScaling = def.TimestepScaling
	}
	if cfg.PredictionType == "" {
		cfg.PredictionType = def.PredictionType
	}

	alphasCumprod := computeAlphasCumprod(cfg.NumTrainTimesteps, cfg.BetaStart, cfg.BetaEnd, cfg.BetaSchedule)

	s := &Scheduler{
		Mode:                   mode,
		Steps:                  steps,
		AlphasCumprod:          alphasCumprod,
		numTrainTimesteps:      cfg.NumTrainTimesteps,
		originalInferenceSteps: cfg.OriginalInferenceSteps,
		timestepScaling:        cfg.TimestepScaling,
		predictionType:         cfg.PredictionType,
		rng:                    rand.New(rand.NewSource(42)),
	}

	if mode == "lcm" {
		s.initLCM()
	} else {
		s.initEuler()
	}
	return s
}

func computeAlphasCumprod(n int, betaStartVal, betaEndVal float64, schedule string) []float64 {
	alphasCumprod := make([]float64, n)
	denom := float64(maxInt(1, n-1))
	prod := 1.0
	switch schedule {
	case "linear":
		for i := 0; i < n; i++ {
			beta := betaStartVal + (betaEndVal-betaStartVal)*float64(i)/denom
			prod *= 1.0 - beta
			alphasCumprod[i] = prod
		}
	default: // "scaled_linear"
		sqrtStart := math.Sqrt(betaStartVal)
		sqrtEnd := math.Sqrt(betaEndVal)
		for i := 0; i < n; i++ {
			sqrtBeta := sqrtStart + (sqrtEnd-sqrtStart)*float64(i)/denom
			beta := sqrtBeta * sqrtBeta
			prod *= 1.0 - beta
			alphasCumprod[i] = prod
		}
	}
	return alphasCumprod
}

func (s *Scheduler) Reset(seed int64) {
	s.stepIndex = 0
	s.rng = rand.New(rand.NewSource(seed))
}

func (s *Scheduler) initNoiseInto(dst []float32) {
	scale := float32(s.InitNoiseSigma())
	for i := range dst {
		dst[i] = float32(s.rng.NormFloat64()) * scale
	}
}

func (s *Scheduler) initLCM() {
	origSteps := s.originalInferenceSteps
	if origSteps <= 0 {
		origSteps = defaultOriginalInferenceSteps
	}
	if origSteps > s.numTrainTimesteps {
		origSteps = s.numTrainTimesteps
	}
	stepRatio := s.numTrainTimesteps / origSteps
	if stepRatio < 1 {
		stepRatio = 1
	}

	// Build the base inference schedule (e.g. [19, 39, ..., 999] for 50 steps)
	lcmOriginTimesteps := make([]int, origSteps)
	for i := 0; i < origSteps; i++ {
		t := (i+1)*stepRatio - 1
		if t >= s.numTrainTimesteps {
			t = s.numTrainTimesteps - 1
		}
		lcmOriginTimesteps[i] = t
	}

	// Select evenly spaced indices from the reversed schedule, excluding its endpoint.
	if s.Steps > origSteps {
		s.Steps = origSteps
	}
	s.Timesteps = make([]int, s.Steps)
	for i := 0; i < s.Steps; i++ {
		idx := origSteps - 1 - i*origSteps/s.Steps
		s.Timesteps[i] = lcmOriginTimesteps[idx]
	}
}

func (s *Scheduler) initEuler() {
	s.Timesteps = make([]int, s.Steps)
	s.Sigmas = make([]float64, s.Steps+1)

	for i := 0; i < s.Steps; i++ {
		// Linearly spaced timesteps from numTrainTimesteps-1 down to 0
		tFloat := float64(s.numTrainTimesteps-1) * float64(s.Steps-1-i) / float64(maxInt(1, s.Steps-1))
		t := int(math.Round(tFloat))
		s.Timesteps[i] = t

		alphaBar := s.AlphasCumprod[t]
		s.Sigmas[i] = math.Sqrt((1.0 - alphaBar) / alphaBar)
	}
	s.Sigmas[s.Steps] = 0.0
}

// InitNoiseSigma returns the initial noise multiplier for sampling x_T ~ N(0, sigma^2 I).
func (s *Scheduler) InitNoiseSigma() float64 {
	if s.Mode == "lcm" {
		return 1.0 // LCM starts with unit Gaussian noise at t = 999
	}
	if len(s.Sigmas) > 0 {
		return s.Sigmas[0]
	}
	return 1.0
}

// NextTimestep returns the current discrete timestep to feed into the UNet.
func (s *Scheduler) NextTimestep() (int, bool) {
	if s.stepIndex < 0 || s.stepIndex >= len(s.Timesteps) {
		return 0, false
	}
	return s.Timesteps[s.stepIndex], true
}

// ScaleModelInput scales the latent tensor before passing it to the UNet.
func (s *Scheduler) ScaleModelInput(sample []float32, timestep int) []float32 {
	return s.ScaleModelInputInto(nil, sample, timestep)
}

// ScaleModelInputInto writes the scaled latent tensor into dst (reusing its backing array when large enough).
// dst may alias sample.
func (s *Scheduler) ScaleModelInputInto(dst, sample []float32, timestep int) []float32 {
	if cap(dst) < len(sample) {
		dst = make([]float32, len(sample))
	} else {
		dst = dst[:len(sample)]
	}
	if s.Mode == "lcm" || s.stepIndex < 0 || s.stepIndex >= len(s.Sigmas) {
		// LCM uses unscaled latents directly
		copy(dst, sample)
		return dst
	}
	// Euler scales by 1 / sqrt(sigma^2 + 1)
	sigma := s.Sigmas[s.stepIndex]
	scale := float32(1.0 / math.Sqrt(sigma*sigma+1.0))
	for i, v := range sample {
		dst[i] = v * scale
	}
	return dst
}

// Step applies one denoising update and advances the internal step counter.
func (s *Scheduler) Step(modelOutput []float32, timestep int, sample []float32) []float32 {
	return s.StepInto(nil, modelOutput, timestep, sample)
}

// StepInto applies one denoising update into dst (reusing its backing array when large enough)
// and advances the internal step counter. dst may alias sample or modelOutput.
func (s *Scheduler) StepInto(dst, modelOutput []float32, timestep int, sample []float32) []float32 {
	return s.stepIntoWithNoise(dst, modelOutput, timestep, sample, nil)
}

func (s *Scheduler) stepIntoWithNoise(dst, modelOutput []float32, timestep int, sample, noise []float32) []float32 {
	defer func() { s.stepIndex++ }()

	if cap(dst) < len(sample) {
		dst = make([]float32, len(sample))
	} else {
		dst = dst[:len(sample)]
	}
	if s.Mode == "lcm" {
		return s.stepLCMIntoWithNoise(dst, modelOutput, timestep, sample, noise)
	}
	return s.stepEulerInto(dst, modelOutput, sample)
}

func (s *Scheduler) nextLCMNoise(size int) []float32 {
	if s.stepIndex < 0 || s.stepIndex >= len(s.Timesteps)-1 {
		return nil
	}
	noise := make([]float32, size)
	for i := range noise {
		noise[i] = float32(s.rng.NormFloat64())
	}
	return noise
}

func (s *Scheduler) clampTimestep(timestep int) int {
	if len(s.AlphasCumprod) == 0 {
		return 0
	}
	if timestep < 0 {
		return 0
	}
	if timestep >= len(s.AlphasCumprod) {
		return len(s.AlphasCumprod) - 1
	}
	return timestep
}

func (s *Scheduler) stepLCMIntoWithNoise(nextSample, modelOutput []float32, timestep int, sample, noise []float32) []float32 {
	timestep = s.clampTimestep(timestep)
	alphaProdT := s.AlphasCumprod[timestep]
	betaProdT := 1.0 - alphaProdT
	sqrtAlphaT := math.Sqrt(alphaProdT)
	sqrtBetaT := math.Sqrt(betaProdT)

	// Determine previous timestep's cumulative alpha
	alphaProdTPrev := 1.0
	isFinalStep := s.stepIndex >= len(s.Timesteps)-1
	if !isFinalStep && s.stepIndex >= 0 {
		prevT := s.clampTimestep(s.Timesteps[s.stepIndex+1])
		alphaProdTPrev = s.AlphasCumprod[prevT]
	}
	betaProdTPrev := 1.0 - alphaProdTPrev

	// Consistency model boundary condition scalings (c_skip, c_out)
	scaleT := s.timestepScaling
	if scaleT <= 0 {
		scaleT = defaultTimestepScaling
	}
	scaledT := float64(timestep) * scaleT
	cSkip := (sigmaData * sigmaData) / (scaledT*scaledT + sigmaData*sigmaData)
	cOut := scaledT / math.Sqrt(scaledT*scaledT+sigmaData*sigmaData)

	sqrtAlphaPrev := math.Sqrt(alphaProdTPrev)
	sqrtBetaPrev := math.Sqrt(betaProdTPrev)

	var sumPred, sumSqPred, dotProduct, sumSampleSq, sumPredSq float64
	for i := range sample {
		sVal := float64(sample[i])
		pVal := float64(modelOutput[i])
		sumPred += pVal
		sumSqPred += pVal * pVal
		dotProduct += sVal * pVal
		sumSampleSq += sVal * sVal
		sumPredSq += pVal * pVal
	}
	n := float64(len(sample))
	predMean := sumPred / n
	predStd := math.Sqrt(math.Max(0, (sumSqPred/n)-(predMean*predMean)))
	cosine := 0.0
	denom := math.Sqrt(sumSampleSq * sumPredSq)
	if denom > 0 {
		cosine = dotProduct / denom
	}
	diagPrintf("[DIAG] scheduler stepIndex=%d timestep=%d alphaProdT=%f alphaProdTPrev=%f predMean=%f predStd=%f cosine=%.4f\n",
		s.stepIndex, timestep, alphaProdT, alphaProdTPrev, predMean, predStd, cosine)

	for i := range sample {
		x := float64(sample[i])
		m := float64(modelOutput[i])

		// 1. Predict clean x_0 according to prediction_type
		var predX0 float64
		switch s.predictionType {
		case "v_prediction":
			predX0 = sqrtAlphaT*x - sqrtBetaT*m
		case "sample":
			predX0 = m
		default: // "epsilon"
			predX0 = (x - sqrtBetaT*m) / sqrtAlphaT
		}

		// 2. Apply consistency boundary condition
		denoised := cSkip*x + cOut*predX0

		// 3. Re-noise to previous timestep unless on the final step
		if isFinalStep {
			nextSample[i] = float32(denoised)
		} else {
			var noiseValue float64
			if noise == nil {
				noiseValue = s.rng.NormFloat64()
			} else {
				noiseValue = float64(noise[i])
			}
			nextSample[i] = float32(sqrtAlphaPrev*denoised + sqrtBetaPrev*noiseValue)
		}
	}

	if os.Getenv("RKNN_DEBUG_TENSORS") == "1" {
		minM, maxM := modelOutput[0], modelOutput[0]
		minN, maxN := nextSample[0], nextSample[0]
		for i := range nextSample {
			if modelOutput[i] < minM {
				minM = modelOutput[i]
			}
			if modelOutput[i] > maxM {
				maxM = modelOutput[i]
			}
			if nextSample[i] < minN {
				minN = nextSample[i]
			}
			if nextSample[i] > maxN {
				maxN = nextSample[i]
			}
		}
		fmt.Fprintf(os.Stderr, "[DEBUG] LCM step=%d t=%d sqrtAlphaT=%.4f modelOut=[%.3f, %.3f] nextSample=[%.3f, %.3f]\n",
			s.stepIndex, timestep, sqrtAlphaT, minM, maxM, minN, maxN)
	}

	return nextSample
}

func (s *Scheduler) stepEulerInto(nextSample, modelOutput []float32, sample []float32) []float32 {
	if s.stepIndex < 0 || s.stepIndex+1 >= len(s.Sigmas) {
		copy(nextSample, sample)
		return nextSample
	}
	sigma := s.Sigmas[s.stepIndex]
	sigmaNext := s.Sigmas[s.stepIndex+1]
	dt := sigmaNext - sigma

	for i := range sample {
		x := float64(sample[i])
		m := float64(modelOutput[i])

		var d float64
		switch s.predictionType {
		case "v_prediction":
			denom := sigma*sigma + 1.0
			predX0 := m*(-sigma/math.Sqrt(denom)) + x/denom
			if sigma > 0 {
				d = (x - predX0) / sigma
			}
		case "sample":
			if sigma > 0 {
				d = (x - m) / sigma
			}
		default: // "epsilon"
			d = m
		}
		nextSample[i] = float32(x + d*dt)
	}
	return nextSample
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
