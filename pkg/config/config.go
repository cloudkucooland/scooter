package config

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

type Config struct {
	DefaultContextTokens   int    `json:"default_context_tokens"`
	MinContextTokens       int    `json:"min_context_tokens"`
	MaxContextTokens       int    `json:"max_context_tokens"`
	ContextSafetyTokens    int    `json:"context_safety_tokens"`
	SummaryReserveTokens   int    `json:"summary_reserve_tokens"`
	HydrationTokenLimit    int    `json:"hydration_token_limit"`
	DefaultModel           string `json:"default_model"`
	RKLLMModelsDir         string `json:"rkllm_models_dir"`
	RKLLMLib               string `json:"rkllm_lib"`
	RKLLMCacheEnabled      bool   `json:"rkllm_cache_enabled"`
	RKLLMCachePath         string `json:"rkllm_cache_path"`
	RKLLMEnableThinking    bool   `json:"rkllm_enable_thinking"`
	DefaultRKNNModel       string `json:"default_rknn_model"`
	DefaultRKNNVisionModel string `json:"default_rknn_vision_model"`
	DefaultRKNNYOLOModel   string `json:"default_rknn_yolo_model"`
	RKNNModelsDir          string `json:"rknn_models_dir"`
	RKNNLib                string `json:"rknn_lib"`
	MaxGrepFileSize        int64  `json:"max_grep_file_size"`
	MaxShellOutputSize     int    `json:"max_shell_output_size"`
	DefaultToolset         string `json:"default_toolset"`
	GoogleAPIKey           string `json:"google_api_key"`
	GoogleGenAIModel       string `json:"google_genai_model"`
	DBPath                 string `json:"db_path"`
	BGEM3ModelDir          string `json:"bge_m3_model_dir"`
	CacheFile              string `json:"cache_file"`
	CacheDir               string `json:"cache_dir"`
	TaskPath               string `json:"task_path"`
	LogFile                string `json:"log_file"`
	Debug                  bool   `json:"debug"`
	RKLLMContextLen        int    `json:"rkllm_context_len"`
	Collection             string `json:"collection"`
}

var (
	DefaultConfig = Config{
		DefaultContextTokens:   4096,
		MinContextTokens:       1024,
		MaxContextTokens:       128 * 1024,
		ContextSafetyTokens:    256,
		SummaryReserveTokens:   512,
		HydrationTokenLimit:    1000,
		DefaultModel:           "qwen3-4b",
		RKLLMLib:               "/usr/lib/librkllmrt.so",
		RKLLMCacheEnabled:      true,
		DefaultRKNNModel:       "lcm-ssd-1b-rknn",
		DefaultRKNNVisionModel: "resnet50-v2-7.rknn",
		DefaultRKNNYOLOModel:   "v8s-seg",
		RKNNLib:                "/usr/lib/librknnrt.so",
		MaxGrepFileSize:        2 * 1024 * 1024,
		MaxShellOutputSize:     64 * 1024,
		DefaultToolset:         "all",
		GoogleGenAIModel:       "gemini-3.5-flash",
		Debug:                  true,
	}

	configMu      sync.RWMutex
	cachedCfg     *Config
	cachedPath    string
	cachedModTime time.Time
)

func GetConfigFilePath() (string, error) {
	if custom := os.Getenv("SCOOTER_CONFIG_FILE"); custom != "" {
		dir := filepath.Dir(custom)
		if err := os.MkdirAll(dir, 0755); err != nil {
			return "", err
		}
		return custom, nil
	}

	configDir, err := os.UserConfigDir()
	if err != nil {
		return "", err
	}

	scooterDir := filepath.Join(configDir, "scooter")
	if customDir := os.Getenv("SCOOTER_CONFIG_DIR"); customDir != "" {
		scooterDir = customDir
	}
	if err := os.MkdirAll(scooterDir, 0755); err != nil {
		return "", err
	}

	return filepath.Join(scooterDir, "config.json"), nil
}

func LoadConfig() Config {
	configMu.Lock()
	defer configMu.Unlock()

	path, err := GetConfigFilePath()
	var mtime time.Time
	if err == nil {
		if info, statErr := os.Stat(path); statErr == nil {
			mtime = info.ModTime()
		}
	}

	if cachedCfg != nil && cachedPath == path && cachedModTime.Equal(mtime) {
		return *cachedCfg
	}

	cfg := DefaultConfig
	if err == nil {
		if data, err := os.ReadFile(path); err == nil {
			temp := DefaultConfig
			if err := json.Unmarshal(data, &temp); err == nil {
				cfg = temp
			}
		}
	}

	cachedCfg = &cfg
	cachedPath = path
	cachedModTime = mtime
	return cfg
}

func ReloadConfig() Config {
	configMu.Lock()
	cachedCfg = nil
	cachedPath = ""
	cachedModTime = time.Time{}
	configMu.Unlock()
	return LoadConfig()
}

func SaveConfig(cfg Config) error {
	configMu.Lock()
	defer configMu.Unlock()

	path, err := GetConfigFilePath()
	if err != nil {
		return err
	}

	data, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return err
	}

	if err := os.WriteFile(path, data, 0644); err != nil {
		return err
	}

	cachedCfg = &cfg
	cachedPath = path
	if info, statErr := os.Stat(path); statErr == nil {
		cachedModTime = info.ModTime()
	}
	return nil
}

// Getters with Env -> Config -> Default precedence

func GetDefaultContextTokens() int {
	if v := LoadConfig().DefaultContextTokens; v > 0 {
		return v
	}
	return DefaultConfig.DefaultContextTokens
}

func GetMinContextTokens() int {
	if v := LoadConfig().MinContextTokens; v > 0 {
		return v
	}
	return DefaultConfig.MinContextTokens
}

func GetMaxContextTokens() int {
	if v := LoadConfig().MaxContextTokens; v > 0 {
		return v
	}
	return DefaultConfig.MaxContextTokens
}

func GetContextSafetyTokens() int {
	if v := LoadConfig().ContextSafetyTokens; v > 0 {
		return v
	}
	return DefaultConfig.ContextSafetyTokens
}

func GetSummaryReserveTokens() int {
	if v := LoadConfig().SummaryReserveTokens; v > 0 {
		return v
	}
	return DefaultConfig.SummaryReserveTokens
}

func GetHydrationTokenLimit() int {
	if v := LoadConfig().HydrationTokenLimit; v > 0 {
		return v
	}
	return DefaultConfig.HydrationTokenLimit
}

func GetMaxGrepFileSize() int64 {
	if v := LoadConfig().MaxGrepFileSize; v > 0 {
		return v
	}
	return DefaultConfig.MaxGrepFileSize
}

func GetMaxShellOutputSize() int {
	if v := LoadConfig().MaxShellOutputSize; v > 0 {
		return v
	}
	return DefaultConfig.MaxShellOutputSize
}

func GetGoogleAPIKey() string {
	if key := os.Getenv("GOOGLE_API_KEY"); key != "" {
		return key
	}
	if key := LoadConfig().GoogleAPIKey; key != "" {
		return key
	}
	return DefaultConfig.GoogleAPIKey
}

func GetGoogleGenAIModel() string {
	if m := os.Getenv("GOOGLE_GENAI_MODEL"); m != "" {
		return m
	}
	if m := os.Getenv("SCOOTER_GENAI_MODEL"); m != "" {
		return m
	}
	if m := LoadConfig().GoogleGenAIModel; m != "" {
		return m
	}
	return DefaultConfig.GoogleGenAIModel
}

func GetRKNNLib() string {
	if p := os.Getenv("RKNN_LIB"); p != "" {
		return p
	}
	if p := LoadConfig().RKNNLib; p != "" {
		return p
	}
	return DefaultConfig.RKNNLib
}

func GetRKLLMLib() string {
	if p := os.Getenv("RKLLM_LIB"); p != "" {
		return p
	}
	if p := LoadConfig().RKLLMLib; p != "" {
		return p
	}
	return DefaultConfig.RKLLMLib
}

func GetRKNNModelsDir() string {
	for _, envVar := range []string{"SCOOTER_RKNN_MODELS_DIR", "RKNN_MODEL_DIR"} {
		if dir := strings.TrimSpace(os.Getenv(envVar)); dir != "" {
			return dir
		}
	}
	if dir := strings.TrimSpace(LoadConfig().RKNNModelsDir); dir != "" {
		return dir
	}
	if homeDir, err := os.UserHomeDir(); err == nil {
		candidates := []string{
			filepath.Join(homeDir, "3588-stuff", "rknn-models", "lcm-ssd-1b-rknn"),
			filepath.Join(homeDir, "rknn-models", "lcm-ssd-1b-rknn"),
		}
		for _, candidate := range candidates {
			if info, err := os.Stat(filepath.Join(candidate, "unet", "model.rknn")); err == nil && !info.IsDir() {
				if abs, absErr := filepath.Abs(candidate); absErr == nil {
					return abs
				}
				return candidate
			}
		}
	}
	return filepath.Join("pkg", "rknn", "lcm-ssd-1b-rknn")
}

func GetRKLLMModelsDir() string {
	if dir := strings.TrimSpace(os.Getenv("RKLLM_MODELS_DIR")); dir != "" {
		return dir
	}
	if dir := strings.TrimSpace(LoadConfig().RKLLMModelsDir); dir != "" {
		return dir
	}
	if homeDir, err := os.UserHomeDir(); err == nil {
		return filepath.Join(homeDir, "rkllm-models")
	}
	return "rkllm-models"
}

func GetRKLLMModel() string {
	if env := strings.TrimSpace(os.Getenv("RKLLM_MODEL")); env != "" {
		return env
	}
	if m := strings.TrimSpace(LoadConfig().DefaultModel); m != "" {
		return m
	}
	return DefaultConfig.DefaultModel
}

func GetRKLLMCacheEnabled() bool {
	if os.Getenv("RKLLM_CACHE_ENABLED") == "false" {
		return false
	}
	if os.Getenv("RKLLM_CACHE_ENABLED") == "true" {
		return true
	}
	return LoadConfig().RKLLMCacheEnabled
}

func GetRKLLMEnableThinking() bool {
	if os.Getenv("RKLLM_ENABLE_THINKING") == "false" || os.Getenv("SCOOTER_RKLLM_ENABLE_THINKING") == "false" {
		return false
	}
	if os.Getenv("RKLLM_ENABLE_THINKING") == "true" || os.Getenv("SCOOTER_RKLLM_ENABLE_THINKING") == "true" {
		return true
	}
	return LoadConfig().RKLLMEnableThinking
}

func GetRKLLMCachePath() string {
	if p := os.Getenv("RKLLM_CACHE_PATH"); p != "" {
		return p
	}
	if p := LoadConfig().RKLLMCachePath; p != "" {
		return p
	}
	return ""
}

func GetDBPath() string {
	if p := os.Getenv("SCOOTER_DB_PATH"); p != "" {
		return p
	}
	if p := LoadConfig().DBPath; p != "" {
		return p
	}
	if cacheDir, err := os.UserCacheDir(); err == nil {
		return filepath.Join(cacheDir, "scooter", "knowledge.sqlite")
	}
	return filepath.Join(".cache", "scooter", "knowledge.sqlite")
}

func GetBGEM3ModelDir() string {
	if p := os.Getenv("SCOOTER_BGE_M3_MODEL_DIR"); p != "" {
		return p
	}
	if p := LoadConfig().BGEM3ModelDir; p != "" {
		return p
	}
	return ""
}

func GetConfiguredRKNNModel() string {
	if env := strings.TrimSpace(os.Getenv("SCOOTER_RKNN_MODEL")); env != "" {
		return env
	}
	if env := strings.TrimSpace(os.Getenv("RKNN_MODEL")); env != "" {
		return env
	}
	if def := strings.TrimSpace(LoadConfig().DefaultRKNNModel); def != "" {
		return def
	}
	return DefaultConfig.DefaultRKNNModel
}

func GetConfiguredRKNNVisionModel() string {
	if env := strings.TrimSpace(os.Getenv("SCOOTER_RKNN_VISION_MODEL")); env != "" {
		return env
	}
	if env := strings.TrimSpace(os.Getenv("RKNN_VISION_MODEL")); env != "" {
		return env
	}
	if def := strings.TrimSpace(LoadConfig().DefaultRKNNVisionModel); def != "" {
		return def
	}
	return DefaultConfig.DefaultRKNNVisionModel
}

func GetConfiguredRKNNYOLOModel() string {
	if env := strings.TrimSpace(os.Getenv("SCOOTER_RKNN_YOLO_MODEL")); env != "" {
		return env
	}
	if env := strings.TrimSpace(os.Getenv("RKNN_YOLO_MODEL")); env != "" {
		return env
	}
	if env := strings.TrimSpace(os.Getenv("SCOOTER_RKNN_DETECTION_MODEL")); env != "" {
		return env
	}
	if env := strings.TrimSpace(os.Getenv("RKNN_DETECTION_MODEL")); env != "" {
		return env
	}
	if def := strings.TrimSpace(LoadConfig().DefaultRKNNYOLOModel); def != "" {
		return def
	}
	return DefaultConfig.DefaultRKNNYOLOModel
}

func GetCacheFile() string {
	if p := os.Getenv("SCOOTER_CACHE_FILE"); p != "" {
		return p
	}
	if p := LoadConfig().CacheFile; p != "" {
		return p
	}
	if userCache, err := os.UserCacheDir(); err == nil {
		return filepath.Join(userCache, "scooter", "scooter.json")
	}
	return "scooter.json"
}

func GetCacheDir() string {
	if p := os.Getenv("SCOOTER_CACHE_DIR"); p != "" {
		return p
	}
	if p := LoadConfig().CacheDir; p != "" {
		return p
	}
	if userCache, err := os.UserCacheDir(); err == nil {
		return filepath.Join(userCache, "scooter")
	}
	return ".cache"
}

func GetTaskPath() string {
	if p := os.Getenv("SCOOTER_TASK_PATH"); p != "" {
		return p
	}
	if p := LoadConfig().TaskPath; p != "" {
		return p
	}
	targetDir := ""
	if cwd, err := os.Getwd(); err == nil {
		targetDir, _ = filepath.Abs(cwd)
	}
	hash := sha256.Sum256([]byte(targetDir))
	hashHex := fmt.Sprintf("%x", hash)[:12]
	base := filepath.Base(targetDir)
	if base == "" || base == "." || base == "/" {
		base = "root"
	}
	filename := fmt.Sprintf("tasks_%s_%s.json", base, hashHex)

	if userCache, err := os.UserCacheDir(); err == nil {
		dir := filepath.Join(userCache, "scooter")
		_ = os.MkdirAll(dir, 0755)
		return filepath.Join(dir, filename)
	}
	return filename
}

func GetLogFilePath() string {
	if p := strings.TrimSpace(os.Getenv("SCOOTER_LOG_FILE")); p != "" {
		return p
	}
	if p := strings.TrimSpace(LoadConfig().LogFile); p != "" {
		return p
	}
	return "/tmp/scooter.log"
}

func GetDebugEnabled() bool {
	if val := strings.TrimSpace(os.Getenv("SCOOTER_DEBUG")); val != "" {
		if val == "0" || strings.EqualFold(val, "false") || strings.EqualFold(val, "off") || strings.EqualFold(val, "no") {
			return false
		}
		return true
	}
	return LoadConfig().Debug
}

func GetRKLLMContextLen() int {
	for _, env := range []string{"RKLLM_CONTEXT_LEN", "RKLLM_CONTEXT"} {
		if val := strings.TrimSpace(os.Getenv(env)); val != "" {
			var n int
			if _, err := fmt.Sscanf(val, "%d", &n); err == nil && n > 0 {
				return n
			}
		}
	}
	if v := LoadConfig().RKLLMContextLen; v > 0 {
		return v
	}
	return 0
}

func GetConfiguredCollection() string {
	if p := strings.TrimSpace(os.Getenv("SCOOTER_COLLECTION")); p != "" {
		return p
	}
	if v := LoadConfig().Collection; v != "" {
		return v
	}
	return "main"
}
