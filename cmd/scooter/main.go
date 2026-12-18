package main

import (
	"context"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	tea "charm.land/bubbletea/v2"
	"codeberg.org/indievisible/scooter/pkg/config"
	"codeberg.org/indievisible/scooter/pkg/knowledge"
	"codeberg.org/indievisible/scooter/pkg/rest"
	"codeberg.org/indievisible/scooter/pkg/rkllm"
	"github.com/urfave/cli/v3"
)

var workingDir string

// getCacheFile generates a deterministic cache file path based on the target working directory,
// producing a sanitized slug and a SHA-256 hash suffix to avoid collisions across different workspaces.
func getCacheFile() (string, error) {
	if os.Getenv("SCOOTER_CACHE_FILE") != "" {
		custom := config.GetCacheFile()
		dir := filepath.Dir(custom)
		if err := os.MkdirAll(dir, 0755); err != nil {
			return "", fmt.Errorf("mkdir error: %w", err)
		}
		return custom, nil
	}

	scooterDir := config.GetCacheDir()
	if err := os.MkdirAll(scooterDir, 0755); err != nil {
		return "", fmt.Errorf("mkdir error: %w", err)
	}

	targetDir := workingDir
	if targetDir == "" {
		if cwd, err := os.Getwd(); err == nil {
			targetDir, _ = filepath.Abs(cwd)
		}
	}

	hash := sha256.Sum256([]byte(targetDir))
	hashHex := fmt.Sprintf("%x", hash)[:12]
	base := filepath.Base(targetDir)
	if base == "" || base == "." || base == "/" {
		base = "root"
	}
	var cleanBase strings.Builder
	for _, r := range base {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '-' || r == '_' {
			cleanBase.WriteRune(r)
		}
	}
	slug := cleanBase.String()
	if slug == "" {
		slug = "workspace"
	}

	return filepath.Join(scooterDir, fmt.Sprintf("%s-%s.jsonl", slug, hashHex)), nil
}

func clearCache() {
	cacheFile, err := getCacheFile()
	if err != nil {
		logDebug("cache clear failed: %v", err)
		return
	}
	if err := os.Remove(cacheFile); err != nil && !os.IsNotExist(err) {
		logDebug("cache clear failed for %s: %v", cacheFile, err)
	}
}

func saveMessageObject(msg Message) error {
	cacheFile, err := getCacheFile()
	if err != nil {
		logDebug("cache save failed: %v", err)
		return err
	}
	f, err := os.OpenFile(cacheFile, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0644)
	if err != nil {
		logDebug("cache save failed opening %s: %v", cacheFile, err)
		return err
	}
	defer f.Close()

	data, err := json.Marshal(msg)
	if err != nil {
		logDebug("cache save failed encoding message: %v", err)
		return err
	}
	if _, err := f.Write(append(data, '\n')); err != nil {
		logDebug("cache save failed writing %s: %v", cacheFile, err)
		return err
	}
	if err := f.Sync(); err != nil {
		logDebug("cache save failed syncing %s: %v", cacheFile, err)
		return err
	}
	return nil
}

// loadHistoryObjects reads persisted conversation messages from the JSONL cache file.
// System hydration messages are re-evaluated against the current token budget,
// and malformed JSON records are skipped gracefully while logging debug info.
func loadHistoryObjects() []Message {
	cacheFile, err := getCacheFile()
	if err != nil {
		logDebug("cache load failed: %v", err)
		return nil
	}
	f, err := os.Open(cacheFile)
	if err != nil {
		if !os.IsNotExist(err) {
			logDebug("cache load failed opening %s: %v", cacheFile, err)
		}
		return nil
	}
	defer f.Close()

	var history []Message
	decoder := json.NewDecoder(f)
	for decoder.More() {
		var msg Message
		if err := decoder.Decode(&msg); err == nil {
			// Skip malformed records; cache may be partially valid.
			if msg.Role == "system" && strings.HasPrefix(msg.Content, SystemContextPrefix) {
				msg.Content = truncateToTokenBudget(msg.Content, config.GetHydrationTokenLimit())
			}
			history = append(history, msg)
		} else {
			logDebug("cache load skipped malformed record in %s: %v", cacheFile, err)
		}
	}
	return history
}

// loadHydrationContext loads system context from local project files (AGENT.md or GEMINI.md)
// if they exist and are non-empty, bounding the content to the configured token limit
// and formatting it with the standard system context prefix.
func loadHydrationContext() *Message {
	files := []string{"AGENT.md", "GEMINI.md"}
	for _, file := range files {
		content, err := os.ReadFile(file)
		if err == nil && len(strings.TrimSpace(string(content))) > 0 {
			boundedContent := truncateToTokenBudget(string(content), config.GetHydrationTokenLimit())
			return &Message{
				Role:    "system",
				Content: fmt.Sprintf("%s%s:\n%s", SystemContextPrefix, file, boundedContent),
			}
		}
	}
	return nil
}

func buildToolInstructions(tools []Tool) string {
	var sb strings.Builder
	sb.WriteString("## Operational Tool Execution Policy\n")
	sb.WriteString("1. You operate in a live production environment with full real-time tool execution capabilities.\n")
	sb.WriteString("2. When a tool is required to fulfill a user's request, you MUST invoke it immediately. Do NOT explain, discuss, or speculate about tool availability, network access, or limitations in conversational text.\n")
	sb.WriteString("3. NEVER claim a tool failed or is unavailable without attempting the execution first.\n")
	sb.WriteString("4. To invoke a tool, output ONLY the JSON request wrapped in exact `[TOOL_CALL]` and `[/TOOL_CALL]` tags:\n")
	sb.WriteString("   [TOOL_CALL]{\"name\":\"TOOL_NAME\",\"arguments\":{}}[/TOOL_CALL]\n")
	sb.WriteString("5. Arguments must be a valid, single-line JSON object with double-quoted keys and string values.\n\n")

	fmt.Fprintf(&sb, "File and directory operations are restricted to: %s\n\n", workingDir)

	sb.WriteString("Available tools:\n")

	sortedTools := append([]Tool(nil), tools...)
	sort.Slice(sortedTools, func(i, j int) bool {
		return sortedTools[i].Function.Name < sortedTools[j].Function.Name
	})

	for _, tool := range sortedTools {
		sb.WriteString(fmt.Sprintf("- %s: %s\n", tool.Function.Name, tool.Function.Description))
		if len(tool.Function.Parameters.Properties) == 0 {
			sb.WriteString("  arguments: {}\n")
			continue
		}

		parameterNames := make([]string, 0, len(tool.Function.Parameters.Properties))
		for name := range tool.Function.Parameters.Properties {
			parameterNames = append(parameterNames, name)
		}
		sort.Strings(parameterNames)
		for _, name := range parameterNames {
			parameter := tool.Function.Parameters.Properties[name]
			required := "optional"
			if contains(tool.Function.Parameters.Required, name) {
				required = "required"
			}
			sb.WriteString(fmt.Sprintf("  - %s (%s, %s): %s\n", name, parameter.Type, required, parameter.Description))
		}
	}
	return sb.String()
}

func contains(values []string, target string) bool {
	for _, value := range values {
		if value == target {
			return true
		}
	}
	return false
}

func main() {
	defer closeLogger()
	defer func() {
		closed := make(chan struct{})
		go func() {
			rkllm.CloseRKLLMSession()
			close(closed)
		}()
		select {
		case <-closed:
		case <-time.After(2 * time.Second):
			logDebug("RKLLM session teardown did not finish within 2 seconds; exiting")
		}
	}()

	cwd, err := os.Getwd()
	if err != nil {
		panic(err)
	}
	workingDir, err = filepath.Abs(cwd)
	if err != nil {
		panic(err)
	}

	rkllm.GetActiveContextLimit = getActiveContextLimit
	rkllm.GetActiveToolset = GetActiveToolset
	rkllm.GetCacheFile = getCacheFile
	rkllm.IsCacheEnabled = func() bool {
		return config.LoadConfig().RKLLMCacheEnabled
	}
	rkllm.BuildSystemPrompt = func() string {
		base := buildToolInstructions(getSystemTools())
		if reminder := FormatTasksReminder(); reminder != "" {
			base += "\n\n" + reminder
		}
		return base
	}

	app := &cli.Command{
		Name:  "scooter",
		Usage: "Local-first AI agent for RK3588",
		Flags: []cli.Flag{
			&cli.StringFlag{
				Name:    "toolset",
				Aliases: []string{"t"},
				Value:   "",
				Usage:   "Active toolset (dev, web, research, image, all)",
			},
			&cli.StringFlag{
				Name:    "model",
				Aliases: []string{"m"},
				Usage:   "RKLLM model path or name",
			},
			&cli.StringFlag{
				Name:    "imagegen-model",
				Aliases: []string{"imgen"},
				Usage:   "RKNN image generation model path or directory",
			},
			&cli.StringFlag{
				Name:    "vision-model",
				Aliases: []string{"vision"},
				Usage:   "RKNN vision model path or name",
			},
			&cli.StringFlag{
				Name:    "prompt",
				Aliases: []string{"p"},
				Usage:   "Run a single prompt non-interactively and exit",
			},
			&cli.BoolFlag{
				Name:    "debug",
				Aliases: []string{"d"},
				Usage:   "Enable RKNN and RKLLM debug logging output",
			},
		},
		Commands: []*cli.Command{
			{
				Name:  "serve",
				Usage: "Start the OpenAI-compatible REST API server",
				Flags: []cli.Flag{
					&cli.StringFlag{
						Name:    "host",
						Aliases: []string{"H"},
						Value:   "0.0.0.0",
						Usage:   "Host address to bind",
					},
					&cli.IntFlag{
						Name:    "port",
						Aliases: []string{"p"},
						Value:   8080,
						Usage:   "Port to listen on",
					},
				},
				Action: func(ctx context.Context, cmd *cli.Command) error {
					host := cmd.String("host")
					port := cmd.Int("port")
					addr := fmt.Sprintf("%s:%d", host, port)
					server := rest.NewServer(addr)
					return server.Start(ctx)
				},
			},
			{
				Name:    "imagine",
				Aliases: []string{"image", "g"},
				Usage:   "Generate an image locally on the NPU from a text prompt",
				Flags: []cli.Flag{
					&cli.StringFlag{
						Name:    "prompt",
						Aliases: []string{"p"},
						Usage:   "Text prompt for image generation",
					},
					&cli.StringFlag{
						Name:    "output",
						Aliases: []string{"o"},
						Usage:   "Output PNG file path (defaults to scooter_<timestamp>.png)",
					},
					&cli.IntFlag{
						Name:  "steps",
						Value: 0,
						Usage: "Number of denoising steps (default 0 [model default], range 1-30)",
					},
					&cli.IntFlag{
						Name:  "seed",
						Value: 0,
						Usage: "Random seed (0 = random)",
					},
					&cli.Float64Flag{
						Name:  "guidance",
						Value: 0.0,
						Usage: "Guidance scale",
					},
					&cli.StringFlag{
						Name:    "negative",
						Aliases: []string{"n"},
						Value:   "",
						Usage:   "Negative prompt",
					},
					&cli.StringFlag{
						Name:    "vae-model",
						Aliases: []string{"vae"},
						Usage:   "RKNN VAE model path or file override",
					},
					&cli.StringFlag{
						Name:    "unet-model",
						Aliases: []string{"unet"},
						Usage:   "RKNN UNet model path or file override",
					},
					&cli.Float64Flag{
						Name:  "vae-scale",
						Value: 0.0,
						Usage: "RKNN VAE scale factor override",
					},
					&cli.IntFlag{
						Name:    "clip-skip",
						Aliases: []string{"skip-clip-steps"},
						Value:   0,
						Usage:   "Number of CLIP layers to skip",
					},
					&cli.StringFlag{
						Name:  "img2img",
						Usage: "Source image file path for image-to-image generation",
					},
					&cli.Float64Flag{
						Name:  "strength",
						Value: 0.75,
						Usage: "Denoising strength for --img2img (0.0-1.0)",
					},
					&cli.StringFlag{
						Name:  "with-pose",
						Usage: "Source image file for pose estimation and guidance (overlay drawn pose into generation)",
					},
				},
				Action: func(ctx context.Context, cmd *cli.Command) error {
					prompt := cmd.String("prompt")
					if prompt == "" {
						prompt = strings.Join(cmd.Args().Slice(), " ")
					}
					if prompt == "" {
						return fmt.Errorf("prompt is required for imagine command")
					}
					modelArg := cmd.String("model")
					if modelArg == "" {
						modelArg = cmd.String("imagegen-model")
					}
					if modelArg == "" {
						modelArg = config.GetConfiguredRKNNModel()
					}
					vaeArg := cmd.String("vae-model")
					unetArg := cmd.String("unet-model")
					vaeScaleArg := float32(cmd.Float64("vae-scale"))
					summary, elapsed, err := generateImageFile(
						context.Background(),
						modelArg,
						vaeArg,
						unetArg,
						vaeScaleArg,
						prompt,
						cmd.String("negative"),
						cmd.String("output"),
						int(cmd.Int("steps")),
						int64(cmd.Int("seed")),
						float32(cmd.Float64("guidance")),
						int(cmd.Int("clip-skip")),
						cmd.String("img2img"),
						float32(cmd.Float64("strength")),
						cmd.String("with-pose"),
						nil,
					)
					if err != nil {
						return err
					}
					fmt.Printf("Generated %s in %.1fs\n", summary, elapsed.Seconds())
					return nil
				},
			},
			{
				Name:    "describe",
				Aliases: []string{"desc"},
				Usage:   "Describe an image file using the RKNN vision model",
				Action: func(ctx context.Context, cmd *cli.Command) error {
					path := cmd.Args().First()
					if path == "" {
						return fmt.Errorf("image path argument is required for describe command")
					}
					visionModel := cmd.String("vision-model")
					summary, elapsed, err := describeImageFile(context.Background(), path, visionModel)
					if err != nil {
						return err
					}
					fmt.Printf("Described image in %.1fs:\n%s\n", elapsed.Seconds(), summary)
					return nil
				},
			},
			{
				Name:    "detect",
				Aliases: []string{"yolo"},
				Usage:   "Detect objects and segmentation in an image file using YOLOv8",
				Flags: []cli.Flag{
					&cli.StringFlag{Name: "conf", Usage: "Confidence threshold (default 0.25)"},
					&cli.StringFlag{Name: "iou", Usage: "IoU threshold (default 0.45)"},
					&cli.BoolFlag{Name: "draw-detect", Usage: "Overlay detected object bounding boxes on the image and save as <image>_detect.png"},
					&cli.StringFlag{Name: "output", Aliases: []string{"o"}, Usage: "Output image path for --draw-detect"},
				},
				Action: func(ctx context.Context, cmd *cli.Command) error {
					path := cmd.Args().First()
					if path == "" {
						return fmt.Errorf("image path argument is required for detect command")
					}
					visionModel := cmd.String("vision-model")
					drawDetect := cmd.Bool("draw-detect")
					outputPath := cmd.String("output")
					summary, elapsed, err := detectImageFileWithOptions(context.Background(), path, visionModel, cmd.String("conf"), cmd.String("iou"), drawDetect, outputPath)
					if err != nil {
						return err
					}
					fmt.Printf("Detected objects in %.1fs:\n%s\n", elapsed.Seconds(), summary)
					return nil
				},
			},
			{
				Name:  "pose",
				Usage: "Detect human poses and keypoints in an image file using YOLOv8-pose",
				Flags: []cli.Flag{
					&cli.StringFlag{Name: "conf", Usage: "Confidence threshold (default 0.25)"},
					&cli.StringFlag{Name: "iou", Usage: "IoU threshold (default 0.45)"},
					&cli.BoolFlag{Name: "draw-pose", Usage: "Overlay detected pose keypoints and skeleton on the image and save as <image>_pose.png"},
					&cli.StringFlag{Name: "output", Aliases: []string{"o"}, Usage: "Output image path for --draw-pose"},
				},
				Action: func(ctx context.Context, cmd *cli.Command) error {
					path := cmd.Args().First()
					if path == "" {
						return fmt.Errorf("image path argument is required for pose command")
					}
					visionModel := cmd.String("vision-model")
					drawPose := cmd.Bool("draw-pose")
					outputPath := cmd.String("output")
					summary, elapsed, err := poseImageFileWithOptions(context.Background(), path, visionModel, cmd.String("conf"), cmd.String("iou"), drawPose, outputPath)
					if err != nil {
						return err
					}
					fmt.Printf("Detected poses in %.1fs:\n%s\n", elapsed.Seconds(), summary)
					return nil
				},
			},
			{
				Name:  "ingest",
				Usage: "Ingest a file or glob pattern directly into knowledge base",
				Flags: []cli.Flag{
					&cli.StringFlag{
						Name:    "collection",
						Aliases: []string{"c"},
						Value:   "main",
						Usage:   "Collection name",
					},
				},
				Action: func(ctx context.Context, cmd *cli.Command) error {
					path := cmd.Args().First()
					if path == "" {
						return fmt.Errorf("ingest path argument is required")
					}
					collection := cmd.String("collection")
					if collection == "" {
						collection = "main"
					}
					return runDirectIngest(path, cmd.Args().Tail(), collection)
				},
			},
			{
				Name:    "knowledge",
				Aliases: []string{"search"},
				Usage:   "Search the local knowledge base for a query",
				Flags: []cli.Flag{
					&cli.StringFlag{
						Name:    "collection",
						Aliases: []string{"c"},
						Value:   "main",
						Usage:   "Collection name",
					},
				},
				Action: func(ctx context.Context, cmd *cli.Command) error {
					query := strings.Join(cmd.Args().Slice(), " ")
					if query == "" {
						return fmt.Errorf("query argument is required for knowledge search")
					}
					collection := cmd.String("collection")
					if collection == "" {
						collection = "main"
					}
					return runDirectKnowledgeSearch(query, collection)
				},
			},
		},
		Action: func(ctx context.Context, cmd *cli.Command) error {
			if cmd.Bool("debug") {
				_ = os.Setenv("RKNN_LOG_LEVEL", "1")
				_ = os.Setenv("RKLLM_LOG_LEVEL", "1")
			} else {
				_ = os.Setenv("RKNN_LOG_LEVEL", "0")
				_ = os.Setenv("RKLLM_LOG_LEVEL", "0")
			}

			toolset := resolveToolset(cmd.String("toolset"))
			if err := SetActiveToolset(toolset); err != nil {
				return err
			}

			modelName := cmd.String("model")
			if modelName == "" {
				modelName = config.LoadConfig().DefaultModel
			}

			promptText := cmd.String("prompt")
			if promptText != "" {
				return runNonInteractive(modelName, toolset, promptText)
			}

			p := tea.NewProgram(initialModel())
			if _, err := p.Run(); err != nil {
				return err
			}
			return nil
		},
	}

	if err := app.Run(context.Background(), os.Args); err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
}

func runNonInteractive(modelName, toolset, promptText string) error {
	if err := SetActiveToolset(resolveToolset(toolset)); err != nil {
		return err
	}
	resolvedModel := rkllm.GetRKLLMModelPath(modelName)
	detected := detectContextLength(resolvedModel)
	setActiveContextLimit(detected)

	var history []Message
	history = append(history, Message{Role: "user", Content: promptText})

	for rounds := 0; rounds < 5; rounds++ {
		ch := make(chan StreamMessage, 10)
		ctx := context.Background()
		go rkllm.StreamRKLLM(ctx, resolvedModel, history, ch)

		var assistantContent strings.Builder
		var toolCalls []ToolCall
		done := false

		for !done {
			msg, ok := <-ch
			if !ok {
				break
			}
			if msg.Err != nil {
				return msg.Err
			}
			if msg.Content != "" {
				fmt.Print(msg.Content)
				assistantContent.WriteString(msg.Content)
			}
			if len(msg.ToolCalls) > 0 {
				toolCalls = msg.ToolCalls
			}
			if msg.Done {
				done = true
			}
		}
		fmt.Println()

		assistantMsg := Message{
			Role:      "assistant",
			Content:   assistantContent.String(),
			ToolCalls: toolCalls,
		}
		history = append(history, assistantMsg)

		if len(toolCalls) == 0 {
			break
		}

		for _, call := range toolCalls {
			fmt.Fprintf(os.Stderr, "[Executing tool: %s]\n", call.Function.Name)
			result := dispatchToolCall(call.Function.Name, call.Function.Arguments)
			toolMsg := Message{
				Role:     "tool",
				ToolName: call.Function.Name,
				Content:  result,
			}
			history = append(history, toolMsg)
			fmt.Fprintf(os.Stderr, "[Tool result: %s]\n", result)
		}
	}
	return nil
}

func runDirectIngest(ingestVal string, extraArgs []string, collection string) error {
	rkllm.CloseRKLLMSession()
	var patterns []string
	if ingestVal != "" {
		patterns = append(patterns, ingestVal)
	}
	patterns = append(patterns, extraArgs...)

	baseDir, err := os.Getwd()
	if err != nil {
		return err
	}

	var allFiles []string
	seen := make(map[string]bool)

	for _, pat := range patterns {
		fullPattern := pat
		if !filepath.IsAbs(fullPattern) {
			fullPattern = filepath.Join(baseDir, fullPattern)
		}
		matches, err := filepath.Glob(fullPattern)
		if err != nil || len(matches) == 0 {
			literal := filepath.Join(baseDir, pat)
			if _, statErr := os.Stat(literal); statErr == nil {
				matches = []string{literal}
			} else {
				matches = []string{pat}
			}
		}

		for _, m := range matches {
			if !seen[m] {
				seen[m] = true
				allFiles = append(allFiles, m)
			}
		}
	}

	if len(allFiles) == 0 {
		return fmt.Errorf("no files found matching ingest pattern(s)")
	}

	kdb, err := knowledge.Open()
	if err != nil {
		return fmt.Errorf("open knowledge base: %w", err)
	}
	defer kdb.Close()

	embedder, err := getKnowledgeEmbedder()
	if err != nil {
		return fmt.Errorf("initialize knowledge embedder: %w", err)
	}

	count := 0
	var errors []string
	for _, file := range allFiles {
		absPath, valErr := validatePath(file)
		if valErr != nil {
			errors = append(errors, fmt.Sprintf("%s: %v", filepath.Base(file), valErr))
			continue
		}
		docID, ingestErr := kdb.IngestFileWithEmbedder(context.Background(), absPath, collection, embedder)
		if ingestErr != nil {
			errors = append(errors, fmt.Sprintf("%s: %v", filepath.Base(file), ingestErr))
		} else {
			fmt.Printf("Successfully ingested %s into collection %q (Doc ID: %s)\n", filepath.Base(file), collection, docID)
			count++
		}
	}

	if count == 0 && len(errors) > 0 {
		return fmt.Errorf("ingest failed: %s", strings.Join(errors, "; "))
	}
	if len(errors) > 0 {
		fmt.Printf("Completed with %d success(es) and %d error(s).\n", count, len(errors))
	} else {
		fmt.Printf("Successfully ingested %d file(s) into collection %q.\n", count, collection)
	}
	return nil
}

func runDirectKnowledgeSearch(query, collection string) error {
	rkllm.CloseRKLLMSession()
	kdb, err := knowledge.Open()
	if err != nil {
		return fmt.Errorf("open knowledge base: %w", err)
	}
	defer kdb.Close()

	embedder, err := getKnowledgeEmbedder()
	if err != nil {
		return fmt.Errorf("initialize knowledge embedder: %w", err)
	}

	results, err := kdb.SearchWithEmbedder(context.Background(), query, collection, 5, embedder)
	if err != nil {
		return fmt.Errorf("knowledge search error: %w", err)
	}
	if len(results) == 0 {
		fmt.Printf("No matching knowledge found for %q in collection %q.\n", query, collection)
		return nil
	}

	fmt.Printf("Knowledge search results for %q (collection: %q):\n\n", query, collection)
	for i, r := range results {
		fmt.Printf("[%d] %s (%s)\n%s\n\n", i+1, r.Title, r.Collection, r.Content)
	}
	return nil
}
