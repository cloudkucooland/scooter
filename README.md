# scooter

`scooter` is a local-first AI agent designed for the Rockchip RK3588 platform (tested on the 32GB FriendlyElec CM3588), leveraging hardware NPU acceleration via `librkllmrt.so` (LLMs) and `librknnrt.so` (image generation, object detection, pose estimation, and vision models). Built in Go, it features an interactive terminal user interface (TUI) powered by Bubble Tea and provides modular toolsets for software development, local image generation, image description, pose guidance, knowledge embedding, and workflow automation.

## Features

- **RK3588 NPU Acceleration:** Direct execution of local `.rkllm` language models and `.rknn` diffusion/vision models using `ebitengine/purego` with thread-safe NPU core scheduling and mutex synchronization.
- **Local Image Generation & Img2Img / Pose Guidance (`imagine`):** Generate images locally on the NPU from text prompts using CLIP tokenization and UNet/VAE pipelines via the `generate_image` tool, `/imagine` TUI command, or `scooter imagine` subcommand. Supports output path, denoising steps, seed, guidance, negative prompts, **Image-to-Image (`--img2img`, `--strength`)**, and **Pose Guidance (`--with-pose`)** to detect human poses using YOLOv8-pose and overlay pose skeletons into the diffusion generation pipeline.
- **Object Detection & Segmentation (`detect`):** Detect objects and bounding boxes using YOLOv8 models (`scooter detect`).
- **Pose Estimation & Keypoints (`pose`):** Detect human poses and 17 COCO keypoints using YOLOv8-pose (`scooter pose`).
- **Local Image Description (`describe`):** Describe and analyze images locally using RKNN vision models (such as `resnet50-v2`) via the `describe_image` tool or `scooter describe`.
- **Knowledge Embedding & Retrieval (`knowledge` / `ingest`):** Semantic knowledge base powered by BGE-M3 embedding models (`pkg/knowledge`), supporting ingestion and retrieval via CLI subcommands or TUI commands.
- **Procedural Multi-Turn Tasks (PNS):** Autonomous multi-step execution using procedural-next-step internal prompts set by the model. Stuck tasks can be cleared at any time using the `/cleartasks` TUI command.
- **Interactive TUI:** Built with Charm Bracelet (`bubbletea`, `bubbles`, `lipgloss`) for a rich terminal experience with slash commands (`/toolset`, `/imagine`, `/ingest`, `/cleartasks`, etc.).
- **Modular Toolsets:**
  - **Development (`dev`):** Workspace tools for reading/writing files, searching (`grep`), running shell commands, and managing codebases.
  - **Web (`web`):** URL fetching and web content retrieval tool (`web_fetch`).
  - **Image (`image` / `imagine`):** Local NPU image generation, description, and pose/detection guidance.
  - **Research (`research`):** Research-oriented toolsets.
  - **All (`all`):** Combines development, web, and image toolsets.
- **Context Management & Auto-Compaction:** Intelligent context window handling with automatic history summarization and JSONL session caching per workspace.
- **Hybrid / Fallback Support:** Optional integration with Google GenAI SDK (`google.golang.org/genai`).

## Requirements

- **Hardware:** Rockchip RK3588 SoC (e.g., FriendlyElec CM3588, Orange Pi 5, Rock 5) with NPU support.
- **Software:**
  - Go 1.26+
  - RKLLM runtime library (`librkllmrt.so`)
  - RKNN runtime library (`librknnrt.so`)
  - RKLLM model files & RKNN model directories (e.g., LCM-SSD-1B diffusion model, YOLOv8 pose model, and ResNet50-v2 vision model).

## Installation & Building

```bash
git clone https://codeberg.org/indievisible/scooter.git
cd scooter
go build -o scooter .
```

## CLI Usage & Subcommands

Scooter uses clean subcommands powered by `urfave/cli/v3`:

- **Interactive TUI:**
  ```bash
  scooter
  ```
- **Non-interactive Prompt:**
  ```bash
  scooter --prompt "explain this codebase"
  ```
- **Image Generation (Imagine / Img2Img / Pose Guidance):**
  ```bash
  scooter imagine "a red scooter parked on a cobblestone street at sunset" --steps 8 --guidance 1.5 --output scooter.png
  scooter imagine "transform into cybernetic art" --img2img input.png --strength 0.75 --output out.png
  scooter imagine "a cyborg martial artist in dynamic action pose" --with-pose reference_pose.png --strength 0.8 --output cyborg.png
  ```
- **Image Description:**
  ```bash
  scooter describe input.jpg
  ```
- **Object Detection (YOLOv8):**
  ```bash
  scooter detect input.jpg --conf 0.3 --iou 0.45 --draw-detect --output input_detect.png
  ```
- **Pose Estimation (YOLOv8-pose):**
  ```bash
  scooter pose input.jpg --draw-pose --output input_pose.png
  ```
- **Knowledge Ingestion:**
  ```bash
  scooter ingest ./docs --collection main
  ```
- **Knowledge Search:**
  ```bash
  scooter knowledge "how does the scheduler work"
  ```

## Configuration & Environment Variables

Scooter uses `pkg/config` as the central configuration hub for both TUI and CLI invocations. Configuration is loaded with the following precedence:
1. **Environment Variables**
2. **JSON Configuration File** (`$XDG_CONFIG_HOME/scooter/config.json` or custom path via `SCOOTER_CONFIG_FILE`)
3. **Default Built-in Constants**

### Supported Configuration Options (`config.json` keys & ENV vars):

| Configuration Key / JSON Field | Environment Variable(s) | Description | Default |
|--------------------------------|-------------------------|-------------|---------|
| `default_model` / `rkllm_model` | `RKLLM_MODEL` | Active LLM model name / path | `qwen3-4b` |
| `rkllm_models_dir` | `RKLLM_MODELS_DIR` | Directory containing RKLLM models | `rkllm-models` |
| `rkllm_lib` | `RKLLM_LIB` | Path to `librkllmrt.so` | `/usr/lib/librkllmrt.so` |
| `default_rknn_model` | `SCOOTER_RKNN_MODEL`, `RKNN_MODEL` | Active RKNN diffusion model directory | `lcm-ssd-1b-rknn` |
| `default_rknn_vision_model` | `SCOOTER_RKNN_VISION_MODEL`, `RKNN_VISION_MODEL` | Active RKNN vision model file | `resnet50-v2-7.rknn` |
| `rknn_models_dir` | `SCOOTER_RKNN_MODELS_DIR`, `RKNN_MODEL_DIR` | Directory containing RKNN models | Platform default / `pkg/rknn/...` |
| `rknn_lib` | `RKNN_LIB` | Path to `librknnrt.so` | `/usr/lib/librknnrt.so` |
| `default_toolset` | — | Default active toolset (`dev`, `web`, `image`, `research`, `all`) | `all` |
| `db_path` | `SCOOTER_DB_PATH` | Path to knowledge SQLite database | User cache directory |
| `bge_m3_model_dir` | `SCOOTER_BGE_M3_MODEL_DIR` | Path to BGE-M3 embedding model directory | `""` |
| `collection` | `SCOOTER_COLLECTION` | Active knowledge collection name | `main` |
| `google_api_key` | `GOOGLE_API_KEY` | API key for Google GenAI fallback | `""` |
| `google_genai_model` | `GOOGLE_GENAI_MODEL`, `SCOOTER_GENAI_MODEL` | Google GenAI fallback model | `gemini-3.5-flash` |
| `debug` | `SCOOTER_DEBUG` | Enable debug logging | `true` |

Additional environment variables:
- `SCOOTER_CONFIG_FILE`: Path to custom configuration JSON file.
- `SCOOTER_CONFIG_DIR`: Path to custom configuration directory.
- `SCOOTER_CACHE_FILE`: Path to session cache file.
- `SCOOTER_CACHE_DIR`: Path to session cache directory.
- `SCOOTER_TASK_PATH`: Path to multi-turn task state file.
- `RKLLM_CACHE_ENABLED`: Enable/disable RKLLM caching (`true`/`false`).
- `RKLLM_CACHE_PATH`: Path to RKLLM model cache.
- `RKLLM_CONTEXT_LEN` / `RKLLM_CONTEXT`: Context length override for RKLLM.

## License

See Codeberg repository for license and contributions.
