# ComfyUI-SDCPP-Metal

ComfyUI custom nodes that load and run diffusion models (including **MOSS-Image**, **Flux**, **SD3.5**, **SDXL**, and **SD1.5**) natively on **macOS Apple Silicon Metal** using `libstable-diffusion.dylib` from `stable-diffusion.cpp` via `ctypes`.

Models stay loaded in Apple Silicon unified memory across runs, and you can pass both `init_image` (img2img) and `ref_image` (for reference-based editing such as **MOSS-Image HQ Edit**).

---

## 1. Prerequisites

- **macOS (Apple Silicon / arm64)** with Metal support
- **ComfyUI** installed (with `torch` and `numpy` in its Python environment)
- **`stable-diffusion.cpp` macOS Metal release** containing `libstable-diffusion.dylib`
  - By default, the node looks for:
    `/Users/osx/Downloads/sd-master-25168e5-bin-Darwin-macOS-26.7.3-arm64/libstable-diffusion.dylib`
  - You can override this by setting the `SDCPP_LIB_PATH` environment variable or changing the `lib_path` input on the loader node.

---

## 2. Installation

1. Clone or place this repository inside your ComfyUI `custom_nodes` directory (or symlink it):

   ```bash
   ln -s "/Users/osx/Documents/ComfyUI-SDCPP-Metal" "/path/to/ComfyUI/custom_nodes/ComfyUI-SDCPP-Metal"
   ```

2. (Optional) If your `libstable-diffusion.dylib` is in a different location, export `SDCPP_LIB_PATH` before starting ComfyUI:

   ```bash
   export SDCPP_LIB_PATH="/path/to/libstable-diffusion.dylib"
   ```

3. Restart **ComfyUI**. You will find the new nodes under the **`SD.cpp Metal`** category.

---

## 3. Nodes Overview

### `SD.cpp Metal Model Loader (MOSS / Flux / SD)`
Automatically detects local models inside ComfyUI's `models/` directories via `folder_paths` and returns an `SDCPP_MODEL` handle (cached in Metal unified memory across runs):

- **`diffusion_model`**: Dropdown populated from `models/diffusion_models`, `models/unet`, and `models/checkpoints`.
- **`is_standalone_diffusion`**:
  - `True` for standalone DiT models (**MOSS-Image**, **Flux**, **SD3.5**, etc.) — sets `diffusion_model_path`.
  - `False` for all-in-one checkpoints (**SD1.5**, **SDXL**) — sets `model_path`.
- **Detected ComfyUI model dropdowns**:
  - `vae_name`: Populated from `models/vae`.
  - `llm_name`, `llm_vision_name`, `clip_l_name`, `clip_g_name`, `t5xxl_name`: Populated from `models/text_encoders` and `models/clip`.
  - `tokenizer_name`: Scans `models/text_encoders` and `models/clip` for `*.json` tokenizer files (e.g. Qwen3.5 `tokenizer.json` for MOSS-Image).
- **Custom path overrides**: `custom_model_path`, `custom_vae_path`, `custom_llm_path`, `custom_llm_vision_path`, `custom_tokenizer_path` (optional strings if any file is stored outside ComfyUI's `models/` folder).
- **Performance options**:
  - `flash_attn` / `diffusion_flash_attn`: Enable flash attention (`True` recommended).
  - `enable_mmap`: Memory-map weights (`True` recommended).
  - `n_threads`: CPU threads for auxiliary/prompt work.

### `SD.cpp Metal LoRA Loader`
Attaches a LoRA from ComfyUI's `models/loras` directory (or `custom_lora_path`) to the `SDCPP_MODEL` handle. You can chain multiple LoRA nodes before `SD.cpp Metal Image Generate`.

- **`lora_name`**: Dropdown populated from `models/loras`.
- **`strength`**: LoRA multiplier (default `1.0`).
- **`is_high_noise`**: For models with separate high-noise LoRA stages (default `False`).

### `SD.cpp Metal Image Generate`
Runs image generation on Metal with live ComfyUI progress bar updates (`sd_ctx_set_progress_callback`) and outputs a standard ComfyUI `IMAGE` tensor.

- Connect `sdcpp_model` from the loader node.
- Set `prompt`, `negative_prompt`, `width`, `height`, `steps`, `cfg_scale`, `distilled_guidance`, `flow_shift`, `sampler`, `scheduler`, `seed`, and `batch_count`.
- **Optional image inputs**:
  - `init_image`: For img2img workflows (uses `strength`).
  - `ref_image`: For reference-image editing (e.g., MOSS-Image Edit).

### `SD.cpp Metal Unload Models`
Frees all cached Metal model contexts from unified memory.

---

## 4. Quick Setup for MOSS-Image

1. Add **`SD.cpp Metal Model Loader (MOSS / Flux / SD)`**:
   - `is_standalone_diffusion`: `True`
   - `model_path`: `/path/to/moss-image.gguf` (or `.safetensors`)
   - `vae_path`: `/path/to/moss-vae.safetensors`
   - `llm_path`: `/path/to/qwen3.5-text-encoder.gguf`
   - `tokenizer_path`: `/path/to/qwen3.5/tokenizer.json`
   - *(Optional for Edit)* `llm_vision_path`: `/path/to/qwen3.5-vision.gguf`
2. Connect its output to **`SD.cpp Metal Image Generate`**.
3. *(Optional for Edit)* Connect a `Load Image` node to `ref_image`.
4. Connect `image` output to ComfyUI's **`Preview Image`** or **`Save Image`** node and queue the prompt.

---

## 5. Troubleshooting

- **`libstable-diffusion.dylib not found`**: Set `SDCPP_LIB_PATH` or update `lib_path` in the loader node to the exact `.dylib` path.
- **Out of unified memory**: Run `SD.cpp Metal Unload Models`, lower `width`/`height`, or use a more quantized `.gguf` model.
- **MOSS-Image tokenizer error**: Ensure `tokenizer_path` points to the official Qwen3.5 `tokenizer.json` file.
