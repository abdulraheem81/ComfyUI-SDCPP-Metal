import gc
import os
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch

try:
    import folder_paths  # Provided by ComfyUI runtime
except ImportError:
    folder_paths = None

try:
    from comfy.utils import ProgressBar
except ImportError:
    ProgressBar = None

from .sdcpp_metal_api import DEFAULT_LIB_PATH, get_library

# Global context cache so models stay resident in Metal unified memory across runs
_CONTEXT_CACHE: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

NONE_CHOICE = "None"


def _get_comfy_filenames(folder_names: Iterable[str]) -> List[str]:
    """Collect unique filenames from ComfyUI model folders."""
    if folder_paths is None:
        return [NONE_CHOICE]
    seen = set()
    items: List[str] = []
    for folder in folder_names:
        try:
            names = folder_paths.get_filename_list(folder)
        except Exception:
            names = []
        for name in names:
            if name not in seen:
                seen.add(name)
                items.append(name)
    return [NONE_CHOICE] + items


def _get_comfy_tokenizers() -> List[str]:
    """Scan ComfyUI text_encoders/clip folders for *.json tokenizer files."""
    if folder_paths is None:
        return [NONE_CHOICE]
    seen = set()
    items: List[str] = []
    for folder in ("text_encoders", "clip"):
        try:
            dirs = folder_paths.get_folder_paths(folder)
        except Exception:
            dirs = []
        for base_dir in dirs:
            if not os.path.isdir(base_dir):
                continue
            for root, _, files in os.walk(base_dir):
                for fname in sorted(files):
                    if fname.lower().endswith(".json"):
                        rel = os.path.relpath(os.path.join(root, fname), base_dir)
                        if rel not in seen:
                            seen.add(rel)
                            items.append(rel)
    return [NONE_CHOICE] + items


def _resolve_comfy_path(
    choice: str,
    custom_path: str,
    folder_names: Iterable[str],
    is_tokenizer: bool = False,
) -> str:
    """Resolve either an explicit custom path or a ComfyUI dropdown selection to an absolute path."""
    custom_path = os.path.expanduser(custom_path.strip()) if custom_path else ""
    if custom_path:
        if not os.path.exists(custom_path):
            raise FileNotFoundError(f"Custom model/file path not found: {custom_path}")
        return custom_path

    if not choice or choice == NONE_CHOICE:
        return ""

    if folder_paths is not None:
        for folder in folder_names:
            try:
                full = folder_paths.get_full_path(folder, choice)
            except Exception:
                full = None
            if full and os.path.exists(full):
                return full
            if is_tokenizer:
                try:
                    dirs = folder_paths.get_folder_paths(folder)
                except Exception:
                    dirs = []
                for base_dir in dirs:
                    candidate = os.path.join(base_dir, choice)
                    if os.path.exists(candidate):
                        return candidate

    raise FileNotFoundError(f"Selected file '{choice}' not found in ComfyUI folders: {list(folder_names)}")


class SDCPPMetalModelLoader:
    """Loads diffusion models (MOSS-Image, Flux, SD3.5, SDXL, SD1.5) via libstable-diffusion.dylib on macOS Metal."""

    CATEGORY = "SD.cpp Metal"
    FUNCTION = "load_model"
    RETURN_TYPES = ("SDCPP_MODEL",)
    RETURN_NAMES = ("sdcpp_model",)

    @classmethod
    def INPUT_TYPES(cls):
        diffusion_models = _get_comfy_filenames(("diffusion_models", "unet", "checkpoints"))
        vaes = _get_comfy_filenames(("vae",))
        text_encoders = _get_comfy_filenames(("text_encoders", "clip"))
        tokenizers = _get_comfy_tokenizers()

        return {
            "required": {
                "diffusion_model": (diffusion_models, {"default": NONE_CHOICE}),
                "is_standalone_diffusion": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "vae_name": (vaes, {"default": NONE_CHOICE}),
                "llm_name": (text_encoders, {"default": NONE_CHOICE}),
                "llm_vision_name": (text_encoders, {"default": NONE_CHOICE}),
                "tokenizer_name": (tokenizers, {"default": NONE_CHOICE}),
                "clip_l_name": (text_encoders, {"default": NONE_CHOICE}),
                "clip_g_name": (text_encoders, {"default": NONE_CHOICE}),
                "t5xxl_name": (text_encoders, {"default": NONE_CHOICE}),
                "custom_model_path": ("STRING", {"default": "", "multiline": False}),
                "custom_vae_path": ("STRING", {"default": "", "multiline": False}),
                "custom_llm_path": ("STRING", {"default": "", "multiline": False}),
                "custom_llm_vision_path": ("STRING", {"default": "", "multiline": False}),
                "custom_tokenizer_path": ("STRING", {"default": "", "multiline": False}),
                "flash_attn": ("BOOLEAN", {"default": True}),
                "diffusion_flash_attn": ("BOOLEAN", {"default": True}),
                "enable_mmap": ("BOOLEAN", {"default": True}),
                "max_vram": ("STRING", {"default": "6144", "multiline": False}),
                "run_once": ("BOOLEAN", {"default": True}),
                "lora_apply_mode": (["auto", "runtime", "merge"], {"default": "runtime"}),
                "n_threads": ("INT", {"default": 4, "min": 1, "max": 64}),
                "lib_path": ("STRING", {"default": DEFAULT_LIB_PATH, "multiline": False}),
            },
        }

    def load_model(
        self,
        diffusion_model: str = NONE_CHOICE,
        is_standalone_diffusion: bool = True,
        vae_name: str = NONE_CHOICE,
        llm_name: str = NONE_CHOICE,
        llm_vision_name: str = NONE_CHOICE,
        tokenizer_name: str = NONE_CHOICE,
        clip_l_name: str = NONE_CHOICE,
        clip_g_name: str = NONE_CHOICE,
        t5xxl_name: str = NONE_CHOICE,
        custom_model_path: str = "",
        custom_vae_path: str = "",
        custom_llm_path: str = "",
        custom_llm_vision_path: str = "",
        custom_tokenizer_path: str = "",
        flash_attn: bool = True,
        diffusion_flash_attn: bool = True,
        enable_mmap: bool = True,
        max_vram: str = "6144",
        run_once: bool = True,
        lora_apply_mode: str = "runtime",
        n_threads: int = 4,
        lib_path: str = DEFAULT_LIB_PATH,
    ):
        model_path = _resolve_comfy_path(
            diffusion_model, custom_model_path, ("diffusion_models", "unet", "checkpoints")
        )
        if not model_path:
            raise ValueError("Select a diffusion_model from ComfyUI models/ or provide custom_model_path.")

        vae_path = _resolve_comfy_path(vae_name, custom_vae_path, ("vae",))
        llm_path = _resolve_comfy_path(llm_name, custom_llm_path, ("text_encoders", "clip"))
        llm_vision_path = _resolve_comfy_path(llm_vision_name, custom_llm_vision_path, ("text_encoders", "clip"))
        tokenizer_path = _resolve_comfy_path(
            tokenizer_name, custom_tokenizer_path, ("text_encoders", "clip"), is_tokenizer=True
        )
        clip_l_path = _resolve_comfy_path(clip_l_name, "", ("text_encoders", "clip"))
        clip_g_path = _resolve_comfy_path(clip_g_name, "", ("text_encoders", "clip"))
        t5xxl_path = _resolve_comfy_path(t5xxl_name, "", ("text_encoders", "clip"))
        max_vram = max_vram.strip() if max_vram else ""
        lib_path = os.path.expanduser(lib_path.strip()) or DEFAULT_LIB_PATH

        cache_key = (
            lib_path,
            model_path,
            is_standalone_diffusion,
            vae_path,
            llm_path,
            llm_vision_path,
            tokenizer_path,
            clip_l_path,
            clip_g_path,
            t5xxl_path,
            flash_attn,
            diffusion_flash_attn,
            enable_mmap,
            max_vram,
            run_once,
            lora_apply_mode,
            n_threads,
        )

        if cache_key in _CONTEXT_CACHE:
            cached = _CONTEXT_CACHE[cache_key]
            return ({**cached, "loras": []},)

        # Free any previously cached Metal contexts and PyTorch MPS cache to avoid OOM on 16GB Macs
        for old_handle in list(_CONTEXT_CACHE.values()):
            old_handle["lib"].free_context(old_handle["ctx"])
        _CONTEXT_CACHE.clear()
        gc.collect()
        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()

        pbar = ProgressBar(3) if ProgressBar is not None else None
        if pbar is not None:
            pbar.update_absolute(1, 3)

        lib = get_library(lib_path)
        options = {
            "vae_path": vae_path,
            "llm_path": llm_path,
            "llm_vision_path": llm_vision_path,
            "tokenizer": tokenizer_path,
            "clip_l_path": clip_l_path,
            "clip_g_path": clip_g_path,
            "t5xxl_path": t5xxl_path,
            "flash_attn": flash_attn,
            "diffusion_flash_attn": diffusion_flash_attn,
            "enable_mmap": enable_mmap,
            "max_vram": max_vram,
            "run_once": run_once,
            "lora_apply_mode": lora_apply_mode,
            "n_threads": int(n_threads),
        }
        if is_standalone_diffusion:
            options["diffusion_model_path"] = model_path
        else:
            options["model_path"] = model_path

        if pbar is not None:
            pbar.update_absolute(2, 3)

        ctx = lib.create_context(options)
        handle = {"ctx": ctx, "lib": lib, "cache_key": cache_key, "loras": []}
        _CONTEXT_CACHE[cache_key] = handle

        if pbar is not None:
            pbar.update_absolute(3, 3)
        return ({**handle, "loras": []},)


class SDCPPMetalLoRALoader:
    """Attaches a LoRA from ComfyUI models/loras (or custom path) to an SDCPP_MODEL handle."""

    CATEGORY = "SD.cpp Metal"
    FUNCTION = "load_lora"
    RETURN_TYPES = ("SDCPP_MODEL",)
    RETURN_NAMES = ("sdcpp_model",)

    @classmethod
    def INPUT_TYPES(cls):
        loras = _get_comfy_filenames(("loras",))
        return {
            "required": {
                "sdcpp_model": ("SDCPP_MODEL",),
                "lora_name": (loras, {"default": NONE_CHOICE}),
                "strength": ("FLOAT", {"default": 1.0, "min": -5.0, "max": 5.0, "step": 0.05}),
            },
            "optional": {
                "is_high_noise": ("BOOLEAN", {"default": False}),
                "custom_lora_path": ("STRING", {"default": "", "multiline": False}),
            },
        }

    def load_lora(
        self,
        sdcpp_model: Dict[str, Any],
        lora_name: str = NONE_CHOICE,
        strength: float = 1.0,
        is_high_noise: bool = False,
        custom_lora_path: str = "",
    ):
        lora_path = _resolve_comfy_path(lora_name, custom_lora_path, ("loras",))
        existing_loras = list(sdcpp_model.get("loras", []))
        if lora_path and strength != 0.0:
            existing_loras.append(
                {
                    "path": lora_path,
                    "multiplier": float(strength),
                    "is_high_noise": bool(is_high_noise),
                }
            )
        return ({**sdcpp_model, "loras": existing_loras},)


class SDCPPMetalImageGenerate:
    """Generates images on macOS Metal using a loaded SD.cpp Metal model context."""

    CATEGORY = "SD.cpp Metal"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)

    SAMPLERS = [
        "euler",
        "euler_a",
        "heun",
        "dpm2",
        "dpm++2s_a",
        "dpm++2m",
        "dpm++2mv2",
        "ipndm",
        "ipndm_v",
        "lcm",
        "ddim_trailing",
        "tcd",
    ]
    SCHEDULERS = [
        "discrete",
        "karras",
        "exponential",
        "ays",
        "gits",
        "smoothstep",
        "sgm_uniform",
        "simple",
        "kl_optimal",
        "lcm",
        "bong_tangent",
    ]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sdcpp_model": ("SDCPP_MODEL",),
                "prompt": ("STRING", {"default": "a serene mountain lake at sunrise, photorealistic", "multiline": True}),
                "negative_prompt": ("STRING", {"default": "", "multiline": True}),
                "width": ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 8}),
                "height": ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 8}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 150}),
                "cfg_scale": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 30.0, "step": 0.1}),
                "distilled_guidance": ("FLOAT", {"default": 3.5, "min": 0.0, "max": 30.0, "step": 0.1}),
                "flow_shift": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "sampler": (cls.SAMPLERS, {"default": "euler"}),
                "scheduler": (cls.SCHEDULERS, {"default": "discrete"}),
                "seed": ("INT", {"default": 42, "min": -1, "max": 0xFFFFFFFFFFFFFFFF}),
                "batch_count": ("INT", {"default": 1, "min": 1, "max": 8}),
                "strength": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
            "optional": {
                "init_image": ("IMAGE",),
                "ref_image": ("IMAGE",),
            },
        }

    def generate(
        self,
        sdcpp_model: Dict[str, Any],
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        steps: int,
        cfg_scale: float,
        distilled_guidance: float,
        flow_shift: float,
        sampler: str,
        scheduler: str,
        seed: int,
        batch_count: int,
        strength: float,
        init_image=None,
        ref_image=None,
    ):
        lib = sdcpp_model["lib"]
        ctx = sdcpp_model["ctx"]

        options = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "width": int(width),
            "height": int(height),
            "sample.steps": int(steps),
            "sample.guidance.txt_cfg": float(cfg_scale),
            "sample.guidance.distilled_guidance": float(distilled_guidance),
            "sample.flow_shift": float(flow_shift),
            "sample.method": sampler,
            "sample.scheduler": scheduler,
            "seed": int(seed),
            "batch_count": int(batch_count),
            "strength": float(strength),
        }

        gc.collect()
        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()

        total_steps = max(1, int(steps))
        pbar = ProgressBar(total_steps) if ProgressBar is not None else None

        def on_progress(step: int, total: int, _elapsed: float) -> None:
            if pbar is not None:
                pbar.update_absolute(step, total if total > 0 else total_steps)

        image_tensor = lib.generate_image(
            ctx=ctx,
            options=options,
            init_image=init_image,
            ref_image=ref_image,
            loras=sdcpp_model.get("loras", []),
            progress_callback=on_progress if pbar is not None else None,
        )
        return (image_tensor,)


class SDCPPMetalUnload:
    """Frees all cached SD.cpp Metal contexts from unified memory."""

    CATEGORY = "SD.cpp Metal"
    FUNCTION = "unload_all"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("status",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "trigger": ("STRING", {"default": "unload"}),
            }
        }

    def unload_all(self, trigger: str = "unload"):
        count = len(_CONTEXT_CACHE)
        for handle in list(_CONTEXT_CACHE.values()):
            handle["lib"].free_context(handle["ctx"])
        _CONTEXT_CACHE.clear()
        return (f"Unloaded {count} SD.cpp Metal context(s).",)


NODE_CLASS_MAPPINGS = {
    "SDCPPMetalModelLoader": SDCPPMetalModelLoader,
    "SDCPPMetalLoRALoader": SDCPPMetalLoRALoader,
    "SDCPPMetalImageGenerate": SDCPPMetalImageGenerate,
    "SDCPPMetalUnload": SDCPPMetalUnload,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SDCPPMetalModelLoader": "SD.cpp Metal Model Loader (MOSS / Flux / SD)",
    "SDCPPMetalLoRALoader": "SD.cpp Metal LoRA Loader",
    "SDCPPMetalImageGenerate": "SD.cpp Metal Image Generate",
    "SDCPPMetalUnload": "SD.cpp Metal Unload Models",
}
