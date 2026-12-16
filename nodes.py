import os
from typing import Any, Dict, Optional, Tuple

from .sdcpp_metal_api import DEFAULT_LIB_PATH, get_library

# Global context cache so models stay resident in Metal unified memory across runs
_CONTEXT_CACHE: Dict[Tuple[Any, ...], Dict[str, Any]] = {}


class SDCPPMetalModelLoader:
    """Loads diffusion models (MOSS-Image, Flux, SD3.5, SDXL, SD1.5) via libstable-diffusion.dylib on macOS Metal."""

    CATEGORY = "SD.cpp Metal"
    FUNCTION = "load_model"
    RETURN_TYPES = ("SDCPP_MODEL",)
    RETURN_NAMES = ("sdcpp_model",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_path": ("STRING", {"default": "", "multiline": False}),
                "is_standalone_diffusion": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "vae_path": ("STRING", {"default": "", "multiline": False}),
                "llm_path": ("STRING", {"default": "", "multiline": False}),
                "llm_vision_path": ("STRING", {"default": "", "multiline": False}),
                "tokenizer_path": ("STRING", {"default": "", "multiline": False}),
                "clip_l_path": ("STRING", {"default": "", "multiline": False}),
                "clip_g_path": ("STRING", {"default": "", "multiline": False}),
                "t5xxl_path": ("STRING", {"default": "", "multiline": False}),
                "flash_attn": ("BOOLEAN", {"default": True}),
                "diffusion_flash_attn": ("BOOLEAN", {"default": True}),
                "enable_mmap": ("BOOLEAN", {"default": True}),
                "n_threads": ("INT", {"default": 4, "min": 1, "max": 64}),
                "lib_path": ("STRING", {"default": DEFAULT_LIB_PATH, "multiline": False}),
            },
        }

    def load_model(
        self,
        model_path: str,
        is_standalone_diffusion: bool = True,
        vae_path: str = "",
        llm_path: str = "",
        llm_vision_path: str = "",
        tokenizer_path: str = "",
        clip_l_path: str = "",
        clip_g_path: str = "",
        t5xxl_path: str = "",
        flash_attn: bool = True,
        diffusion_flash_attn: bool = True,
        enable_mmap: bool = True,
        n_threads: int = 4,
        lib_path: str = DEFAULT_LIB_PATH,
    ):
        model_path = os.path.expanduser(model_path.strip())
        if not model_path:
            raise ValueError("model_path is required.")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        def norm_opt_path(p: str) -> str:
            p = os.path.expanduser(p.strip())
            if p and not os.path.exists(p):
                raise FileNotFoundError(f"Auxiliary model/tokenizer file not found: {p}")
            return p

        vae_path = norm_opt_path(vae_path)
        llm_path = norm_opt_path(llm_path)
        llm_vision_path = norm_opt_path(llm_vision_path)
        tokenizer_path = norm_opt_path(tokenizer_path)
        clip_l_path = norm_opt_path(clip_l_path)
        clip_g_path = norm_opt_path(clip_g_path)
        t5xxl_path = norm_opt_path(t5xxl_path)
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
            n_threads,
        )

        if cache_key in _CONTEXT_CACHE:
            return (_CONTEXT_CACHE[cache_key],)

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
            "n_threads": int(n_threads),
        }
        if is_standalone_diffusion:
            options["diffusion_model_path"] = model_path
        else:
            options["model_path"] = model_path

        ctx = lib.create_context(options)
        handle = {"ctx": ctx, "lib": lib, "cache_key": cache_key}
        _CONTEXT_CACHE[cache_key] = handle
        return (handle,)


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

        image_tensor = lib.generate_image(
            ctx=ctx,
            options=options,
            init_image=init_image,
            ref_image=ref_image,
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
    "SDCPPMetalImageGenerate": SDCPPMetalImageGenerate,
    "SDCPPMetalUnload": SDCPPMetalUnload,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SDCPPMetalModelLoader": "SD.cpp Metal Model Loader (MOSS / Flux / SD)",
    "SDCPPMetalImageGenerate": "SD.cpp Metal Image Generate",
    "SDCPPMetalUnload": "SD.cpp Metal Unload Models",
}
