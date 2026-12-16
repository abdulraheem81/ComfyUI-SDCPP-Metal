import ctypes
import os
import threading
from typing import List, Optional, Tuple

import numpy as np
import torch

DEFAULT_LIB_PATH = os.environ.get(
    "SDCPP_LIB_PATH",
    "/Users/osx/Downloads/sd-master-25168e5-bin-Darwin-macOS-26.7.3-arm64/libstable-diffusion.dylib",
)

# sd_tensor_type_t enum value verified against sd_tensor_create
SD_TENSOR_TYPE_UINT8 = 1
SD_TENSOR_TYPE_FLOAT32 = 4  # fallback check if needed


class SDLora(ctypes.Structure):
    """Matches sd_lora_t (16 bytes on arm64): bool is_high_noise, float multiplier, const char* path."""

    _fields_ = [
        ("is_high_noise", ctypes.c_bool),
        ("multiplier", ctypes.c_float),
        ("path", ctypes.c_char_p),
    ]


PROGRESS_CB = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p)


class SDCPPError(RuntimeError):
    """Raised when libstable-diffusion.dylib reports an error."""


class SDCPPLibrary:
    """Thin ctypes wrapper around libstable-diffusion.dylib (Metal-enabled on macOS arm64)."""

    def __init__(self, lib_path: str = DEFAULT_LIB_PATH):
        if not os.path.isfile(lib_path):
            raise FileNotFoundError(f"libstable-diffusion.dylib not found at: {lib_path}")

        self.lib_path = lib_path
        self.lib = ctypes.CDLL(lib_path)
        self._lock = threading.Lock()
        self._setup_signatures()

    def _setup_signatures(self) -> None:
        lib = self.lib

        lib.sd_get_last_error.argtypes = []
        lib.sd_get_last_error.restype = ctypes.c_char_p

        self._last_log_error = ""
        LOG_CB = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)

        def _on_log(level: int, text: bytes, _data: ctypes.c_void_p) -> None:
            if not text:
                return
            msg = text.decode("utf-8", errors="replace").rstrip()
            if level >= 3:
                self._last_log_error = msg
            if level >= 2:
                print(f"[sd.cpp] {msg}")

        self._log_cb = LOG_CB(_on_log)
        lib.sd_set_log_callback.argtypes = [LOG_CB, ctypes.c_void_p]
        lib.sd_set_log_callback.restype = None
        lib.sd_set_log_callback(self._log_cb, None)

        lib.sd_get_system_info.argtypes = []
        lib.sd_get_system_info.restype = ctypes.c_char_p

        # Options API
        lib.sd_ctx_opt_create.argtypes = []
        lib.sd_ctx_opt_create.restype = ctypes.c_void_p

        lib.sd_img_gen_opt_create.argtypes = []
        lib.sd_img_gen_opt_create.restype = ctypes.c_void_p

        lib.sd_opt_free.argtypes = [ctypes.c_void_p]
        lib.sd_opt_free.restype = None

        lib.sd_opt_set_bool.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_bool]
        lib.sd_opt_set_bool.restype = ctypes.c_int

        lib.sd_opt_set_int.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int64]
        lib.sd_opt_set_int.restype = ctypes.c_int

        lib.sd_opt_set_float.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_double]
        lib.sd_opt_set_float.restype = ctypes.c_int

        lib.sd_opt_set_string.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
        lib.sd_opt_set_string.restype = ctypes.c_int

        lib.sd_opt_set_tensor.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
        lib.sd_opt_set_tensor.restype = ctypes.c_int

        lib.sd_opt_set_tensors.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
        ]
        lib.sd_opt_set_tensors.restype = ctypes.c_int

        lib.sd_opt_set_loras.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(SDLora),
            ctypes.c_size_t,
        ]
        lib.sd_opt_set_loras.restype = ctypes.c_int

        # Context & Generation API
        lib.sd_ctx_create.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        lib.sd_ctx_create.restype = ctypes.c_int

        lib.sd_ctx_free.argtypes = [ctypes.c_void_p]
        lib.sd_ctx_free.restype = None

        lib.sd_ctx_set_progress_callback.argtypes = [ctypes.c_void_p, PROGRESS_CB, ctypes.c_void_p]
        lib.sd_ctx_set_progress_callback.restype = ctypes.c_int

        lib.sd_generate_image.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.sd_generate_image.restype = ctypes.c_int

        # Result API
        lib.sd_result_free.argtypes = [ctypes.c_void_p]
        lib.sd_result_free.restype = None

        lib.sd_result_get_image_count.argtypes = [ctypes.c_void_p]
        lib.sd_result_get_image_count.restype = ctypes.c_int

        lib.sd_result_get_image.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.sd_result_get_image.restype = ctypes.c_void_p

        # Tensor API
        lib.sd_tensor_create.argtypes = [
            ctypes.c_int,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        lib.sd_tensor_create.restype = ctypes.c_void_p

        lib.sd_tensor_free.argtypes = [ctypes.c_void_p]
        lib.sd_tensor_free.restype = None

        lib.sd_tensor_type.argtypes = [ctypes.c_void_p]
        lib.sd_tensor_type.restype = ctypes.c_int

        lib.sd_tensor_rank.argtypes = [ctypes.c_void_p]
        lib.sd_tensor_rank.restype = ctypes.c_size_t

        lib.sd_tensor_dim.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.sd_tensor_dim.restype = ctypes.c_int64

        lib.sd_tensor_byte_size.argtypes = [ctypes.c_void_p]
        lib.sd_tensor_byte_size.restype = ctypes.c_size_t

        lib.sd_tensor_data.argtypes = [ctypes.c_void_p]
        lib.sd_tensor_data.restype = ctypes.c_void_p

    def last_error(self) -> str:
        err = self.lib.sd_get_last_error()
        msg = err.decode("utf-8", errors="replace") if err else "Unknown error"
        if self._last_log_error and self._last_log_error not in msg:
            return f"{msg} | {self._last_log_error}"
        return msg

    def _check_rc(self, rc: int, key: str) -> None:
        if rc != 0:
            raise SDCPPError(f"Failed setting option '{key}': {self.last_error()}")

    def create_context(self, options: dict) -> int:
        with self._lock:
            ctx_opt = self.lib.sd_ctx_opt_create()
            if not ctx_opt:
                raise SDCPPError(f"sd_ctx_opt_create failed: {self.last_error()}")
            try:
                for key, val in options.items():
                    if val is None or val == "":
                        continue
                    k_bytes = key.encode("utf-8")
                    if isinstance(val, bool):
                        self._check_rc(self.lib.sd_opt_set_bool(ctx_opt, k_bytes, val), key)
                    elif isinstance(val, int):
                        self._check_rc(self.lib.sd_opt_set_int(ctx_opt, k_bytes, val), key)
                    elif isinstance(val, float):
                        self._check_rc(self.lib.sd_opt_set_float(ctx_opt, k_bytes, val), key)
                    elif isinstance(val, str):
                        self._check_rc(
                            self.lib.sd_opt_set_string(ctx_opt, k_bytes, val.encode("utf-8")),
                            key,
                        )
                ctx_ptr = ctypes.c_void_p()
                rc = self.lib.sd_ctx_create(ctx_opt, ctypes.byref(ctx_ptr))
                if rc != 0 or not ctx_ptr.value:
                    raise SDCPPError(f"sd_ctx_create failed: {self.last_error()}")
                return ctx_ptr.value
            finally:
                self.lib.sd_opt_free(ctx_opt)

    def free_context(self, ctx: int) -> None:
        if ctx:
            with self._lock:
                self.lib.sd_ctx_free(ctx)

    def _comfy_image_to_sd_tensor(self, image: torch.Tensor) -> Tuple[int, np.ndarray]:
        """Convert ComfyUI [B, H, W, C] float32 [0..1] tensor (first item) to uint8 [H, W, C] sd_tensor_t."""
        img_np = image[0].detach().cpu().numpy()
        img_u8 = np.ascontiguousarray(np.clip(img_np * 255.0, 0, 255).astype(np.uint8))
        h, w, c = img_u8.shape
        dims = (ctypes.c_int64 * 3)(h, w, c)
        ptr = self.lib.sd_tensor_create(
            SD_TENSOR_TYPE_UINT8,
            3,
            dims,
            img_u8.ctypes.data_as(ctypes.c_void_p),
            img_u8.nbytes,
        )
        if not ptr:
            raise SDCPPError(f"sd_tensor_create failed: {self.last_error()}")
        return ptr, img_u8

    def _sd_tensor_to_comfy_image(self, tensor_ptr: int) -> torch.Tensor:
        """Convert sd_tensor_t output image into ComfyUI [1, H, W, C] float32 [0..1] torch.Tensor."""
        rank = self.lib.sd_tensor_rank(tensor_ptr)
        dims = [self.lib.sd_tensor_dim(tensor_ptr, i) for i in range(rank)]
        byte_size = self.lib.sd_tensor_byte_size(tensor_ptr)
        data_ptr = self.lib.sd_tensor_data(tensor_ptr)
        if not data_ptr or byte_size == 0:
            raise SDCPPError("Empty output image tensor from libstable-diffusion")

        buf = (ctypes.c_uint8 * byte_size).from_address(data_ptr)
        arr = np.frombuffer(buf, dtype=np.uint8).copy()

        # Handle [H, W, C] or [1, H, W, C]
        if len(dims) == 4 and dims[0] == 1:
            dims = dims[1:]
        if len(dims) == 3:
            if dims[0] in (1, 3, 4) and dims[2] not in (1, 3, 4):
                # [C, H, W] -> [H, W, C]
                arr = arr.reshape(dims).transpose(1, 2, 0)
            else:
                arr = arr.reshape(dims)
        else:
            raise SDCPPError(f"Unexpected output image tensor shape: {dims}")

        if arr.shape[2] == 4:
            arr = arr[:, :, :3]
        elif arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)

        tensor = torch.from_numpy(arr.astype(np.float32) / 255.0).unsqueeze(0)
        return tensor

    def generate_image(
        self,
        ctx: int,
        options: dict,
        init_image: Optional[torch.Tensor] = None,
        ref_image: Optional[torch.Tensor] = None,
        loras: Optional[List[dict]] = None,
        progress_callback=None,
    ) -> torch.Tensor:
        with self._lock:
            gen_opt = self.lib.sd_img_gen_opt_create()
            if not gen_opt:
                raise SDCPPError(f"sd_img_gen_opt_create failed: {self.last_error()}")

            created_tensors: List[int] = []
            keep_alive_buffers: List[np.ndarray] = []
            keep_alive_bytes: List[bytes] = []
            c_progress_cb = None
            try:
                for key, val in options.items():
                    if val is None:
                        continue
                    k_bytes = key.encode("utf-8")
                    if isinstance(val, bool):
                        self._check_rc(self.lib.sd_opt_set_bool(gen_opt, k_bytes, val), key)
                    elif isinstance(val, int):
                        self._check_rc(self.lib.sd_opt_set_int(gen_opt, k_bytes, val), key)
                    elif isinstance(val, float):
                        self._check_rc(self.lib.sd_opt_set_float(gen_opt, k_bytes, val), key)
                    elif isinstance(val, str):
                        self._check_rc(
                            self.lib.sd_opt_set_string(gen_opt, k_bytes, val.encode("utf-8")),
                            key,
                        )

                if loras:
                    lora_items = []
                    for item in loras:
                        p_bytes = item["path"].encode("utf-8")
                        keep_alive_bytes.append(p_bytes)
                        lora_items.append(
                            SDLora(
                                bool(item.get("is_high_noise", False)),
                                float(item.get("multiplier", 1.0)),
                                p_bytes,
                            )
                        )
                    lora_arr = (SDLora * len(lora_items))(*lora_items)
                    self._check_rc(
                        self.lib.sd_opt_set_loras(gen_opt, b"loras", lora_arr, len(lora_items)),
                        "loras",
                    )

                if init_image is not None:
                    t_ptr, buf = self._comfy_image_to_sd_tensor(init_image)
                    created_tensors.append(t_ptr)
                    keep_alive_buffers.append(buf)
                    self._check_rc(self.lib.sd_opt_set_tensor(gen_opt, b"init_image", t_ptr), "init_image")

                if ref_image is not None:
                    ref_ptrs = []
                    for i in range(ref_image.shape[0]):
                        t_ptr, buf = self._comfy_image_to_sd_tensor(ref_image[i : i + 1])
                        created_tensors.append(t_ptr)
                        keep_alive_buffers.append(buf)
                        ref_ptrs.append(t_ptr)
                    arr_type = ctypes.c_void_p * len(ref_ptrs)
                    c_refs = arr_type(*ref_ptrs)
                    self._check_rc(
                        self.lib.sd_opt_set_tensors(gen_opt, b"ref_images", c_refs, len(ref_ptrs)),
                        "ref_images",
                    )

                if progress_callback is not None:
                    def _on_progress(step: int, steps: int, elapsed: float, _data: ctypes.c_void_p) -> None:
                        try:
                            progress_callback(step, steps, elapsed)
                        except Exception:
                            pass

                    c_progress_cb = PROGRESS_CB(_on_progress)
                    self.lib.sd_ctx_set_progress_callback(ctx, c_progress_cb, None)

                self._last_log_error = ""
                res_ptr = ctypes.c_void_p()
                rc = self.lib.sd_generate_image(ctx, gen_opt, ctypes.byref(res_ptr))
                if rc != 0 or not res_ptr.value:
                    raise SDCPPError(f"sd_generate_image failed: {self.last_error()}")
                res = res_ptr.value

                try:
                    count = self.lib.sd_result_get_image_count(res)
                    if count <= 0:
                        raise SDCPPError("sd_generate_image returned 0 images")
                    out_tensors = []
                    for idx in range(count):
                        img_t = self.lib.sd_result_get_image(res, idx)
                        if not img_t:
                            raise SDCPPError(f"sd_result_get_image({idx}) failed: {self.last_error()}")
                        out_tensors.append(self._sd_tensor_to_comfy_image(img_t))
                    return torch.cat(out_tensors, dim=0)
                finally:
                    self.lib.sd_result_free(res)
            finally:
                if c_progress_cb is not None:
                    self.lib.sd_ctx_set_progress_callback(ctx, PROGRESS_CB(), None)
                for t_ptr in created_tensors:
                    self.lib.sd_tensor_free(t_ptr)
                self.lib.sd_opt_free(gen_opt)


_LIB_CACHE: dict = {}


def get_library(lib_path: str = DEFAULT_LIB_PATH) -> SDCPPLibrary:
    if lib_path not in _LIB_CACHE:
        _LIB_CACHE[lib_path] = SDCPPLibrary(lib_path)
    return _LIB_CACHE[lib_path]
