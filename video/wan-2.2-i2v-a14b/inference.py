"""Model download, loading and video generation, using the official Wan 2.2 code.

torch and wan are imported lazily so that MOCK_MODE and the unit tests run on a
machine without a GPU or those packages.
"""

from __future__ import annotations

import gc
import logging
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from fnmatch import fnmatch
from functools import partial
from types import SimpleNamespace
from typing import Any, Protocol

from PIL import Image

from config import FPS, RESOLUTIONS, Settings
from validation import GenerationRequest

logger = logging.getLogger("worker.inference")

# Everything WanI2V loads; skips the repo's assets, examples and logs.
WEIGHT_PATTERNS = [
    "high_noise_model/*",
    "low_noise_model/*",
    "google/umt5-xxl/*",
    "models_t5_umt5-xxl-enc-bf16.pth",
    "Wan2.1_VAE.pth",
]


@dataclass
class GeneratedVideo:
    path: str
    width: int
    height: int
    num_frames: int
    metrics: dict[str, Any]


class Generator(Protocol):
    init_metrics: dict[str, Any]

    def load(self) -> None: ...

    def generate(self, request: GenerationRequest, image: Image.Image) -> GeneratedVideo | None: ...


def download_weights(settings: Settings) -> tuple[str, int]:
    """Download the weights, checking disk space first. Returns (path, bytes fetched)."""
    from huggingface_hub import HfApi, snapshot_download, try_to_load_from_cache

    s = settings
    os.makedirs(s.model_cache_dir, exist_ok=True)
    info = HfApi(token=s.hf_token).model_info(s.model_id, revision=s.model_revision, files_metadata=True)
    needed = sum(
        f.size or 0
        for f in info.siblings
        if any(fnmatch(f.rfilename, p) for p in WEIGHT_PATTERNS)
        and not isinstance(
            try_to_load_from_cache(s.model_id, f.rfilename, cache_dir=s.model_cache_dir, revision=info.sha), str
        )
    )
    free = shutil.disk_usage(s.model_cache_dir).free
    required = needed + (s.disk_headroom_gb * 10**9 if needed else 0)
    logger.info("Weights to download: %.1f GB; free disk: %.1f GB", needed / 1e9, free / 1e9)
    if free < required:
        raise RuntimeError(
            f"Not enough disk at {s.model_cache_dir}: {free / 1e9:.1f} GB free, {required / 1e9:.1f} GB required "
            f"({needed / 1e9:.1f} GB of weights plus {s.disk_headroom_gb} GB headroom). "
            "Increase the endpoint's container disk."
        )
    path = snapshot_download(
        s.model_id,
        revision=info.sha,
        cache_dir=s.model_cache_dir,
        token=s.hf_token,
        allow_patterns=WEIGHT_PATTERNS,
    )
    return path, needed


def use_sdpa_attention() -> None:
    """Run Wan's attention on PyTorch SDPA instead of the flash-attn package.

    Upstream's DiT calls flash_attention(), which requires flash-attn, a package
    that must be compiled against the exact torch/CUDA build. The same upstream
    module ships attention(), its SDPA version, whose one difference is that it
    ignores padding. This worker always runs one unpadded sequence, so nothing
    is lost; the check below fails loudly if that ever stops being true.
    """
    import wan.modules.model as wan_model
    from wan.modules.attention import attention

    def sdpa(q, k, v, k_lens=None, window_size=(-1, -1)):
        if k_lens is not None and bool((k_lens != k.size(1)).any()):
            raise RuntimeError("SDPA attention does not support padded sequences")
        if tuple(window_size) != (-1, -1):
            raise RuntimeError("SDPA attention does not support windowed attention")
        return attention(q, k, v).type(q.dtype)

    wan_model.flash_attention = sdpa


def write_video(frames: Any, path: str) -> None:
    """Encode with upstream's save_video, then verify the file it wrote.

    save_video logs and swallows its own errors, so the result must be checked.
    """
    import imageio_ffmpeg
    from wan.utils.utils import save_video

    save_video(frames[None], save_file=path, fps=FPS, nrow=1, normalize=True, value_range=(-1, 1))
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        raise RuntimeError("Encoding the MP4 failed; see the worker log")
    written, _ = imageio_ffmpeg.count_frames_and_secs(path)
    if written != frames.shape[1]:
        raise RuntimeError(f"The MP4 has {written} frames, expected {frames.shape[1]}")


class WanGenerator:
    """Wraps the official WanI2V pipeline. Load once, generate many times."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.pipe = None
        self._torch = None
        self.init_metrics: dict[str, Any] = {}

    def load(self) -> None:
        if self.pipe is not None:
            return

        import torch

        self._torch = torch
        s = self.settings

        # Before the 126 GB download, not after it.
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available in this worker; Wan2.2-I2V-A14B requires a GPU.")
        props = torch.cuda.get_device_properties(0)
        logger.info(
            "GPU: %s, %.1f GiB VRAM, torch %s, CUDA %s",
            props.name,
            props.total_memory / 1024**3,
            torch.__version__,
            torch.version.cuda,
        )

        import wan.image2video as i2v
        from wan.configs import WAN_CONFIGS

        t0 = time.perf_counter()
        checkpoint_dir, downloaded = download_weights(s)
        download_seconds = time.perf_counter() - t0
        logger.info("Weights ready in %.1fs: %s", download_seconds, checkpoint_dir)

        t0 = time.perf_counter()
        use_sdpa_attention()
        config = WAN_CONFIGS["i2v-A14B"]
        wan_model_class = i2v.WanModel
        if s.convert_model_dtype:
            # The DiT weights are stored as fp32 (57 GB each). Upstream loads them
            # whole and then converts; converting while loading gives the same
            # weights without needing that much host RAM.
            i2v.WanModel = SimpleNamespace(
                from_pretrained=partial(wan_model_class.from_pretrained, torch_dtype=config.param_dtype)
            )
        try:
            self.pipe = i2v.WanI2V(
                config=config,
                checkpoint_dir=checkpoint_dir,
                # With init_on_cpu=True upstream swaps the two DiTs even when
                # offload_model=False, so full residency needs both switched off.
                init_on_cpu=s.offload_model,
                convert_model_dtype=s.convert_model_dtype,
            )
        finally:
            i2v.WanModel = wan_model_class
        gc.collect()
        load_seconds = time.perf_counter() - t0
        self.init_metrics = {
            "gpu": props.name,
            "gpu_vram_gib": round(props.total_memory / 1024**3, 1),
            "download_bytes": downloaded,
            "download_seconds": round(download_seconds, 1),
            "load_seconds": round(load_seconds, 1),
            "offload_model": s.offload_model,
            "convert_model_dtype": s.convert_model_dtype,
        }
        logger.info("Pipeline loaded in %.1fs: %s", load_seconds, self.init_metrics)

    def generate(self, request: GenerationRequest, image: Image.Image) -> GeneratedVideo:
        if self.pipe is None:
            raise RuntimeError("Model is not loaded")
        torch = self._torch
        max_area, shift = RESOLUTIONS[request.resolution]
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        try:
            frames = self.pipe.generate(
                request.prompt,
                image,
                max_area=max_area,
                frame_num=request.num_frames,
                shift=shift,
                sampling_steps=self.settings.sample_steps,
                guide_scale=self.pipe.config.sample_guide_scale,
                seed=request.seed,
                offload_model=self.settings.offload_model,
            )
        except Exception:
            self._recover()
            raise
        torch.cuda.synchronize()
        inference_seconds = time.perf_counter() - t0
        metrics = {
            "inference_seconds": round(inference_seconds, 2),
            "peak_vram_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
            "peak_vram_reserved_gib": round(torch.cuda.max_memory_reserved() / 1024**3, 2),
        }

        _, num_frames, height, width = frames.shape
        fd, path = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)
        t0 = time.perf_counter()
        try:
            write_video(frames, path)
        except Exception:
            os.unlink(path)
            raise
        metrics["encode_seconds"] = round(time.perf_counter() - t0, 2)
        return GeneratedVideo(path, width, height, num_frames, metrics)

    def _recover(self) -> None:
        """Free the GPU after a failed job so the next one starts clean."""
        if self.settings.offload_model:
            for model in (
                self.pipe.low_noise_model,
                self.pipe.high_noise_model,
                self.pipe.text_encoder.model,
            ):
                model.cpu()
        gc.collect()
        self._torch.cuda.empty_cache()


class MockGenerator:
    """Runs no model and returns no video, so a mock result can't pass for a real one."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.init_metrics: dict[str, Any] = {}

    def load(self) -> None:
        logger.info("MOCK_MODE enabled: skipping model download and load")

    def generate(self, request: GenerationRequest, image: Image.Image) -> None:
        return None


def build_generator(settings: Settings) -> Generator:
    return MockGenerator(settings) if settings.mock_mode else WanGenerator(settings)
