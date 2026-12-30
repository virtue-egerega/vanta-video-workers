"""Input validation for generation jobs. Pure Python: no torch import."""

from __future__ import annotations

import math
import secrets
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import urlsplit

from config import RESOLUTIONS, Settings
from errors import ValidationError

MAX_SEED = 2**32 - 1

ALLOWED_KEYS = {"image_url", "prompt", "resolution", "seed", "num_frames"}


@dataclass(frozen=True)
class GenerationRequest:
    image_url: str
    prompt: str
    resolution: str
    num_frames: int
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _require_int(name: str, value: Any) -> int:
    # bool is a subclass of int; reject it explicitly.
    if isinstance(value, bool):
        raise ValidationError(f"'{name}' must be an integer, not a boolean", name)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if not isinstance(value, int):
        raise ValidationError(f"'{name}' must be an integer", name)
    return value


def validate_input(job_input: Any, settings: Settings) -> GenerationRequest:
    if not isinstance(job_input, dict):
        raise ValidationError("Job 'input' must be a JSON object")

    unknown = sorted(set(job_input) - ALLOWED_KEYS)
    if unknown:
        raise ValidationError(
            f"Unknown input field(s): {', '.join(unknown)}. Allowed: {', '.join(sorted(ALLOWED_KEYS))}",
            unknown[0],
        )

    # image_url ----------------------------------------------------------------
    image_url = job_input.get("image_url")
    if not isinstance(image_url, str) or not image_url.strip():
        raise ValidationError("'image_url' is required and must be a non-empty string", "image_url")
    image_url = image_url.strip()
    try:
        parts = urlsplit(image_url)
        valid_url = parts.scheme in {"http", "https"} and bool(parts.hostname)
    except ValueError:
        valid_url = False
    if not valid_url:
        raise ValidationError("'image_url' must be an absolute http(s) URL", "image_url")

    # prompt -------------------------------------------------------------------
    prompt = job_input.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValidationError("'prompt' is required and must be a non-empty string", "prompt")
    prompt = prompt.strip()
    if len(prompt) > settings.max_prompt_chars:
        raise ValidationError(f"'prompt' must be at most {settings.max_prompt_chars} characters", "prompt")

    # resolution ---------------------------------------------------------------
    resolution = job_input.get("resolution")
    if resolution is None:
        resolution = settings.default_resolution
    if not isinstance(resolution, str) or resolution not in RESOLUTIONS:
        raise ValidationError(f"'resolution' must be one of: {', '.join(RESOLUTIONS)}", "resolution")

    # num_frames ---------------------------------------------------------------
    num_frames = job_input.get("num_frames")
    if num_frames is None:
        num_frames = settings.max_num_frames
    num_frames = _require_int("num_frames", num_frames)
    if not settings.min_num_frames <= num_frames <= settings.max_num_frames:
        raise ValidationError(
            f"'num_frames' must be between {settings.min_num_frames} and {settings.max_num_frames}", "num_frames"
        )
    if num_frames % 4 != 1:  # the VAE compresses time 4x after the first frame
        raise ValidationError("'num_frames' must be 4n+1 (17, 21, ..., 81)", "num_frames")

    # seed ---------------------------------------------------------------------
    seed = job_input.get("seed")
    if seed is None:
        seed = secrets.randbelow(MAX_SEED + 1)
    else:
        seed = _require_int("seed", seed)
        if not 0 <= seed <= MAX_SEED:
            raise ValidationError(f"'seed' must be between 0 and {MAX_SEED}", "seed")

    return GenerationRequest(
        image_url=image_url, prompt=prompt, resolution=resolution, num_frames=num_frames, seed=seed
    )


def validate_dimensions(width: int, height: int, settings: Settings) -> None:
    if min(width, height) < settings.min_image_side:
        raise ValidationError(
            f"Image is {width}x{height}; both sides must be at least {settings.min_image_side}px",
            "image_url",
            "INVALID_IMAGE",
        )
    if width * height > settings.max_image_pixels:
        raise ValidationError(
            f"Image is {width}x{height}; at most {settings.max_image_pixels} pixels are allowed",
            "image_url",
            "INVALID_IMAGE",
        )
    if max(width, height) / min(width, height) > settings.max_aspect_ratio:
        raise ValidationError(
            f"Image is {width}x{height}; the aspect ratio must be between "
            f"1:{settings.max_aspect_ratio} and {settings.max_aspect_ratio}:1",
            "image_url",
            "INVALID_IMAGE",
        )


def output_size(width: int, height: int, resolution: str) -> tuple[int, int]:
    """(width, height) that WanI2V.generate produces for this source image."""
    max_area, _ = RESOLUTIONS[resolution]
    ratio = height / width
    # 8x VAE downsampling, then 2x2 patches: multiples of 16.
    out_h = int(math.sqrt(max_area * ratio) // 8 // 2 * 2) * 8
    out_w = int(math.sqrt(max_area / ratio) // 8 // 2 * 2) * 8
    return out_w, out_h
