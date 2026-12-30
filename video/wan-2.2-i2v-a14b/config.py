"""Worker configuration, read once from environment variables.

Nothing secret has a default here; tokens and storage keys must come from the
RunPod endpoint's environment variables (or a local, untracked .env file).
"""

from __future__ import annotations

import os
from dataclasses import dataclass


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {value!r}") from exc


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {value!r}") from exc


def _env_str(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


FPS = 16  # wan_shared_cfg.sample_fps; fixed by the model

# Pixel area and noise-schedule shift per resolution. Upstream keeps the input
# image's aspect ratio and only fixes the area. Shift 5.0 is the model default;
# upstream's WanI2V.generate docstring recommends 3.0 for 480p.
RESOLUTIONS: dict[str, tuple[int, float]] = {
    "480p": (832 * 480, 3.0),
    "720p": (1280 * 720, 5.0),
}


@dataclass(frozen=True)
class Settings:
    # --- Model -------------------------------------------------------------
    model_id: str = "Wan-AI/Wan2.2-I2V-A14B"
    # Pinned: the commit whose files and sizes were checked for this worker.
    model_revision: str = "206a9ee1b7bfaaf8f7e4d81335650533490646a3"
    hf_token: str | None = None
    model_cache_dir: str = "/models/hf"
    # Free space that must remain after the download (temp files, MP4 outputs).
    disk_headroom_gb: int = 10
    # Defaults match upstream's documented single-GPU command
    # (--offload_model True --convert_model_dtype).
    offload_model: bool = True
    convert_model_dtype: bool = True

    # --- Generation ---------------------------------------------------------
    default_resolution: str = "480p"
    max_num_frames: int = 81
    sample_steps: int = 40

    # --- Validation limits --------------------------------------------------
    min_num_frames: int = 17
    max_prompt_chars: int = 2000
    max_image_bytes: int = 20 * 1024 * 1024
    min_image_side: int = 256
    max_image_pixels: int = 40_000_000
    max_aspect_ratio: float = 2.5  # long side / short side; covers 21:9
    # Only for local tests against e.g. MinIO on localhost.
    allow_private_image_urls: bool = False

    # --- Output / storage ---------------------------------------------------
    # s3 | base64 | local
    storage_backend: str = "s3"
    # RunPod caps /run results at 10 MB; base64 adds a third.
    base64_max_bytes: int = 7_000_000
    s3_bucket: str | None = None
    s3_endpoint_url: str | None = None
    s3_region: str | None = None
    s3_access_key_id: str | None = None
    s3_secret_access_key: str | None = None
    s3_prefix: str = "wan-i2v/"
    s3_public_base_url: str | None = None
    s3_presign_expiry_seconds: int = 7 * 24 * 3600
    local_output_dir: str = "./outputs"

    # --- Testing ------------------------------------------------------------
    # MOCK_MODE=1 runs everything except the model. It returns no video.
    mock_mode: bool = False

    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> "Settings":
        settings = cls(
            model_id=_env_str("MODEL_ID", cls.model_id),
            model_revision=_env_str("MODEL_REVISION", cls.model_revision),
            hf_token=_env_str("HF_TOKEN"),
            model_cache_dir=_env_str("MODEL_CACHE_DIR", cls.model_cache_dir),
            disk_headroom_gb=_env_int("DISK_HEADROOM_GB", cls.disk_headroom_gb),
            offload_model=_env_bool("OFFLOAD_MODEL", cls.offload_model),
            convert_model_dtype=_env_bool("CONVERT_MODEL_DTYPE", cls.convert_model_dtype),
            default_resolution=(_env_str("DEFAULT_RESOLUTION", cls.default_resolution) or "480p").lower(),
            max_num_frames=_env_int("MAX_NUM_FRAMES", cls.max_num_frames),
            sample_steps=_env_int("SAMPLE_STEPS", cls.sample_steps),
            allow_private_image_urls=_env_bool("ALLOW_PRIVATE_IMAGE_URLS", False),
            storage_backend=(_env_str("STORAGE_BACKEND", cls.storage_backend) or "s3").lower(),
            s3_bucket=_env_str("S3_BUCKET"),
            s3_endpoint_url=_env_str("S3_ENDPOINT_URL"),
            s3_region=_env_str("S3_REGION"),
            s3_access_key_id=_env_str("S3_ACCESS_KEY_ID"),
            s3_secret_access_key=_env_str("S3_SECRET_ACCESS_KEY"),
            s3_prefix=_env_str("S3_PREFIX", cls.s3_prefix) or "",
            s3_public_base_url=_env_str("S3_PUBLIC_BASE_URL"),
            s3_presign_expiry_seconds=_env_int("S3_PRESIGN_EXPIRY_SECONDS", cls.s3_presign_expiry_seconds),
            local_output_dir=_env_str("LOCAL_OUTPUT_DIR", cls.local_output_dir),
            mock_mode=_env_bool("MOCK_MODE", False),
            log_level=(_env_str("LOG_LEVEL", cls.log_level) or "INFO").upper(),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        """Fail fast at worker startup on misconfiguration."""
        if self.default_resolution not in RESOLUTIONS:
            raise ValueError(f"DEFAULT_RESOLUTION must be one of: {', '.join(RESOLUTIONS)}")
        if self.max_num_frames < self.min_num_frames or self.max_num_frames % 4 != 1:
            raise ValueError(f"MAX_NUM_FRAMES must be 4n+1 and at least {self.min_num_frames}")
        if self.sample_steps < 1:
            raise ValueError("SAMPLE_STEPS must be at least 1")
        if self.storage_backend not in {"s3", "base64", "local"}:
            raise ValueError("STORAGE_BACKEND must be one of: s3, base64, local")
        if self.storage_backend == "s3":
            missing = [
                name
                for name, value in (
                    ("S3_BUCKET", self.s3_bucket),
                    ("S3_ACCESS_KEY_ID", self.s3_access_key_id),
                    ("S3_SECRET_ACCESS_KEY", self.s3_secret_access_key),
                )
                if not value
            ]
            if missing:
                raise ValueError(
                    "STORAGE_BACKEND=s3 requires these environment variables: " + ", ".join(missing)
                )
