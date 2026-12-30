"""RunPod Serverless entry point for Wan2.2-I2V-A14B image-to-video.

The model is loaded once at worker start, before runpod.serverless.start()
begins pulling jobs, so every job served by this process reuses the pipeline.
"""

from __future__ import annotations

import logging
import os
import sys
import time
import traceback
from typing import Any

import runpod

from config import FPS, Settings
from errors import WorkerError
from image_source import load_image
from inference import Generator, build_generator
from storage import Storage
from validation import output_size, validate_input

CONTRACT_VERSION = "1.0"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("worker.handler")

# If initialisation fails, the worker still starts so each job gets a clear error
# rather than RunPod restarting the container (and re-downloading 126 GB) in a loop.
SETTINGS: Settings | None = None
GENERATOR: Generator | None = None
STORAGE: Storage | None = None
INIT_ERROR: str | None = None


def init_worker() -> None:
    global SETTINGS, GENERATOR, STORAGE, INIT_ERROR
    t0 = time.perf_counter()
    try:
        SETTINGS = Settings.from_env()
        logging.getLogger().setLevel(SETTINGS.log_level)
        logger.info(
            "Initialising worker: model=%s mock=%s storage=%s offload=%s convert_dtype=%s",
            SETTINGS.model_id,
            SETTINGS.mock_mode,
            SETTINGS.storage_backend,
            SETTINGS.offload_model,
            SETTINGS.convert_model_dtype,
        )
        STORAGE = Storage(SETTINGS)
        generator = build_generator(SETTINGS)
        generator.load()
        GENERATOR = generator
        INIT_ERROR = None
        logger.info("Worker ready in %.1fs", time.perf_counter() - t0)
    except Exception as exc:  # noqa: BLE001 - we want to report any startup failure
        INIT_ERROR = f"{type(exc).__name__}: {exc}"
        logger.error("Worker initialisation failed after %.1fs: %s", time.perf_counter() - t0, INIT_ERROR)
        logger.error(traceback.format_exc())


def handler(job: dict[str, Any]) -> dict[str, Any]:
    job_id = str(job.get("id", "local"))
    try:
        return _run(job, job_id)
    except WorkerError as exc:
        logger.warning("Job %s failed: %s: %s", job_id, exc.code, exc.message)
        return exc.to_result()


def _run(job: dict[str, Any], job_id: str) -> dict[str, Any]:
    if INIT_ERROR is not None or GENERATOR is None or SETTINGS is None or STORAGE is None:
        raise WorkerError("WORKER_INIT_FAILED", f"Worker failed to initialise: {INIT_ERROR or 'unknown error'}")

    request = validate_input(job.get("input"), SETTINGS)
    image = load_image(request.image_url, SETTINGS)
    width, height = output_size(*image.size, request.resolution)
    # The image URL may be presigned, so it is never logged or returned.
    logger.info(
        "Job %s: source=%dx%d output=%dx%d frames=%d seed=%d prompt_chars=%d",
        job_id, *image.size, width, height, request.num_frames, request.seed, len(request.prompt),
    )

    try:
        video = GENERATOR.generate(request, image)
    except Exception as exc:  # noqa: BLE001
        logger.error("Job %s: generation failed: %s\n%s", job_id, exc, traceback.format_exc())
        if "OutOfMemoryError" in type(exc).__name__:
            raise WorkerError(
                "OUT_OF_MEMORY", "GPU out of memory: use 480p, fewer frames, or OFFLOAD_MODEL=1"
            ) from exc
        raise WorkerError("GENERATION_FAILED", f"Generation failed: {type(exc).__name__}: {exc}") from exc

    result: dict[str, Any] = {
        "contract_version": CONTRACT_VERSION,
        "model": SETTINGS.model_id,
        "mock": SETTINGS.mock_mode,
        "parameters": {
            "resolution": request.resolution,
            "num_frames": request.num_frames,
            "seed": request.seed,
            "num_inference_steps": SETTINGS.sample_steps,
        },
    }
    if video is None:  # MOCK_MODE: validated input, planned size, and no video
        return {**result, "planned_video": _video_metadata(width, height, request.num_frames)}

    try:
        t0 = time.perf_counter()
        stored = STORAGE.save(video.path, job_id)
        upload_seconds = time.perf_counter() - t0
    except Exception as exc:  # noqa: BLE001
        logger.error("Job %s: storing video failed: %s\n%s", job_id, exc, traceback.format_exc())
        raise WorkerError(
            "STORAGE_FAILED", f"Video was generated but could not be stored: {type(exc).__name__}: {exc}"
        ) from exc
    finally:
        os.unlink(video.path)

    metrics = dict(video.metrics)
    return {
        **stored,
        **result,
        "video": _video_metadata(video.width, video.height, video.num_frames),
        "timings": {
            "generation_seconds": metrics.pop("inference_seconds"),
            "encode_seconds": metrics.pop("encode_seconds"),
            "upload_seconds": round(upload_seconds, 3),
        },
        "metrics": {**GENERATOR.init_metrics, **metrics},
    }


def _video_metadata(width: int, height: int, num_frames: int) -> dict[str, Any]:
    return {
        "width": width,
        "height": height,
        "num_frames": num_frames,
        "fps": FPS,
        "duration_seconds": round(num_frames / FPS, 3),
    }


if __name__ == "__main__":
    init_worker()
    runpod.serverless.start({"handler": handler})
