"""Where generated videos go. Same backends and output shape as the image worker.

- s3:     upload to any S3-compatible bucket (AWS S3, Cloudflare R2, Backblaze B2,
          MinIO, ...) and return a URL. Recommended for production.
- base64: return the MP4 inline. Only for small tests: RunPod caps /run results
          at 10 MB, so larger files are refused with a clear error.
- local:  write to LOCAL_OUTPUT_DIR. Only useful for local testing.
"""

from __future__ import annotations

import base64
import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any

from config import Settings

logger = logging.getLogger("worker.storage")

CONTENT_TYPE = "video/mp4"


class Storage:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._s3 = None
        if settings.storage_backend == "s3":
            import boto3
            from botocore.config import Config

            self._s3 = boto3.client(
                "s3",
                endpoint_url=settings.s3_endpoint_url,
                region_name=settings.s3_region,
                aws_access_key_id=settings.s3_access_key_id,
                aws_secret_access_key=settings.s3_secret_access_key,
                config=Config(signature_version="s3v4", retries={"max_attempts": 3, "mode": "standard"}),
            )

    def save(self, video_path: str, job_id: str) -> dict[str, Any]:
        with open(video_path, "rb") as f:
            data = f.read()
        backend = self.settings.storage_backend

        if backend == "base64":
            if len(data) > self.settings.base64_max_bytes:
                raise ValueError(
                    f"The MP4 is {len(data)} bytes, over the {self.settings.base64_max_bytes}-byte limit "
                    "for STORAGE_BACKEND=base64; use STORAGE_BACKEND=s3"
                )
            return {
                "video_base64": base64.b64encode(data).decode("ascii"),
                "content_type": CONTENT_TYPE,
                "size_bytes": len(data),
            }

        date_prefix = datetime.now(timezone.utc).strftime("%Y/%m/%d")
        filename = f"{job_id}-{uuid.uuid4().hex[:8]}.mp4"

        if backend == "local":
            directory = os.path.join(self.settings.local_output_dir, date_prefix)
            os.makedirs(directory, exist_ok=True)
            path = os.path.abspath(os.path.join(directory, filename))
            with open(path, "wb") as f:
                f.write(data)
            return {"video_path": path, "content_type": CONTENT_TYPE, "size_bytes": len(data)}

        key = f"{self.settings.s3_prefix}{date_prefix}/{filename}"
        self._s3.put_object(
            Bucket=self.settings.s3_bucket,
            Key=key,
            Body=data,
            ContentType=CONTENT_TYPE,
        )
        if self.settings.s3_public_base_url:
            url = f"{self.settings.s3_public_base_url.rstrip('/')}/{key}"
        else:
            url = self._s3.generate_presigned_url(
                "get_object",
                Params={"Bucket": self.settings.s3_bucket, "Key": key},
                ExpiresIn=self.settings.s3_presign_expiry_seconds,
            )
        logger.info("Uploaded %d bytes to s3://%s/%s", len(data), self.settings.s3_bucket, key)
        return {
            "video_url": url,
            "bucket": self.settings.s3_bucket,
            "key": key,
            "content_type": CONTENT_TYPE,
            "size_bytes": len(data),
        }
