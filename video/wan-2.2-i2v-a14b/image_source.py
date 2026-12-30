"""Fetch and check the source image."""

from __future__ import annotations

import io
import ipaddress
import socket
import time
from urllib.parse import urljoin, urlsplit

import requests
from PIL import Image, ImageOps

from config import Settings
from errors import ValidationError
from validation import validate_dimensions

ALLOWED_FORMATS = ("JPEG", "PNG", "WEBP")
# Object stores often serve images with a generic type; the bytes decide.
GENERIC_TYPES = {"", "application/octet-stream", "binary/octet-stream"}
MAX_REDIRECTS = 3
DEADLINE_SECONDS = 60


def _fetch_error(message: str) -> ValidationError:
    return ValidationError(message, "image_url", "IMAGE_FETCH_FAILED")


def _check_host(url: str) -> None:
    """Refuse internal addresses, so a job cannot probe the worker's network."""
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise _fetch_error("'image_url' redirected to an unsupported URL")
    try:
        infos = socket.getaddrinfo(parts.hostname, None)
    except (OSError, UnicodeError) as exc:
        raise _fetch_error("Could not resolve the 'image_url' host") from exc
    if any(not ipaddress.ip_address(info[4][0].split("%")[0]).is_global for info in infos):
        raise _fetch_error("'image_url' must point to a public address")


def _download(url: str, settings: Settings) -> bytes:
    deadline = time.monotonic() + DEADLINE_SECONDS
    for _ in range(MAX_REDIRECTS + 1):
        if not settings.allow_private_image_urls:
            _check_host(url)
        try:
            with requests.get(url, stream=True, timeout=(10, 30), allow_redirects=False) as response:
                if response.is_redirect:
                    url = urljoin(url, response.headers["location"])
                    continue
                if response.status_code != 200:
                    raise _fetch_error(f"Fetching 'image_url' returned HTTP {response.status_code}")
                mime = response.headers.get("content-type", "").split(";")[0].strip().lower()
                if mime not in GENERIC_TYPES and not mime.startswith("image/"):
                    raise ValidationError(f"'image_url' returned {mime}, not an image", "image_url", "INVALID_IMAGE")
                data = bytearray()
                for chunk in response.iter_content(64 * 1024):
                    data += chunk
                    if len(data) > settings.max_image_bytes:
                        raise ValidationError(
                            f"Image is larger than {settings.max_image_bytes} bytes", "image_url", "INVALID_IMAGE"
                        )
                    if time.monotonic() > deadline:
                        raise _fetch_error("Fetching 'image_url' took too long")
                return bytes(data)
        except (requests.RequestException, ValueError) as exc:
            # The exception text can contain a presigned URL, so only name its type.
            raise _fetch_error(f"Could not fetch 'image_url' ({type(exc).__name__})") from exc
    raise _fetch_error("'image_url' redirected too many times")


def load_image(url: str, settings: Settings) -> Image.Image:
    data = _download(url, settings)
    try:
        image = Image.open(io.BytesIO(data), formats=ALLOWED_FORMATS)
        validate_dimensions(*image.size, settings)  # before decoding the pixels
        return ImageOps.exif_transpose(image).convert("RGB")
    except ValidationError:
        raise
    except Exception as exc:  # noqa: BLE001 - Pillow raises many types on corrupt files
        raise ValidationError(
            f"'image_url' is not a readable image; allowed formats: {', '.join(ALLOWED_FORMATS)}",
            "image_url",
            "INVALID_IMAGE",
        ) from exc
