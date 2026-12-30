"""Mock-mode tests: validation, image fetching, the handler and storage, without torch or a GPU."""

import base64
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from PIL import Image

import handler as worker
import image_source
from config import Settings
from errors import ValidationError
from inference import GeneratedVideo
from validation import MAX_SEED, output_size, validate_input

URL = "https://example.com/a.png"


def png(width, height):
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), "teal").save(buffer, format="PNG")
    return buffer.getvalue()


ROUTES = {
    "/ok.png": (200, "image/png", png(640, 360)),
    "/generic": (200, "application/octet-stream", png(640, 360)),
    "/page": (200, "text/html", b"<html>"),
    "/fake.png": (200, "image/png", b"not an image"),
    "/gif": (200, "image/gif", b"GIF89a"),
    "/small.png": (200, "image/png", png(100, 100)),
    "/wide.png": (200, "image/png", png(1200, 300)),
    "/big.png": (200, "image/png", b"0" * 3000),
}


@pytest.fixture(scope="module")
def server():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", "/ok.png")
                self.end_headers()
                return
            if self.path == "/loop":
                self.send_response(302)
                self.send_header("Location", "/loop")
                self.end_headers()
                return
            status, mime, body = ROUTES.get(self.path, (404, "text/plain", b"missing"))
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


@pytest.fixture
def settings():
    return Settings(mock_mode=True, storage_backend="base64", allow_private_image_urls=True)


@pytest.fixture
def ready_worker(monkeypatch):
    monkeypatch.setenv("MOCK_MODE", "1")
    monkeypatch.setenv("STORAGE_BACKEND", "base64")
    monkeypatch.setenv("ALLOW_PRIVATE_IMAGE_URLS", "1")
    worker.init_worker()
    assert worker.INIT_ERROR is None
    yield worker


# --- validation ------------------------------------------------------------

def test_defaults_applied(settings):
    req = validate_input({"image_url": URL, "prompt": "  the cat turns  "}, settings)
    assert req.prompt == "the cat turns"
    assert (req.resolution, req.num_frames) == ("480p", 81)
    assert 0 <= req.seed <= MAX_SEED


@pytest.mark.parametrize(
    "payload, field",
    [
        (None, None),
        ({"prompt": "x"}, "image_url"),
        ({"image_url": "ftp://x/a.png", "prompt": "x"}, "image_url"),
        ({"image_url": "http://[bad", "prompt": "x"}, "image_url"),
        ({"image_url": "/a.png", "prompt": "x"}, "image_url"),
        ({"image_url": URL}, "prompt"),
        ({"image_url": URL, "prompt": "  "}, "prompt"),
        ({"image_url": URL, "prompt": "x" * 2001}, "prompt"),
        ({"image_url": URL, "prompt": "x", "resolution": "1080p"}, "resolution"),
        ({"image_url": URL, "prompt": "x", "resolution": 480}, "resolution"),
        ({"image_url": URL, "prompt": "x", "num_frames": 80}, "num_frames"),
        ({"image_url": URL, "prompt": "x", "num_frames": 13}, "num_frames"),
        ({"image_url": URL, "prompt": "x", "num_frames": 85}, "num_frames"),
        ({"image_url": URL, "prompt": "x", "num_frames": True}, "num_frames"),
        ({"image_url": URL, "prompt": "x", "seed": -1}, "seed"),
        ({"image_url": URL, "prompt": "x", "seed": "1"}, "seed"),
        ({"image_url": URL, "prompt": "x", "fps": 24}, "fps"),
    ],
)
def test_invalid_inputs(settings, payload, field):
    with pytest.raises(ValidationError) as exc:
        validate_input(payload, settings)
    assert (exc.value.code, exc.value.field) == ("INVALID_INPUT", field)


@pytest.mark.parametrize(
    "source, resolution, expected",
    [
        ((1280, 720), "720p", (1280, 720)),
        ((720, 1280), "720p", (720, 1280)),
        ((832, 480), "480p", (832, 464)),  # upstream's float rounding, not a typo
        ((1000, 1000), "480p", (624, 624)),
    ],
)
def test_output_size(source, resolution, expected):
    assert output_size(*source, resolution) == expected


@pytest.mark.parametrize("env", [{"MAX_NUM_FRAMES": "80"}, {"DEFAULT_RESOLUTION": "1080p"}, {"STORAGE_BACKEND": "ftp"}])
def test_bad_config_rejected(monkeypatch, env):
    monkeypatch.setenv("STORAGE_BACKEND", "base64")
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=next(iter(env))):
        Settings.from_env()


# --- image fetching ----------------------------------------------------------

@pytest.mark.parametrize("path", ["/ok.png", "/generic", "/redirect"])
def test_image_loaded(server, settings, path):
    image = image_source.load_image(server + path, settings)
    assert (image.size, image.mode) == ((640, 360), "RGB")


@pytest.mark.parametrize(
    "path, code",
    [
        ("/missing", "IMAGE_FETCH_FAILED"),
        ("/loop", "IMAGE_FETCH_FAILED"),
        ("/page", "INVALID_IMAGE"),
        ("/fake.png", "INVALID_IMAGE"),
        ("/gif", "INVALID_IMAGE"),
        ("/small.png", "INVALID_IMAGE"),
        ("/wide.png", "INVALID_IMAGE"),
    ],
)
def test_bad_images_rejected(server, settings, path, code):
    with pytest.raises(ValidationError) as exc:
        image_source.load_image(server + path, settings)
    assert exc.value.code == code


def test_image_too_large(server):
    small_limit = Settings(storage_backend="base64", allow_private_image_urls=True, max_image_bytes=1000)
    with pytest.raises(ValidationError, match="larger than 1000 bytes"):
        image_source.load_image(server + "/big.png", small_limit)


def test_private_addresses_refused(server):
    with pytest.raises(ValidationError, match="public address"):
        image_source.load_image(server + "/ok.png", Settings(storage_backend="base64"))


def test_exif_rotation_applied(settings, monkeypatch):
    image = Image.new("RGB", (640, 360))
    exif = image.getexif()
    exif[0x0112] = 6  # rotated 90 degrees
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    monkeypatch.setattr(image_source, "_download", lambda *_: buffer.getvalue())
    assert image_source.load_image(URL, settings).size == (360, 640)


# --- handler -----------------------------------------------------------------

def job(server, **extra):
    return {"id": "job-1", "input": {"image_url": server + "/ok.png", "prompt": "pan left", "seed": 7, **extra}}


def fake_video(tmp_path, data=b"mp4-bytes"):
    """Stands in for the model so the post-inference path can be tested."""
    path = tmp_path / "v.mp4"
    path.write_bytes(data)
    metrics = {"inference_seconds": 1.0, "encode_seconds": 0.1, "peak_vram_allocated_gib": 2.0}
    return GeneratedVideo(str(path), 832, 464, 81, metrics)


def test_mock_mode_returns_no_video(server, ready_worker):
    out = ready_worker.handler(job(server))
    assert out["mock"] is True
    assert not any(key.startswith("video") for key in out)
    assert out["planned_video"] == {
        "width": 832, "height": 464, "num_frames": 81, "fps": 16, "duration_seconds": 5.062,
    }


def test_handler_success(server, ready_worker, monkeypatch, tmp_path):
    video = fake_video(tmp_path)
    monkeypatch.setattr(ready_worker.GENERATOR, "generate", lambda *_: video)
    out = ready_worker.handler(job(server))
    assert "error" not in out
    assert base64.b64decode(out["video_base64"]) == b"mp4-bytes"
    assert out["parameters"]["seed"] == 7
    assert out["metrics"]["peak_vram_allocated_gib"] == 2.0
    assert not (tmp_path / "v.mp4").exists()  # temp file cleaned up


def test_errors_are_structured(ready_worker):
    out = ready_worker.handler({"id": "bad", "input": {"prompt": "x"}})
    assert set(out) == {"error"}
    assert json.loads(out["error"])["code"] == "INVALID_INPUT"


@pytest.mark.parametrize("name, code", [("RuntimeError", "GENERATION_FAILED"), ("OutOfMemoryError", "OUT_OF_MEMORY")])
def test_generation_failure(server, ready_worker, monkeypatch, name, code):
    def boom(*_):
        raise type(name, (Exception,), {})("kaboom")

    monkeypatch.setattr(ready_worker.GENERATOR, "generate", boom)
    assert json.loads(ready_worker.handler(job(server))["error"])["code"] == code


def test_oversized_base64_refused(server, ready_worker, monkeypatch, tmp_path):
    video = fake_video(tmp_path, b"0" * 7_000_001)
    monkeypatch.setattr(ready_worker.GENERATOR, "generate", lambda *_: video)
    error = json.loads(ready_worker.handler(job(server))["error"])
    assert error["code"] == "STORAGE_FAILED"
    assert "STORAGE_BACKEND=s3" in error["message"]


def test_init_error_when_s3_credentials_missing(monkeypatch):
    monkeypatch.setenv("MOCK_MODE", "1")
    monkeypatch.setenv("STORAGE_BACKEND", "s3")
    for name in ("S3_BUCKET", "S3_ACCESS_KEY_ID", "S3_SECRET_ACCESS_KEY"):
        monkeypatch.delenv(name, raising=False)
    worker.init_worker()
    error = json.loads(worker.handler({"id": "x", "input": {}})["error"])
    assert error["code"] == "WORKER_INIT_FAILED"
    assert "S3_BUCKET" in error["message"]
