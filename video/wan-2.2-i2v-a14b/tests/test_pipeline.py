"""Checks against the real Wan code and pinned dependencies, on CPU and without weights.

Skipped unless torch and wan are installed; run it in the worker image (see README).
"""

import inspect
from functools import partial

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    torch.cuda.current_device = lambda: 0  # wan.modules.t5 calls this at import time
i2v = pytest.importorskip("wan.image2video")

import numpy as np  # noqa: E402

import inference  # noqa: E402
from config import RESOLUTIONS, Settings  # noqa: E402
from validation import GenerationRequest, output_size  # noqa: E402


@pytest.fixture
def tiny_model():
    torch.manual_seed(0)
    return i2v.WanModel(
        model_type="i2v", in_dim=36, dim=48, ffn_dim=64, freq_dim=16, text_dim=32, num_heads=4, num_layers=2
    ).eval()


def test_sdpa_attention_runs_the_real_model(tiny_model):
    inference.use_sdpa_attention()
    latent, cond = torch.randn(16, 3, 8, 8), torch.randn(20, 3, 8, 8)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        out = tiny_model([latent], t=torch.tensor([500.0]), context=[torch.randn(5, 32)], seq_len=48, y=[cond])
        assert out[0].shape == (16, 3, 8, 8)
        assert torch.isfinite(out[0]).all()
        with pytest.raises(RuntimeError, match="padded"):
            tiny_model([latent], t=torch.tensor([500.0]), context=[torch.randn(5, 32)], seq_len=64, y=[cond])


def test_converting_while_loading_matches_upstream(tiny_model, tmp_path):
    tiny_model.save_pretrained(tmp_path)
    upstream = i2v.WanModel.from_pretrained(tmp_path).to(torch.bfloat16)
    ours = partial(i2v.WanModel.from_pretrained, torch_dtype=torch.bfloat16)(tmp_path)
    expected = upstream.state_dict()
    assert ours.state_dict().keys() == expected.keys()
    for name, tensor in ours.state_dict().items():
        assert tensor.dtype == torch.bfloat16 and torch.equal(tensor, expected[name]), name
    assert torch.equal(ours.freqs, upstream.freqs)


def test_output_size_matches_upstream():
    rng = np.random.default_rng(0)
    for height, width in rng.integers(256, 4000, size=(2000, 2)).tolist() + [[480, 832], [720, 1280]]:
        for resolution, (max_area, _) in RESOLUTIONS.items():
            ratio = height / width  # the formula in WanI2V.generate
            lat_h = round(np.sqrt(max_area * ratio) // 8 // 2 * 2)
            lat_w = round(np.sqrt(max_area / ratio) // 8 // 2 * 2)
            assert output_size(width, height, resolution) == (lat_w * 8, lat_h * 8)


def test_video_is_encoded_and_verified(tmp_path):
    frames = torch.linspace(-1, 1, 17).view(1, 17, 1, 1).expand(3, 17, 64, 96)
    path = tmp_path / "out.mp4"
    inference.write_video(frames, str(path))
    assert path.read_bytes()[4:8] == b"ftyp"


def test_failed_encoding_is_reported(tmp_path):
    with pytest.raises(RuntimeError, match="Encoding"):
        inference.write_video(torch.zeros(3, 17, 64, 96), str(tmp_path / "missing" / "out.mp4"))


def test_generate_calls_upstream_correctly(monkeypatch):
    """Bind our call to the real signature; the pipeline itself needs a GPU."""
    signature = inspect.signature(i2v.WanI2V.generate)
    seen = {}

    class Pipe:
        config = __import__("wan.configs", fromlist=["WAN_CONFIGS"]).WAN_CONFIGS["i2v-A14B"]

        def generate(self, *args, **kwargs):
            seen.update(signature.bind(self, *args, **kwargs).arguments)
            return torch.zeros(3, 17, 64, 96)

    for name in ("reset_peak_memory_stats", "synchronize"):
        monkeypatch.setattr(torch.cuda, name, lambda *_: None)
    for name in ("max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, name, lambda *_: 0)
    generator = inference.WanGenerator(Settings(storage_backend="base64"))
    generator.pipe, generator._torch = Pipe(), torch
    video = generator.generate(GenerationRequest("u", "p", "480p", 17, 7), object())
    assert (video.width, video.height, video.num_frames) == (96, 64, 17)
    assert (seen["shift"], seen["sampling_steps"], seen["guide_scale"]) == (3.0, 40, (3.5, 3.5))
    assert (seen["seed"], seen["frame_num"], seen["offload_model"]) == (7, 17, True)
