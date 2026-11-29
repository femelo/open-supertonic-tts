"""Tests for inference, voice cloning and export.

Tests marked ``hub`` download weights from the Hugging Face Hub (~400 MB on
first run, cached afterwards); they are skipped when the Hub is unreachable.

    pytest tests            # all
    pytest tests -m "not hub"
"""
from __future__ import annotations

import math

import pytest
import torch

from open_supertonic_tts.utils.style import Style


def _hub_available() -> bool:
    try:
        from huggingface_hub import HfApi
        HfApi().model_info("fdemelo/open-supertonic2-pytorch")
        return True
    except Exception:
        return False


hub = pytest.mark.skipif(not _hub_available(), reason="Hugging Face Hub not reachable")


def test_style_roundtrip(tmp_path):
    s = Style(ttl_enc=torch.randn(1, 50, 256), dur_prd=torch.randn(1, 8, 16))
    s.save(tmp_path / "v.json")
    t = Style.load(tmp_path / "v.json")
    assert torch.allclose(s.ttl_enc, t.ttl_enc) and torch.allclose(s.dur_prd, t.dur_prd)


def test_export_kind_detection():
    from open_supertonic_tts.export import _kind

    sd = lambda *prefixes: {"state_dict": {f"{p}w": 0 for p in prefixes}}  # noqa: E731
    assert _kind(sd("encoder.", "decoder.")) == "autoencoder"
    assert _kind(sd("generator.")) == "supertonic"
    assert _kind(sd("ttl_style_encoder.", "dp_style_encoder.")) == "style_distill"
    assert _kind(sd("ttl_style_encoder.", "dur_wrapper.")) == "style_ttl"
    assert _kind(sd("dp_style_encoder.", "dur_wrapper.")) == "style_dp"
    assert _kind({**sd("ttl_style_encoder."), "hyper_parameters": {"lambda_wavlm": 1.0}}) == "style_sampling"
    with pytest.raises(ValueError):
        _kind(sd("something_else."))


@hub
def test_text_vectorizer():
    from open_supertonic_tts.models.modules.text_vectorizer import TextVectorizer

    v = TextVectorizer()
    ids, msk = v.tokenize(["Hello world.", "Hola."], lang_seq=["en", "es"])
    assert ids.shape[0] == 2 and msk.shape[0] == 2
    assert int(msk[0].sum()) > int(msk[1].sum()) > 0


@pytest.fixture(scope="module")
def tts_pt():
    from open_supertonic_tts import OpenSupertonicTTS
    return OpenSupertonicTTS.from_pretrained(backend="pt")


@hub
def test_synthesize_preset(tts_pt):
    assert "F1" in tts_pt.voices
    wav = tts_pt.synthesize("This is a test.", voice="F1", n_steps=2, seed=0)
    assert wav.dim() == 1 and wav.numel() > tts_pt.sample_rate // 2
    assert torch.isfinite(wav).all() and wav.abs().max() > 0.01


@hub
def test_onnx_and_pt_backends_match(tts_pt):
    from open_supertonic_tts import OpenSupertonicTTS

    tts_onnx = OpenSupertonicTTS.from_pretrained(backend="onnx", voice_cloning=False)
    a = tts_pt.synthesize("Same weights.", voice="M2", n_steps=2, seed=1)
    b = tts_onnx.synthesize("Same weights.", voice="M2", n_steps=2, seed=1)
    assert a.shape == b.shape
    assert (a - b).abs().max() < 1e-4


@hub
def test_from_pretrained_repo_ids(tts_pt):
    from open_supertonic_tts import OpenSupertonicTTS
    from open_supertonic_tts.utils import hub as hub_utils

    # explicit repo id, the ONNX repo with the backend detected, and the cached snapshot offline
    by_id = OpenSupertonicTTS.from_pretrained("fdemelo/open-supertonic2-pytorch", voice_cloning=False)
    onnx = OpenSupertonicTTS.from_pretrained("Supertone/supertonic-2", voice_cloning=False)
    offline = OpenSupertonicTTS.from_pretrained("fdemelo/open-supertonic2-pytorch", voice_cloning=False,
                                                local_files_only=True)
    assert hub_utils.detect_backend("Supertone/supertonic-2") == "onnx"
    ref = tts_pt.synthesize("Repository ids.", voice="F2", n_steps=2, seed=4)
    for m in (by_id, onnx, offline):
        assert "F2" in m.voices
        assert (m.synthesize("Repository ids.", voice="F2", n_steps=2, seed=4) - ref).abs().max() < 1e-4


@hub
def test_clone_voice(tts_pt, tmp_path):
    sr = tts_pt.sample_rate
    ref = tts_pt.synthesize("A reference recording of a few seconds for cloning.", voice="F3", seed=2)
    style = tts_pt.clone_voice(ref, sample_rate=sr)
    assert style.ttl_enc.shape == (1, 50, 256) and style.dur_prd.shape == (1, 8, 16)
    # Style tokens live on the unit sphere, like the presets
    assert torch.allclose(style.ttl_enc.norm(dim=-1), torch.ones(1, 50), atol=1e-3)
    style.save(tmp_path / "clone.json")
    wav = tts_pt.synthesize("Cloned.", voice=tmp_path / "clone.json", n_steps=2, seed=0)
    assert wav.numel() > 0 and not math.isnan(float(wav.abs().max()))


@hub
@pytest.mark.parametrize("method", ["guided", "tokens"])
def test_refine_voice(tts_pt, method):
    ref = tts_pt.synthesize("A short reference for refinement.", voice="M3", n_steps=2, seed=5)
    style = tts_pt.clone_voice(ref, sample_rate=tts_pt.sample_rate)
    refined = tts_pt.refine_voice(style, ref, sample_rate=tts_pt.sample_rate, steps=2, n_ode_steps=2, max_drift=None,
                                  method=method)
    assert refined.ttl_enc.shape == style.ttl_enc.shape
    assert not torch.equal(refined.ttl_enc, style.ttl_enc)          # the tokens moved
    assert torch.allclose(refined.ttl_enc.norm(dim=-1), torch.ones(1, 50), atol=1e-3)
    assert torch.equal(refined.dur_prd, style.dur_prd)              # duration style untouched


@pytest.mark.parametrize("select", ["similarity", "speaker-score"])
def test_refine_checkpoint_selection(tts_pt, select):
    """With the drift check on, refinement returns either the start or a checkpoint (never fails)."""
    ref = tts_pt.synthesize("A short reference for refinement.", voice="M1", n_steps=2, seed=7)
    style = tts_pt.clone_voice(ref, sample_rate=tts_pt.sample_rate)
    seen = []
    out = tts_pt.refine_voice(style, ref, sample_rate=tts_pt.sample_rate, steps=2, n_ode_steps=2,
                              checkpoint_every=1, select=select, on_checkpoint=lambda k, s: seen.append(s))
    assert len(seen) == 2
    assert out is style or any(torch.equal(out.ttl_enc, s.ttl_enc) for s in seen)


def test_guided_refine_coordinates(tts_pt):
    """Guided refinement: its style coordinates are well formed, and with no steps it returns the start."""
    ref = tts_pt.synthesize("A short reference for refinement.", voice="F2", n_steps=2, seed=3)
    style = tts_pt.clone_voice(ref, sample_rate=tts_pt.sample_rate)
    out = tts_pt.refine_voice(style, ref, sample_rate=tts_pt.sample_rate, steps=0, n_ode_steps=2, max_drift=None)
    assert out is style
    mu, V, sig, U = tts_pt._refiner._style_coordinates()
    assert mu.shape == (50, 256) and V.shape == (9, 50 * 256) and sig.shape == (9,)
    assert torch.allclose(U.T @ U, torch.eye(128, device=U.device), atol=1e-3)
