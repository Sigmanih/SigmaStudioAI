"""Scelta esplicita del codec, con fallback CPU senza dipendenze da NVIDIA."""
import pytest
from core.modules.sigma_creative_lab.video import postprocess, production, ambient_loop


@pytest.mark.parametrize('available,encoder', [(True, 'hevc_nvenc'), (False, 'libx265')])
def test_hevc_uses_selected_gpu_or_cpu(monkeypatch, available, encoder):
    monkeypatch.setattr(postprocess, 'nvenc_available', lambda gpu: available)
    args = postprocess.video_encoder_args(23, gpu=0, codec='hevc')
    assert args[args.index('-c:v') + 1] == encoder
    assert args[args.index('-cq' if available else '-crf') + 1] == '23'
    if available:
        assert args[args.index('-gpu') + 1] == '0'


def test_loop_codec_settings_are_validated():
    assert production.validate_settings({'loop_export_codec': 'hevc', 'loop_export_quality': 23})['loop_export_codec'] == 'hevc'
    with pytest.raises(ValueError):
        production.validate_settings({'loop_export_codec': 'unknown'})


def test_space_estimate_counts_final_aac_instead_of_repeating_pcm():
    # Video da 0,08 Mbit/s e AAC da 192 kbit/s: dieci ore entrano in 2 GB, il PCM no.
    estimate = ambient_loop._estimated_export_bytes(100000, 10, 36000, 36000 * 192000 / 8)
    assert 1_200_000_000 < estimate < 1_300_000_000
    assert estimate * 1.15 < 2_000_000_000
