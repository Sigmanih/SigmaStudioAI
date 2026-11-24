"""Il mix audio deve produrre un film riproducibile anche senza ducking."""
from pathlib import Path

import pytest

from core.modules.sigma_creative_lab.video import production as P
from core.modules.sigma_creative_lab.video.soundtrack import mix_soundtrack


@pytest.mark.parametrize('duck', [False, True])
def test_mix_reale_con_e_senza_ducking(tmp_path: Path, duck: bool):
    try:
        ff = P.ffmpeg_bin()
    except RuntimeError:
        pytest.skip('FFmpeg non installato')
    video, music, output = tmp_path/'video.mp4', tmp_path/'music.wav', tmp_path/'mix.mp4'
    P._run([ff, '-v', 'error', '-y', '-f', 'lavfi', '-i', 'color=c=blue:s=320x192:r=24',
            '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000', '-t', '2',
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', str(video)])
    P._run([ff, '-v', 'error', '-y', '-f', 'lavfi', '-i',
            'sine=frequency=220:sample_rate=48000:duration=2', str(music)])
    mix_soundtrack(video, music, output, music_db=-14, clip_db=-96, duck=duck)
    info = P.probe(output)
    assert info['has_audio'] and info['frames'] == 48
    assert abs(info['duration']-2) < .1
    # Il controllo decodifica davvero entrambe le tracce, oltre a verificare il contenitore.
    P._run([ff, '-v', 'error', '-xerror', '-i', str(output), '-f', 'null', '-'])
