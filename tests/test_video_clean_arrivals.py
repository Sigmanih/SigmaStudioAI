"""Le guide indipendenti non riciclano gli arrivi generati e invalidano la cache se cambia la sorgente."""
import asyncio
from pathlib import Path

from PIL import Image

from core.modules.sigma_creative_lab.video import clean_arrivals as C
from core.modules.sigma_creative_lab.video import production as P


def test_ripresa_cache_e_riferimenti_puliti(tmp_path, monkeypatch):
    monkeypatch.setattr(P.paths, 'works_dir', lambda: tmp_path)
    monkeypatch.setattr(P.paths, 'workspace_dir', lambda: tmp_path)
    start, canonical = tmp_path/'start.png', tmp_path/'canonical.png'
    for target in [start, canonical]:
        Image.new('RGB', (320, 192), 'blue').save(target)
    plans = [{'id': str(i), 'end_reference': str(tmp_path/f'end_{i}.png'),
              'end_frame_prompt': 'Same slow journey, next clean view.', 'seed': i+100,
              'arrival_refs': [str(canonical)]} for i in range(2)]
    calls = []

    async def fake(model, prompt, out, **kwargs):
        calls.append(kwargs['refs'])
        Image.new('RGB', (320, 192), (len(calls)*20, 0, 0)).save(out)
        return {'path': str(out)}

    monkeypatch.setattr(C.image_gen, 'generate', fake)
    asyncio.run(C.generate(plans, 320, 192, 0))
    assert plans[0]['end_reference'] not in calls[1]
    assert str(canonical) in calls[1]
    asyncio.run(C.generate(plans, 320, 192, 0))
    assert len(calls) == 2
    Image.new('RGB', (320, 192), 'red').save(canonical)
    asyncio.run(C.generate(plans, 320, 192, 0))
    assert len(calls) == 4


def test_percorso_camera_indipendente_senza_rigenerazione_ai(tmp_path, monkeypatch):
    import pytest
    monkeypatch.setattr(P.paths, 'works_dir', lambda: tmp_path)
    monkeypatch.setattr(P.paths, 'workspace_dir', lambda: tmp_path)
    source = tmp_path/'source.png'
    image = Image.new('RGB', (320, 192), 'blue')
    for x in range(160, 320):
        for y in range(192):
            image.putpixel((x, y), (255, 0, 0))
    image.save(source)
    plans = [{'id': 'pan', 'end_reference': str(tmp_path/'pan.png'),
              'arrival_camera': {'source': str(source), 'zoom': 2, 'pan_x': 1, 'pan_y': .5}}]
    asyncio.run(C.generate(plans, 320, 192, 0))
    with Image.open(plans[0]['end_reference']) as result:
        assert result.size == (320, 192)
        assert result.getpixel((160, 96))[0] > 250
    plans[0]['arrival_camera']['zoom'] = float('nan')
    with pytest.raises(ValueError, match='camera non valido'):
        asyncio.run(C.generate(plans, 320, 192, 0))
