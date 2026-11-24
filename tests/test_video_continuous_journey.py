"""La ripresa continua non deve introdurre tagli o utilizzare raccordi scaduti."""
import pytest

from core.modules.sigma_creative_lab.video import journey
from core.modules.sigma_creative_lab.video import production as p
from core.modules.sigma_creative_lab.video.manual_review import fingerprint


@pytest.fixture
def chain(tmp_path, monkeypatch):
    monkeypatch.setattr(p.paths, 'works_dir', lambda: tmp_path)
    monkeypatch.setattr(p.paths, 'workspace_dir', lambda: tmp_path)
    from PIL import Image
    store = p.ProductionStore(tmp_path / 'productions')
    shots = []
    for i in range(7):
        clip, frame = tmp_path / f'{i}.mp4', tmp_path / f'{i}.png'
        clip.write_bytes(f'clip-{i}'.encode())
        Image.new('RGB', (320, 192), (i*20, 0, 0)).save(frame)
        shots.append(p.new_shot('Slow forward travel through space.', 10,
                              'cut' if i == 0 else 'continue', status='done',
                              clip_path=str(clip), last_frame=str(frame), end_reference=str(frame)))
    prod = store.create('Viaggio continuo', settings={'video_model': 'ltx25',
                        'continuous_journey': True, 'pov': True, 'max_chain': 4}, shots=shots)
    for i, shot in enumerate(prod['shots'][1:], 1):
        shot.update(continued=True, continuation_source=journey.binding(prod['shots'][i-1]),
                    continuity_check={'status': 'pass', 'clip_sha256': fingerprint(shot['clip_path'])},
                    journey_quality={'status': 'pass', 'version': 3, 'motion': {'ok': True}, 'clip_sha256': fingerprint(shot['clip_path']),
                                     'arrival': journey.arrival(shot)})
    return prod, p.ProductionRunner(store, prod['id'])


def test_continua_oltre_il_limite_legacy(chain):
    prod, runner = chain
    request = runner.build_request(prod, 6)
    assert request['continued'] and request['init_image'] == prod['shots'][5]['last_frame']
    assert request['guide_strength'] == 1.0
    assert request['continuation_source'] == journey.binding(prod['shots'][5])
    prod['settings']['continuous_journey'] = False
    assert not runner.build_request(prod, 6)['continued']


@pytest.mark.parametrize('state', ['failed', 'pending', 'skipped'])
def test_mai_un_taglio_dopo_un_predecessore_non_valido(chain, state):
    prod, runner = chain
    prod['shots'][5]['status'] = state
    prod['shots'][6]['status'] = 'pending'
    assert not runner._ready(prod, 6)
    with pytest.raises(ValueError, match='precedente valida'):
        runner.build_request(prod, 6)


def test_avanza_dopo_controlli_ma_montaggio_attende_revisione(chain):
    prod, runner = chain
    prev = prod['shots'][5]
    prev.update(status='review_required', judge={'ok': True}, qa_issues=[],
                visual_integrity={'status': 'pass', 'version': 1, 'sha256': fingerprint(prev['clip_path'])})
    assert journey.ready(prod, prev)
    assert runner.build_request(prod, 6)['continued']
    with pytest.raises(ValueError, match='revisiona'):
        journey.require(prod)
    prev['judge']['error'] = 'illeggibile'
    assert not journey.ready(prod, prev)
    prev['judge'].pop('error')
    prev['continuity_check']['status'] = 'fail'
    assert not journey.ready(prod, prev)


def test_sorgente_modificata_invalida_i_figli(chain):
    prod, _ = chain
    journey.require(prod)
    from pathlib import Path
    Path(prod['shots'][0]['last_frame']).write_bytes(b'changed')
    with pytest.raises(ValueError, match='sorgente cambiata'):
        journey.require(prod)


def test_rifiuta_tagli_e_modello_non_supportato(chain):
    prod, _ = chain
    prod['shots'][3]['transition'] = 'cut'
    with pytest.raises(ValueError, match='proseguire'):
        journey.validate_plan(prod)
    prod['shots'][3]['transition'] = 'continue'
    prod['settings']['video_model'] = 'h3'
    with pytest.raises(ValueError, match='LTX'):
        journey.validate_plan(prod)


def test_manca_arrivo_pulito_blocca_la_generazione(chain):
    prod, runner = chain
    shot = prod['shots'][6]
    shot['status'] = 'pending'
    shot.pop('end_reference')
    with pytest.raises(ValueError, match='riferimento finale pulito'):
        runner.build_request(prod, 6)
    with pytest.raises(ValueError, match='riferimento finale pulito'):
        journey.validate_plan(prod)


def test_guide_intermedie_tracciate_e_non_riutilizzate_dopo_modifica(chain):
    prod, runner = chain
    shot = prod['shots'][6]
    shot['temporal_guides'] = [{'image': prod['shots'][1]['end_reference'], 'frame_idx': 57}]
    request = runner.build_request(prod, 6)
    shot.update(frames=request['frames'], temporal_guide_sources=request['temporal_guides'])
    assert request['temporal_guides'][0]['sha256']
    assert journey.quality_valid(shot)
    from PIL import Image
    Image.new('RGB', (320, 192), 'blue').save(shot['temporal_guides'][0]['image'])
    assert not journey.quality_valid(shot)


def test_mix_esterno_non_nasconde_difetti_visivi(chain, monkeypatch, tmp_path):
    import asyncio
    from core.modules.sigma_creative_lab.video import postprocess
    prod, runner = chain
    music = tmp_path/'music.wav'
    music.write_bytes(b'external soundtrack')
    prod.update(soundtrack={'enabled': True, 'external_mix': True}, soundtrack_path=str(music))
    shot = prod['shots'][0]
    shot['attempts'] = 1
    monkeypatch.setattr(postprocess, 'quality_check', lambda *a: ['audio muto'])
    assert asyncio.run(runner._technical_check(prod, 0))
    assert shot['technical_diagnostics'] == ['audio muto'] and not shot['qa_issues']
    monkeypatch.setattr(postprocess, 'quality_check', lambda *a: ['audio muto', 'immagine congelata'])
    assert not asyncio.run(runner._technical_check(prod, 0))
    assert shot['qa_issues'] == ['immagine congelata']


def test_riferimento_modificato_o_artefatti_bloccano_la_catena(chain):
    prod, _ = chain
    shot = prod['shots'][5]
    shot.update(status='review_required', judge={'ok': True}, qa_issues=[],
                visual_integrity={'status': 'pass', 'version': 1, 'sha256': fingerprint(shot['clip_path'])})
    assert journey.ready(prod, shot)
    shot['journey_quality']['status'] = 'fail'
    assert not journey.ready(prod, shot)
    shot['journey_quality']['status'] = 'pass'
    from pathlib import Path
    Path(shot['end_reference']).write_bytes(b'new target')
    assert not journey.ready(prod, shot)


def test_clip_scomparsa_non_e_pronta(chain):
    prod, _ = chain
    shot = prod['shots'][5]
    shot['status'] = 'review_required'
    from pathlib import Path
    Path(shot['clip_path']).unlink()
    assert not journey.ready(prod, shot)


def test_deriva_non_promuove_risposte_ambigue_o_con_problemi():
    import json
    clean = {'polygonal_patches': False, 'warped_frame': False, 'smeared_objects': False,
             'uncertain': False, 'observations': 'Crisp stars, no digital artifacts.', 'issues': []}
    assert journey.parse_quality(json.dumps({**clean, 'status': 'fail'}))['status'] == 'pass'
    assert journey.parse_quality(json.dumps({**clean, 'warped_frame': True}))['status'] == 'fail'
    assert journey.parse_quality(json.dumps({**clean, 'uncertain': True}))['status'] == 'uncertain'
    assert journey.parse_quality(json.dumps({**clean, 'issues': ['colored patches']}))['status'] == 'fail'
    with pytest.raises(ValueError):
        journey.parse_quality(json.dumps({**clean, 'uncertain': 'false'}))


def test_agente_puo_impostare_riferimento_pulito(chain, monkeypatch):
    from core.modules.sigma_creative_lab.video import tools
    prod, runner = chain
    monkeypatch.setattr(p, 'manager', p.ProductionManager(runner.store))
    runner.store.save(prod)
    result = tools.video_prod_update_shot(prod['id'], 6, end_reference=prod['shots'][4]['end_reference'])
    assert result['success'] and result['requeued']
    assert runner.store.get(prod['id'])['shots'][6]['end_reference'] == prod['shots'][4]['end_reference']
    invalid = tools.video_prod_update_shot(prod['id'], 6, end_reference='https://example.com/remote.png')
    assert not invalid['success']


def test_deriva_blocca_chiusura_clip_prima_della_revisione(chain, monkeypatch):
    import asyncio
    prod, runner = chain
    prod['shots'][0].update(status='reviewing', attempts=1)
    monkeypatch.setattr(journey, 'inspect_quality', lambda *a: {'status': 'fail', 'issues': ['geometric patches']})
    asyncio.run(runner._finish(prod, 0, {'label': 'test'}))
    assert prod['shots'][0]['status'] == 'pending'
    assert 'Deriva visiva' in prod['shots'][0]['error']


def test_viaggio_valuta_moto_relativo_e_blocca_stacchi():
    result = {'status': 'pass', 'relative_motion': True, 'abrupt_motion': False,
              'observer_visible': False, 'scene_matches': True,
              'observations': 'The comet grows slowly against fixed distant stars.', 'issues': []}
    assert journey.motion_verdict(result)['ok']
    assert not journey.motion_verdict({**result, 'relative_motion': False})['ok']
    assert not journey.motion_verdict({**result, 'abrupt_motion': True})['ok']
    assert not journey.motion_verdict({**result, 'observer_visible': True})['ok']
    assert not journey.motion_verdict({**result, 'scene_matches': False})['ok']
    with pytest.raises(ValueError):
        journey.motion_verdict({'status': 'pass'})


def test_revisione_del_viaggio_usa_controlli_specifici(chain, monkeypatch):
    import asyncio
    prod, runner = chain
    calls = []

    async def finish(*args):
        calls.append(args[1])

    async def generic(*args):
        raise AssertionError('Il giudice generico non deve sostituire quello del viaggio')

    monkeypatch.setattr(runner, '_finish', finish)
    monkeypatch.setattr(p, 'judge_clip', generic)
    asyncio.run(runner._review(prod, 0, {'label': 'test'}))
    assert calls == [0]


def test_misura_il_raccordo_sul_video_reale(tmp_path):
    clip = tmp_path / 'blue.mp4'
    p._run([p.ffmpeg_bin(), '-v', 'error', '-y', '-f', 'lavfi', '-i',
            'color=blue:s=320x192:r=24:d=1', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(clip)])
    frame = p.extract_last_frame(clip)
    prev = {'id': 'previous', 'clip_path': str(clip), 'last_frame': str(frame)}
    shot = {'clip_path': str(clip), 'continuation_source': journey.binding(prev)}
    assert journey.inspect(prev, shot)['status'] == 'pass'
    assert journey.inspect(prev, shot, frame_index=1)['status'] == 'pass'
    p._run([p.ffmpeg_bin(), '-v', 'error', '-y', '-f', 'lavfi', '-i',
            'color=red:s=320x192', '-frames:v', '1', '-update', '1', str(frame)])
    shot['continuation_source'] = journey.binding(prev)
    assert journey.inspect(prev, shot)['status'] == 'fail'


def test_arrivo_confronta_struttura_senza_bloccare_microtexture(tmp_path):
    import random
    from PIL import Image, ImageDraw
    reference, generated = [Image.new('RGB', (320, 192), '#101018') for _ in range(2)]
    points = random.Random(31)
    a, b = ImageDraw.Draw(reference), ImageDraw.Draw(generated)
    for _ in range(1600):
        x, y = points.randrange(320), points.randrange(192)
        a.point((x, y), fill='#dddddd')
        b.point((min(x+1,319), y), fill='#dddddd')
    for draw in (a, b):
        draw.ellipse((120,60,200,140), fill='#b03020')
    source, candidate = tmp_path/'source.png', tmp_path/'candidate.png'
    reference.save(source); generated.save(candidate)
    prev = {'id': 'reference', 'clip_path': str(candidate), 'last_frame': str(source)}
    shot = {'clip_path': str(candidate), 'continuation_source': journey.binding(prev)}
    fine = journey.inspect(prev, shot)
    structural = journey.inspect(prev, shot, min_ssim=.90, comparison_width=64)
    assert structural['ssim'] > fine['ssim']
    assert structural['status'] == 'pass'


def test_raccordo_verifica_primo_fotogramma_realmente_montato(tmp_path):
    clip = tmp_path/'jump.mp4'
    p._run([p.ffmpeg_bin(), '-v', 'error', '-y', '-f', 'lavfi', '-i', 'color=blue:s=320x192:r=24:d=1',
            '-f', 'lavfi', '-i', 'color=red:s=320x192:r=24:d=1', '-filter_complex',
            '[0:v]trim=end_frame=1,setpts=PTS-STARTPTS[a];[1:v]trim=end_frame=23,setpts=PTS-STARTPTS[b];[a][b]concat=n=2:v=1:a=0[v]',
            '-map', '[v]', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(clip)])
    source = tmp_path/'reference.png'
    p._run([p.ffmpeg_bin(), '-v', 'error', '-y', '-i', str(clip), '-frames:v', '1', '-update', '1', str(source)])
    prev = {'id': 'previous', 'clip_path': str(clip), 'last_frame': str(source)}
    shot = {'clip_path': str(clip), 'continuation_source': journey.binding(prev)}
    assert journey.inspect(prev, shot)['status'] == 'pass'
    assert journey.inspect(prev, shot, frame_index=1)['status'] == 'fail'
    assert journey.inspect_seam(prev, shot)['status'] == 'fail'


def test_raccordo_accetta_movimento_coerente_ma_non_abbassa_la_guida(tmp_path):
    import random
    from PIL import Image
    image = Image.new('RGB', (1344, 704), '#101018')
    noise = random.Random(7)
    for x in range(100, 650):
        for y in range(120, 540):
            v = noise.randrange(30, 160)
            image.putpixel((x, y), (v, v, v))
    source = tmp_path/'texture.png';image.save(source)
    clip = tmp_path/'moving.mp4'
    p._run([p.ffmpeg_bin(), '-v', 'error', '-y', '-loop', '1', '-framerate', '24', '-i', str(source),
            '-vf', 'crop=1280:704:min(n*2\\,64):0', '-frames:v', '24',
            '-c:v', 'libx264', '-crf', '16', '-pix_fmt', 'yuv420p', str(clip)])
    frame = tmp_path/'first.png'
    p._run([p.ffmpeg_bin(), '-v', 'error', '-y', '-i', str(clip), '-frames:v', '1', '-update', '1', str(frame)])
    prev = {'id': 'previous', 'clip_path': str(clip), 'last_frame': str(frame)}
    shot = {'clip_path': str(clip), 'continuation_source': journey.binding(prev)}
    result = journey.inspect_seam(prev, shot)
    assert result['anchor_ssim'] >= .92
    assert result['status'] == 'pass'
    assert result['motion_adjusted']
    assert .80 <= result['threshold'] < .92
    wrong = tmp_path/'wrong.png';Image.new('RGB', (1280,704), 'red').save(wrong)
    prev['last_frame'] = str(wrong)
    shot['continuation_source'] = journey.binding(prev)
    assert journey.inspect_seam(prev, shot)['status'] == 'fail'


def test_copia_della_guida_non_nasconde_un_reset_delle_texture(tmp_path):
    import random
    from PIL import Image
    files = []
    for seed in (12, 23):
        image = Image.new('RGB', (1280, 704), '#101018')
        noise = random.Random(seed)
        for x in range(100, 650):
            for y in range(120, 540):
                v = noise.randrange(30,160);image.putpixel((x,y),(v,v,v))
        file = tmp_path/f'texture_{seed}.png';image.save(file);files.append(file)
    clip = tmp_path/'texture_reset.mp4'
    p._run([p.ffmpeg_bin(), '-v', 'error', '-y', '-loop', '1', '-framerate', '24', '-i', str(files[0]),
            '-loop', '1', '-framerate', '24', '-i', str(files[1]), '-filter_complex',
            '[0:v]trim=end_frame=1,setpts=PTS-STARTPTS[a];[1:v]trim=end_frame=23,setpts=PTS-STARTPTS[b];[a][b]concat=n=2:v=1:a=0[v]',
            '-map', '[v]', '-c:v', 'libx264', '-crf', '16', '-pix_fmt', 'yuv420p', str(clip)])
    first = tmp_path/'first.png'
    p._run([p.ffmpeg_bin(), '-v', 'error', '-y', '-i', str(clip), '-frames:v', '1', '-update', '1', str(first)])
    prev = {'id': 'previous', 'clip_path': str(clip), 'last_frame': str(first)}
    shot = {'clip_path': str(clip), 'continuation_source': journey.binding(prev)}
    result = journey.inspect_seam(prev, shot)
    assert result['anchor_ssim'] > .92
    assert result['status'] == 'fail'
