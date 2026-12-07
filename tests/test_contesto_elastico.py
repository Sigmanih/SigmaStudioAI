"""Contesto elastico: il server parte piccolo, cresce quando una richiesta non entra e torna
piccolo solo dopo un lungo riposo. La finestra dichiarata ai chiamanti e' quella raggiungibile."""
import time

import pytest

from core.engine.backends import llamaserver_backend as lb
from core.engine.backends.llamaserver_backend import LlamaServerBackend

pytestmark = pytest.mark.motore


def _backend(slot_ctx=16384, mtp=3, suffix=12, potenziale=131072):
    be = LlamaServerBackend()
    be._settings = {"slot_ctx": slot_ctx, "n_ctx": slot_ctx,
                    "mtp_draft_tokens": mtp, "suffix_draft_tokens": suffix}
    be._elastico = {"potenziale": potenziale, "iniziale": 16384, "mtp": 3, "suffix": 12,
                    "facts": None, "hardware": {}, "options": {}}
    chiamate = []
    be._conta_token = lambda testo: None
    be._cambia_contesto = lambda serve, motivo: chiamate.append((serve, motivo)) or True
    return be, chiamate


def test_una_richiesta_che_entra_non_riavvia_niente():
    be, chiamate = _backend()
    be._adatta_contesto("x" * int(4000 * lb._CARATTERI_PER_TOKEN_STIMA), 0, 2048)
    assert chiamate == []


def test_una_richiesta_lunga_fa_crescere():
    be, chiamate = _backend()
    be._adatta_contesto("x" * int(20000 * lb._CARATTERI_PER_TOKEN_STIMA), 0, 32768)
    assert chiamate == [(20000 + lb._RISERVA_RISPOSTA_ELASTICA, "crescita")]


def test_oltre_il_potenziale_non_si_cresce_piu():
    be, chiamate = _backend(slot_ctx=131072, mtp=0, suffix=0)
    be._adatta_contesto("x" * int(200000 * lb._CARATTERI_PER_TOKEN_STIMA), 0, 2048)
    assert chiamate == []


def test_una_domanda_breve_durante_il_lavoro_lungo_non_torna_indietro():
    """Riavvio e rilettura di 50k token per una domanda di passaggio: no."""
    be, chiamate = _backend(slot_ctx=65536, mtp=3, suffix=0)
    be._adatta_contesto("x" * int(50000 * lb._CARATTERI_PER_TOKEN_STIMA), 0, 4096)
    be._adatta_contesto("x" * int(1000 * lb._CARATTERI_PER_TOKEN_STIMA), 0, 1024)
    assert chiamate == []


def test_dopo_un_lungo_riposo_torna_alle_bozze_piene():
    be, chiamate = _backend(slot_ctx=131072, mtp=0, suffix=0)
    be._ultimo_lungo = time.monotonic() - lb._RITORNO_DOPO_S - 1
    be._adatta_contesto("x" * int(1000 * lb._CARATTERI_PER_TOKEN_STIMA), 0, 1024)
    assert chiamate == [(16384, "ritorno")]


def test_senza_elastico_niente_cambia():
    be, chiamate = _backend()
    be._elastico = None
    be._adatta_contesto("x" * int(100000 * lb._CARATTERI_PER_TOKEN_STIMA), 0, 2048)
    assert chiamate == []


def test_la_stima_conta_anche_gli_schemi_dei_tool():
    senza = LlamaServerBackend._token_stimati("", "", [{"role": "user", "content": "x" * 3200}], None)
    con = LlamaServerBackend._token_stimati("", "", [{"role": "user", "content": "x" * 3200}],
                                            [{"name": "t", "parameters": {"d": "y" * 3200}}])
    assert senza >= 1000 and con >= senza + 1000


def test_il_potenziale_e_il_gradino_piu_grande_tutto_sulla_scheda():
    from tests.test_contesto_automatico import _gpu, _sigma
    potenziale = LlamaServerBackend._contesto_potenziale(_sigma(), _gpu(15.1), {})
    assert potenziale > lb._CONTESTO_INIZIALE * 2
    assert LlamaServerBackend._contesto_potenziale(
        _sigma(), {"accelerators": [], "ram": {"total_gb": 8, "available_gb": 6}}, {}) == 0


def test_la_finestra_dichiarata_e_quella_raggiungibile():
    from core.engine.unified_runtime import sigma_engine

    class Finto:
        def telemetry(self):
            return {"n_ctx": 16384, "n_ctx_potenziale": 131072}

    prima = sigma_engine.active_backend_instance
    try:
        sigma_engine.active_backend_instance = Finto()
        assert sigma_engine.context_window() == 131072
    finally:
        sigma_engine.active_backend_instance = prima


def test_vicino_al_limite_conta_i_token_veri():
    """Sul codice fitto la stima a caratteri era meta' del vero: due riavvii invece di uno."""
    be, chiamate = _backend()
    be._conta_token = lambda testo: 30000
    be._adatta_contesto("x" * 40000, 1, 2048)
    assert chiamate == [(30000 + 8 + 2048, "crescita")]


def test_il_margine_non_si_paga_con_le_bozze():
    """sigma: 63k richiesti, col margine 98k senza MTP; 64k basta e lo tiene."""
    import dataclasses
    from tests.test_contesto_automatico import _gpu, _sigma
    facts = dataclasses.replace(_sigma(), runtime_richiesto="ik_llama")
    hw = _gpu(15.1)
    el = {"potenziale": 131072, "mtp": 3, "facts": facts, "options": {}}
    gp = lb.gguf_planner
    massimo_con_mtp = max(g for g in (32768, 40960, 49152, 57344, 65536)
                          if gp._plan_settings(facts, hw, g, bozze_mtp=3)["n_ctx"] >= g)
    serve = massimo_con_mtp - 1000
    assert LlamaServerBackend._gradino_per(serve, el, hw) == massimo_con_mtp
    assert LlamaServerBackend._gradino_per(serve, dict(el, mtp=0), hw) > massimo_con_mtp


def _piano_finto(in_ram, auto=32768):
    """Un pianificatore che mette in RAM una quantita' data dal contesto, sempre a -ngl -1."""
    def piano(facts, hardware, contesto, target_hardware=None, bozze_mtp=None, bozze_suffisso=0):
        contesto = int(contesto or 0) or auto
        return dict(in_ram(contesto), n_ctx=contesto, n_gpu_layers=-1)
    return piano


def test_la_ram_si_misura_nell_unita_del_piano():
    assert lb._in_ram({"n_cpu_moe": 21, "experts_on_host_gb": 9.5, "ffn_layers_on_host": None}) == 9.5
    assert lb._in_ram({"ffn_layers_on_host": 28}) == 28
    assert lb._in_ram({"n_gpu_layers": -1}) == 0


def test_un_moe_cresce_finche_gli_esperti_in_ram_crescono_di_un_quarto(monkeypatch):
    """Ornith: a 16k 9,5 GB di esperti in RAM; il potenziale si ferma prima del 25% in piu'."""
    from tests.test_contesto_automatico import _gpu, _sigma
    monkeypatch.setattr(lb.gguf_planner, "_plan_settings", _piano_finto(
        lambda c: {"n_cpu_moe": 20, "experts_on_host_gb": 8.0 + c / 65536}))
    # 16k: 8,25 GB, tetto 10,31: 131072 (10,0) entra, 196608 (11,0) no.
    assert LlamaServerBackend._contesto_potenziale(_sigma(), _gpu(15.1), {}) == 131072


def test_il_potenziale_non_scende_sotto_il_contesto_di_sempre(monkeypatch):
    """Devstral: FFN in RAM gia' a 16k; la regola del quarto da sola lo fermava sotto i 32k."""
    from tests.test_contesto_automatico import _gpu, _sigma
    monkeypatch.setattr(lb.gguf_planner, "_plan_settings", _piano_finto(
        lambda c: {"ffn_layers_on_host": 10 + c // 8192}, auto=65536))
    # 16k: 12 layer, tetto 15: la regola da' 40960; senza elastico erano 65536.
    assert LlamaServerBackend._contesto_potenziale(_sigma(), _gpu(15.1), {}) == 65536


def test_torna_piccolo_anche_quando_ha_spostato_esperti_in_ram():
    """Un MoE senza bozze non perde MTP crescendo, ma legge piu' esperti dalla RAM."""
    be, chiamate = _backend(slot_ctx=65536, mtp=0, suffix=0)
    be._elastico.update(mtp=0, suffix=0, in_ram=9.5)
    be._settings.update(n_cpu_moe=26, experts_on_host_gb=11.8)
    be._ultimo_lungo = time.monotonic() - lb._RITORNO_DOPO_S - 1
    be._adatta_contesto("x" * int(1000 * lb._CARATTERI_PER_TOKEN_STIMA), 0, 1024)
    assert chiamate == [(16384, "ritorno")]
    chiamate.clear()
    be._settings.update(experts_on_host_gb=9.5)
    be._adatta_contesto("x" * int(1000 * lb._CARATTERI_PER_TOKEN_STIMA), 0, 1024)
    assert chiamate == []


def test_il_margine_non_si_paga_con_la_ram(monkeypatch):
    """Se il gradino col margine legge molto di piu' dalla RAM, basta quello che entra."""
    from tests.test_contesto_automatico import _sigma
    monkeypatch.setattr(lb.gguf_planner, "_plan_settings", _piano_finto(
        lambda c: {"n_cpu_moe": 20, "experts_on_host_gb": 8.0 + c / 16384}))
    el = {"potenziale": 131072, "mtp": 0, "facts": _sigma(), "options": {}}
    # 50k: col margine 65536 (12 GB), 57344 basta (11,5): meno del 5% in meno, si tiene il margine.
    assert LlamaServerBackend._gradino_per(50000, el, {}) == 65536
    monkeypatch.setattr(lb.gguf_planner, "_plan_settings", _piano_finto(
        lambda c: {"n_cpu_moe": 20, "experts_on_host_gb": c / 8192}))
    # Qui 57344 legge 7 GB contro 8: si rinuncia al margine.
    assert LlamaServerBackend._gradino_per(50000, el, {}) == 57344
