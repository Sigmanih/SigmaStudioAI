"""La lunghezza della bozza MTP segue l'accettazione vista, per ogni modello."""

import pytest

from core.engine import spec_tuning


@pytest.fixture(autouse=True)
def var_isolata(tmp_path, monkeypatch):
    monkeypatch.setattr(spec_tuning.paths, "var_dir", lambda: tmp_path)


def test_la_probabilita_per_token_inverte_il_rapporto():
    for p in (0.3, 0.6, 0.9):
        rapporto = sum(p ** i for i in range(1, 4)) / 3
        assert spec_tuning.probabilita_token(rapporto, 3) == pytest.approx(p, abs=1e-6)
    assert spec_tuning.probabilita_token(0.4, 1) == pytest.approx(0.4)


def test_senza_storico_resta_il_predefinito():
    assert spec_tuning.n_max_consigliato("m", "ik_llama", 3) == 3
    spec_tuning.registra("m", "ik_llama", 3, {"draft_n": 30, "draft_n_accepted": 29})
    assert spec_tuning.n_max_consigliato("m", "ik_llama", 3) == 3       # troppo poche bozze


def test_bozze_lunghe_se_il_modello_indovina_corte_se_sbaglia():
    for _ in range(10):
        spec_tuning.registra("bravo", "llama.cpp", 3, {"draft_n": 300, "draft_n_accepted": 270})
        spec_tuning.registra("incerto", "ik_llama", 3, {"draft_n": 300, "draft_n_accepted": 75})
    assert spec_tuning.n_max_consigliato("bravo", "llama.cpp", 3) > 3
    assert spec_tuning.n_max_consigliato("incerto", "ik_llama", 3) < 3


def test_lo_storico_e_separato_per_modello_e_runtime():
    for _ in range(5):
        spec_tuning.registra("m", "ik_llama", 3, {"draft_n": 300, "draft_n_accepted": 60})
    assert spec_tuning.stato("m", "llama.cpp") is None
    assert spec_tuning.stato("m", "ik_llama")["3"]["bozze"] == 1500


def test_il_tetto_dimezza_lo_storico_vecchio():
    for _ in range(80):
        spec_tuning.registra("m", "ik_llama", 2, {"draft_n": 400, "draft_n_accepted": 200})
    voce = spec_tuning.stato("m", "ik_llama")["2"]
    assert voce["bozze"] <= spec_tuning.TETTO_BOZZE
    assert voce["accettate"] / voce["bozze"] == pytest.approx(0.5, abs=0.01)


def test_dati_assurdi_non_rompono_niente():
    spec_tuning.registra("m", "ik_llama", 3, {"draft_n": "x"})
    spec_tuning.registra("m", "ik_llama", 0, {"draft_n": 10, "draft_n_accepted": 5})
    spec_tuning.registra("", "ik_llama", 3, {"draft_n": 10, "draft_n_accepted": 5})
    assert spec_tuning.stato("m", "ik_llama") is None


def _profondita(*righe):
    return [{"depth": i + 1, "draft_n": b, "draft_n_accepted": a} for i, (b, a) in enumerate(righe)]


def test_le_profondita_tolgono_i_passi_dello_stadio_suffix():
    """Su sigma con suffix+mtp (5/12/2026): 30 passi su 40 erano del suffix, oltre la profondita' 3."""
    tempi = {"draft_n": 389, "draft_n_accepted": 356,
             "draft_by_depth": _profondita((40, 37), (40, 36), (39, 34), (30, 28), (30, 28))}
    spec_tuning.registra("m", "ik_llama", 3, tempi)
    voce = spec_tuning.stato("m", "ik_llama")["3"]
    assert voce["profondita"] == [[10, 9], [10, 8], [9, 6]]
    assert voce["bozze"] == 29 and voce["accettate"] == 23


def test_la_curva_misurata_decide_la_lunghezza():
    """Accettazione che crolla oltre la prima profondita': conviene una bozza corta."""
    for _ in range(20):
        spec_tuning.registra("corta", "ik_llama", 3, {
            "draft_n": 300, "draft_n_accepted": 120,
            "draft_by_depth": _profondita((100, 80), (100, 10), (100, 2))})
        spec_tuning.registra("lunga", "ik_llama", 3, {
            "draft_n": 300, "draft_n_accepted": 270,
            "draft_by_depth": _profondita((100, 95), (100, 90), (100, 85))})
    assert spec_tuning.n_max_consigliato("corta", "ik_llama", 3) == 1
    assert spec_tuning.n_max_consigliato("lunga", "ik_llama", 3) == 4


def test_la_curva_di_sigma_sceglie_la_bozza_3():
    """La curva vista nella chat dello Studio il 5/12: il banco dava 3 come la migliore."""
    for _ in range(5):
        spec_tuning.registra("sigma", "ik_llama", 3, {
            "draft_n": 300, "draft_n_accepted": 178,
            "draft_by_depth": _profondita((100, 85), (100, 54), (100, 39))})
    assert spec_tuning.n_max_consigliato("sigma", "ik_llama", 3) == 3
