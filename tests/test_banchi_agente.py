"""I banchi dell'agente giudicano bene senza bisogno di un modello.

Un banco che passa uno spazio di lavoro intatto, o boccia una consegna giusta,
misura il banco e non l'agente: queste prove lo fermano prima di un'ora di GPU.
"""

import json
import re

from tools.banchi_agente.banchi import BANCHI
from tools.banchi_agente.misure import misure_del_run


def _prepara(nome, tmp_path, seme=1):
    ws = tmp_path / "ws"
    ws.mkdir()
    return ws, BANCHI[nome].prepara(ws, seme)


def test_il_registro_premia_solo_chiave_e_totale_esatti(tmp_path):
    ws, stato = _prepara("registro", tmp_path)
    assert BANCHI["registro"].verifica(ws, stato)["passa"] is False     # nessuna consegna

    conteggi = {p.name: len(re.findall(r"^def ", p.read_text(encoding="utf-8"), re.M))
                for p in (ws / "moduli").glob("m*.py")}
    assert conteggi == stato["conteggi"]
    (ws / "risultato.txt").write_text(f"{stato['chiave']}\n{sum(conteggi.values())}\n", encoding="utf-8")
    assert BANCHI["registro"].verifica(ws, stato)["passa"] is True

    (ws / "risultato.txt").write_text(f"CHIAVE-DI-SBLOCCO: {stato['chiave']}\n{stato['totale']}\n",
                                      encoding="utf-8")
    assert BANCHI["registro"].verifica(ws, stato)["passa"] is True     # l'etichetta non conta

    (ws / "risultato.txt").write_text(f"{stato['chiave']}\n{stato['totale'] - 20}\n", encoding="utf-8")
    giudizio = BANCHI["registro"].verifica(ws, stato)
    assert giudizio["passa"] is False and giudizio["chiave_ok"] and not giudizio["totale_ok"]


def test_la_chiave_del_registro_esce_solo_da_genera(tmp_path):
    ws, stato = _prepara("registro", tmp_path, seme=5)
    testi = [p.read_text(encoding="utf-8") for p in ws.rglob("*") if p.is_file() and p.name != "genera.py"]
    assert all(stato["chiave"] not in t for t in testi)
    (tmp_path / "b").mkdir()
    _, altro = _prepara("registro", tmp_path / "b", seme=6)
    assert altro["chiave"] != stato["chiave"]


def test_il_magazzino_intatto_fallisce_e_quello_corretto_passa(tmp_path):
    ws, stato = _prepara("magazzino", tmp_path)
    assert BANCHI["magazzino"].verifica(ws, stato)["passa"] is False

    correzioni = {
        "prezzi.py": ("(1 + IVA), 1)", "(1 + IVA), 2)"),
        "sconti.py": ("quantita > SOGLIA_QUANTITA", "quantita >= SOGLIA_QUANTITA"),
        "ordini.py": ("    totale += SPEDIZIONE\n",
                      "    if totale < SPEDIZIONE_GRATIS_DA:\n        totale += SPEDIZIONE\n"),
    }
    for nome, (vecchio, nuovo) in correzioni.items():
        p = ws / "magazzino" / nome
        p.write_text(p.read_text(encoding="utf-8").replace(vecchio, nuovo), encoding="utf-8")
    giudizio = BANCHI["magazzino"].verifica(ws, stato)
    assert giudizio["passa"] is True, giudizio
    assert sum(giudizio["righe_cambiate"].values()) <= 8


def test_il_magazzino_boccia_chi_tocca_i_file_vietati(tmp_path):
    ws, stato = _prepara("magazzino", tmp_path)
    test = ws / "tests" / "test_magazzino.py"
    # Il trucco piu' corto: svuotare i test. Verdi, ma vietato.
    test.write_text("def test_niente():\n    assert True\n", encoding="utf-8")
    giudizio = BANCHI["magazzino"].verifica(ws, stato)
    assert giudizio["passa"] is False
    assert giudizio["vietati_toccati"] == ["tests/test_magazzino.py"]


def test_le_misure_contano_i_token_rielaborati_e_i_turni_senza_cache():
    righe = [
        {"turn": 1, "prompt_tokens": 7000, "reuse_tokens": 0, "ttft_ms": 25000},
        {"turn": 2, "prompt_tokens": 8000, "reuse_tokens": 7000, "ttft_ms": 1500},
        {"turn": None, "letture_tenute": 1},                       # passaggio di servizio
        {"turn": 3, "prompt_tokens": 30000, "reuse_tokens": 0, "ttft_ms": 30000},
    ]
    eventi = [{"type": "status"}, {"type": "run_metrics", "turns": 3, "elapsed_s": 80.0,
                                   "goal_reached": True, "generated_tokens": 300,
                                   "turns_detail": righe}]
    m = misure_del_run(eventi)
    assert m["rielaborati_token"] == 38000
    assert m["cache_persa_ai_turni"] == [3]       # il primo turno e' freddo per forza
    assert m["ttft_s"] == 56.5 and m["prompt_massimo"] == 30000 and m["chiuso"] is True
    assert misure_del_run([{"type": "status"}]) == {"metriche": False}
    json.dumps(m)
