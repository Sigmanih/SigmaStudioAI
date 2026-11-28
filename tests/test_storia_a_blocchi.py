"""La storia si taglia a blocchi e senza buchi, e la parte esclusa diventa un riassunto.

Togliere ogni volta il minimo spostava l'inizio del prompt a ogni turno: con la
finestra piena llama-server rileggeva l'intera storia a ogni risposta.
"""
import random

import pytest

from core.chat import riassunto as R
from core.chat.history import punto_di_taglio, trim_history
from core.harness.compaction import compact_history_with_memory

pytestmark = pytest.mark.chat


def _taglio_minimo(costi, budget):
    somma = 0
    for i in range(len(costi) - 1, -1, -1):
        somma += costi[i]
        if somma > budget:
            return i + 1
    return 0


def test_il_taglio_resta_fermo_per_molti_turni():
    casuale = random.Random(1)
    costi, tagli, minimi = [], [], []
    for _ in range(200):
        costi.append(casuale.randint(50, 1500))
        tagli.append(punto_di_taglio(costi, 30000))
        minimi.append(_taglio_minimo(costi, 30000))
    cambi = sum(a != b for a, b in zip(tagli, tagli[1:]))
    cambi_minimi = sum(a != b for a, b in zip(minimi, minimi[1:]))
    assert cambi * 5 < cambi_minimi
    for taglio, n in zip(tagli, range(1, 201)):
        assert sum(costi[taglio:n]) <= 30000


def test_la_coda_tenuta_e_contigua():
    """Un messaggio recente lungo non si salta per tenerne uno vecchio corto."""
    messaggi = [{"role": "user", "content": "corto"}, {"role": "assistant", "content": "x" * 9000},
                {"role": "user", "content": "domanda"}, {"role": "assistant", "content": "risposta"}]
    tenuti, rapporto = trim_history(messaggi, budget_tokens=400)
    assert tenuti == messaggi[rapporto["cut"]:]
    assert messaggi[0] not in tenuti


def test_l_ultimo_scambio_resta_sempre():
    tenuti, _ = trim_history([{"role": "user", "content": "y" * 50000}] * 4, budget_tokens=10)
    assert len(tenuti) == 2


def test_il_riassunto_integra_il_precedente(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "_cartella", lambda: tmp_path)
    conv = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"messaggio {i}"} for i in range(8)]
    richieste = []

    def finto(richiesta):
        richieste.append(richiesta)
        return f"riassunto {len(richieste)}"

    assert R.scrivi_riassunto(conv[:4], finto) == "riassunto 1"
    assert R.scrivi_riassunto(conv[:8], finto) == "riassunto 2"
    # Il secondo legge il primo e solo i quattro messaggi nuovi.
    assert "Riassunto precedente:\nriassunto 1" in richieste[1]
    assert "messaggio 1" not in richieste[1] and "messaggio 5" in richieste[1]
    # Gia' scritto: non si rigenera.
    assert R.scrivi_riassunto(conv[:8], finto) == "riassunto 2" and len(richieste) == 2


def test_il_riassunto_in_background_si_scrive_una_volta(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "_cartella", lambda: tmp_path)
    conv = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    filo = R.prepara_in_background(conv, lambda r: "fatto")
    filo.join(timeout=10)
    assert R.riassunto_pronto(conv) == "fatto"
    assert R.prepara_in_background(conv, lambda r: "di nuovo") is None


def test_l_agente_sfratta_a_blocchi_e_riassume_una_volta():
    messaggi = [{"role": "system", "content": "s"}, {"role": "user", "content": "obiettivo"}]
    messaggi += [{"role": "user" if i % 2 else "assistant", "content": "x" * 1000} for i in range(40)]
    chiamate = []

    def sintesi(**kwargs):
        chiamate.append(kwargs)
        yield {"token": "sintesi"}

    class Ledger:
        def __getattr__(self, nome):
            return lambda *a, **k: None

    uscita = compact_history_with_memory(messaggi, Ledger(), max_history_chars=20000,
                                         max_recent_turns=24, stream_generator_fn=sintesi)
    assert sum(len(m["content"]) for m in uscita[2:]) <= 12000
    assert len(chiamate) == 1
    # Il turno dopo, con un messaggio in piu', non si sfratta niente e non si riassume.
    di_nuovo = compact_history_with_memory(uscita + [{"role": "user", "content": "y" * 1000}], Ledger(),
                                           max_history_chars=20000, max_recent_turns=24,
                                           stream_generator_fn=sintesi)
    assert di_nuovo[:len(uscita)] == uscita and len(chiamate) == 1
