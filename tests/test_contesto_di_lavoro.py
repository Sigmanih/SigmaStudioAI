"""Contesto di lavoro piccolo, finestra grande: cio' che esce resta richiamabile.

La velocita' di generazione dipende da quanti token stanno nel contesto, non dalla
finestra allocata: la storia si tiene stretta, il resto va in archivio nel ledger e
la cache dei prompt di ik tiene in RAM i task lasciati.
"""
import pytest

from core.chat.history import CONTESTO_DI_LAVORO_TOKEN, history_budget
from core.harness.compaction import SEGNO_ARCHIVIO, budget_di_lavoro, compact_history_with_memory
from core.harness.ledger import MAX_RICHIAMO_CARATTERI, DevSessionLedger
from core.harness.policy import ToolPolicy
from core.harness.roles import ROLE_CODER, ROLE_TESTER
from core.harness.tool_schema import schemas_for

pytestmark = pytest.mark.harness


def test_l_archivio_ridà_il_testo_intero_e_non_duplica():
    led = DevSessionLedger(goal="x")
    a = led.archivia("tool", "uscita del comando\nriga utile 42", motivo="prova")
    assert a == "A1" and led.archivia("tool", "uscita del comando\nriga utile 42") == "A1"
    assert "riga utile 42" in led.richiama("a1")
    assert "A1" in led.richiama(query="UTILE 42")
    assert "Nessun pezzo" in led.richiama(query="assente")


def test_la_ricerca_mette_prima_il_pezzo_con_piu_parole():
    led = DevSessionLedger(goal="x")
    led.archivia("tool", "[0351] CHIAVE-DI-SBLOCCO: SB-1234\n" + "rumore\n" * 50)
    led.archivia("tool", "def calcolo(): la chiave del dizionario")
    trovato = led.richiama(query="genera.py output chiave sblocco")
    assert trovato.index("A1") < trovato.index("A2")
    assert "SB-1234" in trovato and "2/4 parole" in trovato


def test_dentro_un_pezzo_lungo_si_cerca_la_riga():
    led = DevSessionLedger(goal="x")
    registro = "\n".join(f"[{i:04d}] sensore={i}" for i in range(700))
    ident = led.archivia("tool", registro.replace("[0351] sensore=351", "[0351] CHIAVE-DI-SBLOCCO: SB-9"))
    trovato = led.richiama(ident, query="chiave sblocco")
    assert "SB-9" in trovato and "riga 352" in trovato
    assert "Nessuna riga" in led.richiama(ident, query="assente")


def test_un_blocco_richiamato_entra_intero_nell_osservazione():
    from core.harness.loop import observation_budget
    assert observation_budget("richiama_contesto", 98304) > MAX_RICHIAMO_CARATTERI + 200


def test_un_testo_lungo_si_richiama_a_pezzi():
    led = DevSessionLedger(goal="x")
    ident = led.archivia("tool", "x" * (MAX_RICHIAMO_CARATTERI + 500))
    primo = led.richiama(ident)
    assert f"inizio={MAX_RICHIAMO_CARATTERI}" in primo
    assert "continua" not in led.richiama(ident, inizio=MAX_RICHIAMO_CARATTERI)


def test_l_archivio_sopravvive_al_ripristino_della_sessione():
    led = DevSessionLedger(goal="x")
    led.archivia("assistant", "decisione presa al turno 3")
    ripreso = DevSessionLedger.restore(led.serialize())
    assert "turno 3" in ripreso.richiama("A1")
    assert ripreso.archivia("user", "nuovo") == "A2"


def _storia(n, lunghezza):
    righe = "\n".join(f"riga {i} dell'output" for i in range(lunghezza))
    msgs = [{"role": "system", "content": "sistema"}, {"role": "user", "content": "obiettivo"}]
    for t in range(n):
        msgs += [{"role": "assistant", "content": f"turno {t}"}, {"role": "user", "content": righe}]
    return msgs


def test_l_osservazione_compressa_porta_il_segno_dell_archivio():
    led = DevSessionLedger(goal="x")
    msgs = _storia(2, 400)
    fuori = compact_history_with_memory(msgs, led, max_history_chars=12000, current_turn=5)
    compresse = [m for m in fuori if SEGNO_ARCHIVIO in m.get("content", "")]
    assert compresse
    ident = compresse[0]["content"].rsplit("id=", 1)[1].rstrip("]")
    assert "riga 200 dell'output" in led.richiama(ident)


def test_i_turni_sfrattati_dicono_dove_stanno_in_archivio():
    led = DevSessionLedger(goal="x")
    msgs = _storia(30, 3)
    compact_history_with_memory(msgs, led, max_history_chars=100000, max_recent_turns=10, current_turn=30)
    memoria = led.session_memory[-1]["turn_range"]
    assert "integrale in archivio A1-" in memoria


def test_la_storia_resta_stretta_ma_l_ultimo_input_grande_passa_intero():
    finestra = 300000
    piccoli = _storia(3, 5)
    assert budget_di_lavoro(finestra, piccoli, 3.5) == int(CONTESTO_DI_LAVORO_TOKEN * 3.5)
    grande = piccoli + [{"role": "user", "content": "y" * 200000}]
    assert budget_di_lavoro(finestra, grande, 3.5) >= 200000
    assert budget_di_lavoro(1000, grande, 3.5) == 1000


def test_la_chat_tiene_la_storia_nel_contesto_di_lavoro():
    assert history_budget(98304, 4000, 4096) == CONTESTO_DI_LAVORO_TOKEN


@pytest.mark.parametrize("ruolo", [ROLE_CODER, ROLE_TESTER])
def test_ogni_ruolo_puo_richiamare_il_contesto(ruolo):
    policy = ToolPolicy.of(ruolo.tools)
    assert policy.permits("richiama_contesto")
    assert "richiama_contesto" in {s["function"]["name"] for s in schemas_for(policy.visible_tools())}
    assert ToolPolicy.read_only().permits("richiama_contesto")


def test_lo_sforamento_della_finestra_porta_i_numeri():
    from core.engine.backends.llamaserver_backend import ContestoSforato
    errore = ContestoSforato("request (34091 tokens) exceeds the available context size "
                             "(32768 tokens), try increasing it")
    assert (errore.richiesti, errore.disponibili) == (34091, 32768)


def test_dopo_uno_sforamento_il_turno_si_ripete_con_meno_storia(tmp_path, monkeypatch):
    from core.harness import loop as modulo_loop

    inviati = []

    def finto(**kw):
        caratteri = sum(len(m.get("content", "")) for m in kw.get("messages") or [])
        if caratteri < 20000:
            # la sintesi della memoria dei turni sfrattati: non e' il turno
            yield {"token": "sintesi"}
            return
        inviati.append(caratteri)
        if len(inviati) == 1:
            yield {"token": "x", "notice": True, "error": "context_overflow",
                   "prompt_tokens_requested": 40000, "context_available": 20000, "done": True}
            return
        yield {"token": '```tool:complete_goal\n{"summary": "fatto"}\n```'}

    monkeypatch.setattr(modulo_loop, "stream_dev_generation", finto)
    storia = [{"role": "user", "content": "obiettivo"}]
    for t in range(12):
        storia += [{"role": "assistant", "content": f"passo {t}"},
                   {"role": "user", "content": f"uscita {t}\n" + "riga di log\n" * 2500}]
    eventi = list(modulo_loop.stream_admin_agent_turn(
        messages=storia, workspace_root=str(tmp_path), model_name="finto", max_turns=1))
    assert len(inviati) >= 2 and inviati[1] < inviati[0]
    assert any("storia ridotta" in str(e.get("text", "")) for e in eventi)
    assert not any("Prompt troppo lungo" in str(e.get("token", "")) for e in eventi)


@pytest.mark.parametrize("comando,vale", [
    ("python -m py_compile tools/conta_def.py && echo OK_COMPILE", True),
    ("python -m py_compile a.py && python -c \"print(open('r.txt').read())\"", True),
    ("python -c \"open('x.py', 'w').write('import os')\"", False),
    ("echo import os > a.py && python -m pytest", False),
])
def test_un_echo_in_coda_non_annulla_la_verifica(comando, vale):
    from core.harness.ledger import looks_like_verification
    assert looks_like_verification(comando) is vale
