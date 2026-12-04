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
        # Dal 4/12 lo sfratto non chiama piu' il modello: ogni invio e' un turno.
        caratteri = sum(len(m.get("content", "")) for m in kw.get("messages") or [])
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


def test_i_token_veri_del_prompt_arrivano_dal_server(monkeypatch):
    from core.engine.backends.llamaserver_backend import LlamaServerBackend

    class Vivo:
        def poll(self):
            return None

    motore = LlamaServerBackend()
    motore._processo = Vivo()
    monkeypatch.setattr(motore, "_budget_token", lambda richiesti, messaggi: richiesti)
    monkeypatch.setattr(motore, "reasoning_effort", lambda: None)

    def finto_stream(percorso, corpo, stallo, cancel=None):
        yield {"content": "ciao", "kind": "content"}
        yield {"timings": {"prompt_n": 120, "cache_n": 4880, "prompt_ms": 80.0}, "kind": "timings"}

    monkeypatch.setattr(motore, "_stream_http", finto_stream)
    pezzi = list(motore.generate_stream("x", messages=[{"role": "user", "content": "x"}]))
    finale = pezzi[-1]
    assert finale["done"] and finale["prompt_tokens"] == 5000
    assert finale["prefix_reused_tokens"] == 4880
    assert "".join(p.get("token", "") for p in pezzi) == "ciao"

    def stream_ik(percorso, corpo, stallo, cancel=None):
        # ik_llama: niente cache_n, n_past = prompt intero + generati
        yield {"content": "ciao", "kind": "content"}
        yield {"timings": {"prompt_n": 300, "predicted_n": 40, "n_past": 9040}, "kind": "timings"}

    monkeypatch.setattr(motore, "_stream_http", stream_ik)
    finale = list(motore.generate_stream("x", messages=[{"role": "user", "content": "x"}]))[-1]
    assert (finale["prompt_tokens"], finale["prefix_reused_tokens"]) == (9000, 8700)


@pytest.mark.parametrize("caratteri, token, atteso", [
    (35_000, 10_000, 1.0),    # 3,5 caratteri per token: la stima regge
    (21_000, 10_000, 0.8),    # log e chiavi: 2,1 per token, la storia si stringe
    (10_000, 10_000, 0.8),    # mai sotto 0,6 in un colpo solo
])
def test_la_storia_si_tara_sui_token_veri(caratteri, token, atteso):
    from core.harness.loop import _tara_storia
    assert _tara_storia(1.0, caratteri, token) == pytest.approx(atteso, abs=0.01)


def test_la_riga_fuori_stampo_sopravvive_alla_compressione():
    from core.harness.compaction import comprimi_testo
    righe = [f"[{i:04d}] sensore={i % 40} valore={i * 1.7:.4f} stato={'ok' if i % 3 else 'deriva'}"
             for i in range(1000)]
    righe.insert(503, "[0503] CHIAVE-DI-SBLOCCO: SB-CC3F406B51D4")
    compresso, risparmio = comprimi_testo("\n".join(righe), 8000)
    assert risparmio > 0 and "SB-CC3F406B51D4" in compresso


def test_nel_codice_le_righe_uniche_non_diventano_ancore():
    from core.harness.compaction import _righe_singolari
    codice = [f"def funzione_{chr(97 + i % 26)}{i}(x):  # passo {chr(65 + i % 26)}" for i in range(200)]
    assert _righe_singolari(codice) == set()


@pytest.mark.parametrize("comando, vale", [
    ("python tools/conta_def.py", True),
    ("cd . && python -u ./tools/conta_def.py", True),
    ("python altro.py", False),
    ("python tools/conta_def.py > out.txt", False),
])
def test_eseguire_lo_script_scritto_e_una_verifica(comando, vale):
    from core.harness.ledger import DevSessionLedger
    led = DevSessionLedger(goal="conta le funzioni", workspace_root="C:/w")
    led.record_tool("write_file", {"path": "C:/w/tools/conta_def.py"},
                    {"success": True, "path": "C:/w/tools/conta_def.py", "lines_after": 5})
    assert led.counts_as_verification(comando) is vale


def test_dopo_una_compressione_il_turno_seguente_non_riscrive_il_prefisso():
    from core.harness.compaction import compact_history_with_memory

    def log(i):
        return "\n".join(f"[{k:04d}] sensore={k % 40} valore={k * 1.3:.3f} stato=ok" for k in range(900))

    storia = [{"role": "system", "content": "sistema"}, {"role": "user", "content": "obiettivo"}]
    for t in range(4):
        storia += [{"role": "assistant", "content": f"passo {t}"}, {"role": "user", "content": log(t)}]
    limite = sum(len(m["content"]) for m in storia[2:]) - 5_000
    prima = compact_history_with_memory(storia, None, max_history_chars=limite, current_turn=4)
    seguito = prima + [{"role": "assistant", "content": "passo 4"},
                       {"role": "user", "content": "uscita breve\n" * 200}]
    dopo = compact_history_with_memory(seguito, None, max_history_chars=limite, current_turn=5)
    # il prefisso gia' inviato al server resta identico: niente ricalcolo della cache
    assert [m["content"] for m in dopo[:len(prima)]] == [m["content"] for m in prima]


def test_l_api_dei_file_letti_mostra_costanti_e_funzioni_distintive():
    from core.harness.ledger import _public_symbols, api_in_breve
    righe = ["SPEDIZIONE = 7.0", "SPEDIZIONE_GRATIS_DA = 100.0", ""]
    for f in range(40):
        righe += [f"def ordini_aux_{f}(x):", "    return x", ""]
    righe += ["def totale_ordine(righe):", "    return 0", ""]
    testo = "\n".join(righe)
    intero = api_in_breve(_public_symbols("ordini.py", testo))
    assert intero.startswith("SPEDIZIONE = 7.0, SPEDIZIONE_GRATIS_DA = 100.0")
    assert "def totale_ordine" in intero and "ordini_aux_# (x40)" in intero
    # letto a pezzi, nessuno dei due analizzabile da solo: i nomi arrivano lo stesso
    pezzo = "\n".join(righe[:61]) + "\n    retu"
    assert "SPEDIZIONE_GRATIS_DA = 100.0" in api_in_breve(_public_symbols("ordini.py", pezzo))
    assert api_in_breve(["def f1", "def f2", "def g"]) == "def f1, def f2, def g"


def test_una_riga_fuori_stampo_resta_nello_stato_dopo_lo_sfratto():
    from core.harness.ledger import DevSessionLedger
    led = DevSessionLedger(goal="consegna la chiave", workspace_root="C:/w")
    righe = [f"[{i:04d}] sensore={i % 40} valore={i * 1.7:.4f} stato=ok" for i in range(500)]
    righe.insert(250, "[0250] CHIAVE-DI-SBLOCCO: SB-CC3F406B51D4")
    ident = led.archivia("user", "\n".join(righe), motivo="turno sfrattato")
    stato = led.render_volatile_block(5, 30)
    assert f"[{ident}] [0250] CHIAVE-DI-SBLOCCO: SB-CC3F406B51D4" in stato
    # e sopravvive al ripristino della sessione
    assert "SB-CC3F406B51D4" in DevSessionLedger.restore(led.serialize()).render_volatile_block(5, 30)


def test_un_python_c_malformato_non_blocca_la_chiusura():
    from core.harness.ledger import DevSessionLedger
    led = DevSessionLedger(goal="conta le funzioni", workspace_root="C:/w")
    led.record_tool("write_file", {"path": "C:/w/tools/conta.py"},
                    {"success": True, "path": "C:/w/tools/conta.py", "lines_after": 5})
    rotto = 'python -c "import re,glob\nfor f in glob.glob(\'*.py\'): print(f)"'
    led.record_tool("terminal", {"command": rotto},
                    {"success": False, "returncode": 1, "command": rotto, "stdout": "",
                     "stderr": '  File "<string>", line 1\n    import re,glob\nfor f\n'
                               "SyntaxError: unexpected character after line continuation character"})
    led.record_tool("terminal", {"command": "python tools/conta.py"},
                    {"success": True, "returncode": 0, "command": "python tools/conta.py", "stdout": "846"})
    assert led.failed_verifications() == []
    assert led.last_verification()["command"] == "python tools/conta.py"


@pytest.mark.parametrize("testo, attesi", [
    ("CHIAVE: SIGMA-7F3A-9C2B-D51E", ["SIGMA-7F3A-9C2B-D51E"]),   # mai vista: inventata
    ("CHIAVE: SB-01BA0AED334C", []),                              # copiata dal registro
    ("CHIAVE: 7f3a9c2e5b1d4860", ["7f3a9c2e5b1d4860"]),          # inventata, senza trattini
    ("utf8mb4unicode e Python312", []),
    ("file read-only, utf-8, del 2026-12-03, python3-dev", []),     # parole e date non sono codici
])
def test_un_codice_mai_visto_viene_segnalato(testo, attesi):
    from core.harness.ledger import codici_non_visti
    visto = "[0503] CHIAVE-DI-SBLOCCO: SB-01BA0AED334C"
    assert codici_non_visti(testo, visto) == attesi


def test_i_file_elencati_e_mai_aperti_restano_a_vista(tmp_path):
    """Collaudo del 3/12: sette moduli elencati, cinque aperti, due dimenticati."""
    from core.harness.ledger import DevSessionLedger
    cartella = tmp_path / "magazzino"
    cartella.mkdir()
    for nome in ("ordini.py", "sconti.py", "util.py"):
        (cartella / nome).write_text("x = 1\n", encoding="utf-8")
    (cartella / "__init__.py").write_text("", encoding="utf-8")
    ledger = DevSessionLedger(goal="leggi tutti i moduli", workspace_root=str(tmp_path))
    figli = [{"path": str(f).replace("\\", "/"), "is_dir": False, "size": f.stat().st_size}
             for f in sorted(cartella.iterdir())]
    ledger.record_tool("list_dir", {"path": "magazzino"},
                       {"success": True, "tree": {"children": figli}})
    assert "mai aperti" not in ledger.render_volatile_block()   # nessun lavoro iniziato

    ledger.record_tool("read_file", {"path": "magazzino/ordini.py"},
                       {"success": True, "full_path": str(cartella / "ordini.py"),
                        "content": "x = 1\n", "offset": 1, "last_line": 1, "total_lines": 1})
    blocco = ledger.render_volatile_block()
    riga = [r for r in blocco.splitlines() if "mai aperti" in r][0]
    assert "magazzino/sconti.py" in riga and "magazzino/util.py" in riga
    assert "ordini.py" not in riga and "__init__" not in riga   # letto, vuoto

    ripreso = DevSessionLedger.restore(ledger.serialize())
    assert riga in ripreso.render_volatile_block()


@pytest.mark.parametrize("testo, attesi", [
    ("Totale: 117 + 123 + 113 + 122 + 123 + 125 + 123 = 826.",
     [("117 + 123 + 113 + 122 + 123 + 125 + 123 = 826", "846")]),
    ("117 + 123 + 113 + 122 + 123 + 125 + 123 = **846**", []),
    ("3 * 4 + 2 = 14; 10.5 * 3 = 31.5; 0.1+0.2=0.3", []),
    ("del 2026-12-03 = oggi, versione v1.2 + 3 = 4", []),   # date e versioni non sono conti
])
def test_un_conto_scritto_si_rifa(testo, attesi):
    """Collaudo del 3/12: sette conteggi giusti e la somma a mente sbagliata di venti."""
    from core.harness.ledger import conti_sbagliati
    assert conti_sbagliati(testo) == attesi


@pytest.mark.parametrize("stampa", ["print('OK', d)", "print('VERIFICATO', d)"])
def test_un_assert_sul_file_di_dati_consegnato_vale_come_verifica(stampa):
    """Banco del 4/12: risultato.txt riletto con un assert, ed exit 0, non bastava mai."""
    from core.harness.ledger import DevSessionLedger, check_completion_allowed
    ledger = DevSessionLedger(goal="consegna", workspace_root="C:/ws")
    ledger.record_tool("write_file", {"path": "risultato.txt"},
                       {"success": True, "full_path": "C:/ws/risultato.txt"})
    comando = ("python -c \"d=open('risultato.txt',encoding='utf-8').read().splitlines(); "
               f"assert d==['SB-1','809'], d; {stampa}\"")
    ledger.record_tool("terminal", {"command": comando},
                       {"success": True, "returncode": 0, "stdout": "OK\n"})
    assert check_completion_allowed(ledger)["allowed"] is True


def test_un_cat_del_file_di_dati_non_e_una_prova():
    from core.harness.ledger import DevSessionLedger
    ledger = DevSessionLedger(goal="consegna", workspace_root="C:/ws")
    ledger.record_tool("write_file", {"path": "risultato.txt"},
                       {"success": True, "full_path": "C:/ws/risultato.txt"})
    assert ledger.counts_as_verification("type risultato.txt") is False


def test_il_rapporto_sigma_check_annidato_si_legge():
    from core.harness.verification import parse_verification
    annidato = '{"SIGMA-CHECK": {"check": "file", "checked": 2, "problems": 0}}'
    assert parse_verification("python controlla.py", 0, annidato).is_valid is True
