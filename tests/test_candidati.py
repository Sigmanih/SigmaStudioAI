# ==============================================================================
# tests/test_candidati.py — Il miglior-di-N giudicato dai test
# ==============================================================================
"""`candidati` deve esistere in tutti i punti in cui l'harness cerca un tool, tenere
il primo candidato che passa, fermarsi li', e rimettere il file com'era quando
nessuno passa. Il modello non si avvia: la generazione e' sostituita, cosi' si
decide quale candidato e' giusto. Comandi e scritture invece sono quelli veri.
"""
import pytest

from core.harness import candidati, policy
from core.harness.ledger import DevSessionLedger
from core.harness.loop import _execute_admin_tool_impl
from core.harness.roles import ROLE_CODER
from core.harness.tool_schema import schemas_for

pytestmark = pytest.mark.harness

SBAGLIATO = "```python\ndef doppio(x):\n    return x + 1\n```"
GIUSTO = "Ecco il file.\n```python\ndef doppio(x):\n    return 2 * x\n```"
TEST = "from mod import doppio\n\n\ndef test_doppio():\n    assert doppio(3) == 6\n    assert doppio(0) == 0\n"


class TestCatalogo:
    def test_registrato_ovunque(self):
        assert "candidati" in ROLE_CODER.tools
        assert len(schemas_for(ROLE_CODER.tools)) == len(ROLE_CODER.tools)
        assert policy.ALIASES["candidati"] == "candidati"
        assert policy.ALIASES["best_of_n"] == "candidati"
        # Scrive file: non puo' stare fra le letture.
        assert "candidati" not in policy.READ_ONLY_TOOLS


def _finti(risposte, passa):
    chiamate = {"genera": 0, "scritti": [], "ripristini": 0}

    def genera(prompt, temperatura):
        chiamate["genera"] += 1
        return risposte[chiamate["genera"] - 1]

    def scrivi(path, codice):
        chiamate["scritti"].append(codice)
        return {"success": True}

    def ripristina():
        chiamate["ripristini"] += 1
        return {"success": True}

    def esegui(cmd):
        return {"returncode": 0 if passa(chiamate["scritti"][-1]) else 1, "stdout": "", "stderr": "AssertionError"}

    return chiamate, genera, scrivi, ripristina, esegui


class TestScelta:
    def test_si_ferma_al_primo_che_passa(self):
        c, genera, scrivi, ripristina, esegui = _finti([SBAGLIATO, GIUSTO, GIUSTO], lambda s: "2 * x" in s)
        r = candidati.candidati("mod.py", "raddoppia", "pytest", 4, None, scrivi, ripristina,
                                esegui, genera, lambda cmd, rc, o, e: rc == 0)
        assert r["success"] and r["scritto"] and r["candidato"] == 2
        assert c["genera"] == 2 and c["ripristini"] == 0
        assert c["scritti"][-1].strip().endswith("return 2 * x")

    def test_nessuno_passa_ripristina(self):
        c, genera, scrivi, ripristina, esegui = _finti([SBAGLIATO] * 3, lambda s: False)
        r = candidati.candidati("mod.py", "raddoppia", "pytest", 3, "vecchio", scrivi, ripristina,
                                esegui, genera, lambda cmd, rc, o, e: rc == 0)
        assert not r["success"] and not r["scritto"]
        assert len(r["prove"]) == 3 and c["ripristini"] == 1
        assert "AssertionError" in r["prove"][0]["errore"]

    def test_risposta_senza_codice_non_si_scrive(self):
        c, genera, scrivi, ripristina, esegui = _finti(["non so", GIUSTO], lambda s: True)
        r = candidati.candidati("mod.py", "raddoppia", "pytest", 2, None, scrivi, ripristina,
                                esegui, genera, lambda cmd, rc, o, e: rc == 0)
        assert r["candidato"] == 2 and len(c["scritti"]) == 1

    def test_parametri_mancanti_e_n_limitato(self):
        r = candidati.esegui_tool({"path": "mod.py"}, None, None, None, None)
        assert not r["success"] and "instructions" in r["error"] and "command" in r["error"]
        c, genera, scrivi, ripristina, esegui = _finti([SBAGLIATO] * 10, lambda s: False)
        r = candidati.esegui_tool({"path": "m.py", "instructions": "x", "command": "c", "n": 50},
                                  None, scrivi, ripristina, esegui, genera)
        assert c["genera"] == candidati.N_MASSIMO

    def test_file_troppo_lungo(self):
        r = candidati.esegui_tool({"path": "m.py", "instructions": "x", "command": "c"},
                                  "riga\n" * (candidati.RIGHE_MASSIME + 1), None, None, None)
        assert not r["success"] and "edit_file" in r["error"]


class TestNelWorkspace:
    """Scritture e comando passano davvero da write_file e terminal del loop."""

    @pytest.fixture
    def progetto(self, tmp_path, monkeypatch):
        (tmp_path / "mod.py").write_text("def doppio(x):\n    raise NotImplementedError\n", encoding="utf-8")
        (tmp_path / "test_mod.py").write_text(TEST, encoding="utf-8")
        return tmp_path

    def _chiama(self, progetto, monkeypatch, risposte):
        coda = list(risposte)
        monkeypatch.setattr(candidati, "genera_con_provider", lambda p, t, c=None: coda.pop(0))
        comando = "python -m pytest test_mod.py -q -p no:cacheprovider"
        return _execute_admin_tool_impl(
            "best_of_n", {"path": "mod.py", "instructions": "doppio(x) restituisce 2*x",
                          "command": comando, "n": len(risposte)}, str(progetto))

    def test_tiene_il_vincitore_e_lo_registra(self, progetto, monkeypatch):
        r = self._chiama(progetto, monkeypatch, [SBAGLIATO, GIUSTO])
        assert r["success"], r
        assert r["candidato"] == 2
        assert "return 2 * x" in (progetto / "mod.py").read_text(encoding="utf-8")
        ledger = DevSessionLedger(workspace_root=str(progetto))
        ledger.record_tool("candidati", {"path": "mod.py"}, r)
        assert ledger._files["mod.py"].writes == 1

    def test_nessuno_passa_il_file_torna_com_era(self, progetto, monkeypatch):
        prima = (progetto / "mod.py").read_text(encoding="utf-8")
        r = self._chiama(progetto, monkeypatch, [SBAGLIATO, SBAGLIATO])
        assert not r["success"] and r["ripristinato"]
        assert (progetto / "mod.py").read_text(encoding="utf-8") == prima

    def test_comando_rifiutato_dalla_shell_si_ferma_subito(self, progetto, monkeypatch):
        coda = [GIUSTO, GIUSTO, GIUSTO]
        monkeypatch.setattr(candidati, "genera_con_provider", lambda p, t, c=None: coda.pop(0))
        # Un eseguibile tra virgolette senza `&`: PowerShell non lo esegue.
        r = _execute_admin_tool_impl(
            "candidati", {"path": "mod.py", "instructions": "x", "n": 3,
                          "command": '"python" -m pytest test_mod.py -q'}, str(progetto))
        if r["success"]:
            pytest.skip("questa shell accetta l'eseguibile tra virgolette")
        assert r["provati"] == 1 and "non e' stato eseguito" in r["error"]
        assert len(coda) == 2


class TestSuggerimento:
    """Il contatore che fa scattare il suggerimento: fallimenti con correzioni in mezzo."""

    def test_conta_i_fallimenti_dall_ultimo_successo(self, tmp_path):
        ledger = DevSessionLedger(workspace_root=str(tmp_path))
        cmd = "python -m pytest tests/test_x.py -q"
        rosso = {"success": False, "returncode": 1, "stdout": "1 failed in 0.1s", "stderr": ""}
        verde = {"success": True, "returncode": 0, "stdout": "1 passed in 0.1s", "stderr": ""}
        ledger.record_tool("terminal", {"command": cmd}, rosso)
        ledger.record_tool("write_file", {"path": "x.py"}, {"success": True, "path": "x.py"})
        ledger.record_tool("terminal", {"command": cmd}, rosso)
        assert ledger.fallimenti_di_fila(cmd) == 2
        ledger.record_tool("terminal", {"command": cmd}, verde)
        assert ledger.fallimenti_di_fila(cmd) == 0
        ledger.record_tool("terminal", {"command": cmd}, rosso)
        assert ledger.fallimenti_di_fila(cmd) == 1
        assert ledger.fallimenti_di_fila("altro comando") == 0


class TestRagionamento:
    """Il ragionamento raddoppia i problemi di gara risolti: va chiesto, e non va scritto nel file."""

    def test_il_codice_si_prende_fuori_dal_ragionamento(self):
        risposta = "<think>bozza\n```python\nx = 1\n```\n</think>Ecco.\n```python\nx = 2\n```"
        assert candidati.estrai_codice(risposta) == "x = 2\n"

    def test_un_ragionamento_troncato_non_lascia_una_bozza(self):
        # Troncato prima della risposta: niente codice, invece della bozza pensata.
        assert candidati.estrai_codice("<think>provo\n```python\nx = 1\n```\npoi") == ""

    @pytest.mark.parametrize("valore, pensa", [(None, True), ("0", False)])
    def test_il_motore_riceve_il_ragionamento(self, monkeypatch, valore, pensa):
        if valore is None:
            monkeypatch.delenv("SIGMA_CANDIDATI_PENSA", raising=False)
        else:
            monkeypatch.setenv("SIGMA_CANDIDATI_PENSA", valore)
        visti = {}

        def finto(**kw):
            visti.update(kw)
            yield {"token": "<think>"}
            yield {"token": "ragiono"}
            yield {"token": "</think>```python\nx = 3\n```"}
        import core.harness.providers as providers
        monkeypatch.setattr(providers, "stream_dev_generation", finto)
        testo = candidati.genera_con_provider("scrivi x", 0.7)
        assert visti["thinking"] is pensa
        assert visti["max_tokens"] == candidati.TOKEN_MASSIMI + (candidati.TOKEN_RAGIONAMENTO if pensa else 0)
        assert candidati.estrai_codice(testo) == "x = 3\n"
