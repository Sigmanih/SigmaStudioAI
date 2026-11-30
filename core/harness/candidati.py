# ==============================================================================
# core/harness/candidati.py — Piu' versioni di un file, tenuta quella che passa i test
# SigmaStudioAI v8 — Agent Harness (kernel)
# ==============================================================================
"""Il miglior-di-N con i test come giudice.

Misurato il 24/11/2026 su 325 problemi APPS con casi nascosti, sigma senza
ragionamento: una risposta sola ne risolve 222, quattro risposte con la prima
che passa l'esempio visibile ne risolvono 240. Quattro LoRA addestrate sulle
risposte di sigma stesso non avevano dato niente di stabile: il calcolo speso
al momento del lavoro rende piu' dell'addestramento.

L'agente correggeva un tentativo alla volta: scrive, lancia i test, legge
l'errore, corregge. Quando la prima idea e' sbagliata, le correzioni partono
da li' e ci restano. Qui si chiede al modello il file intero piu' volte, a
temperatura alta, e si tiene la prima versione che fa passare il comando di
verifica.

**Col ragionamento.** Rimisurato il 27/11/2026 su 152 problemi APPS tenuti fuori
dall'addestramento, quattro candidati ciascuno: senza ragionamento la prima
versione che passa l'esempio visibile ne risolve 95, col ragionamento (impegno
basso, tetto di 4096 token, gli stessi del motore) 127; sui problemi di gara 17
su 31 contro 8. Ogni candidato costa 3-5 mila token in piu', mezzo minuto a 85
t/s, ma un candidato giusto in piu' risparmia giri interi di correzione. La
scelta col test arriva gia' al massimo possibile (127 anche guardando tutti e
quattro coi test nascosti): non serve un selettore piu' furbo.

**In sequenza, non in parallelo.** Il motore serve una generazione per volta
(`_generation_lock`), quindi il parallelo non accorcerebbe nulla. In cambio si
guadagna lo stop anticipato: appena un candidato passa, gli altri non si
generano.

**Le scritture passano dal tool normale.** Ogni prova e il ripristino vanno
attraverso `write_file`, con backup, controllo di sintassi e confine del
workspace. Un modulo che scrive per conto suo e' un modo di scavalcarli.
"""
from __future__ import annotations

import os
import re
from typing import Any, Callable, Dict, List, Optional

from core.logger import get_logger

log = get_logger(__name__)

N_PREDEFINITO = 4
N_MASSIMO = 6
TEMPERATURA = 0.7
#: Oltre questa lunghezza il file intero non si riscrive bene in una risposta:
#: meglio una correzione puntuale con edit_file.
RIGHE_MASSIME = 600
TOKEN_MASSIMI = 8192
#: Il ragionamento si somma al file: col tetto di 4096 del motore il file intero ci sta ancora.
TOKEN_RAGIONAMENTO = 4096
CODA_ERRORE = 1200

_LINGUA = {".py": "python", ".js": "javascript", ".jsx": "jsx", ".ts": "typescript",
           ".tsx": "tsx", ".css": "css", ".html": "html", ".json": "json",
           ".rs": "rust", ".go": "go", ".c": "c", ".cpp": "cpp", ".java": "java"}

SISTEMA = ("Sei uno sviluppatore esperto. Ti viene chiesto di scrivere un file completo. "
           "Rispondi con il file intero in un solo blocco di codice, senza parti omesse "
           "e senza segnaposto.")


def _lingua(percorso: str) -> str:
    m = re.search(r"\.[A-Za-z0-9]+$", percorso or "")
    return _LINGUA.get(m.group(0).lower(), "") if m else ""


def prompt_candidato(percorso: str, istruzioni: str, attuale: Optional[str],
                     comando: str) -> str:
    lingua = _lingua(percorso)
    parti = [f"File: `{percorso}`", "", "Cosa deve fare:", istruzioni.strip(), ""]
    if attuale:
        parti += ["Contenuto attuale del file:", f"```{lingua}", attuale.rstrip(), "```", ""]
    else:
        parti += ["Il file non esiste ancora.", ""]
    parti += [f"Il file deve far passare questo comando: `{comando}`", "",
              f"Scrivi il file `{percorso}` completo in un solo blocco ```{lingua}."]
    return "\n".join(parti)


def ragionamento_attivo() -> bool:
    """`SIGMA_CANDIDATI_PENSA=0` lo spegne: un provider remoto a pagamento conta ogni token."""
    return os.environ.get("SIGMA_CANDIDATI_PENSA", "1").strip().lower() not in ("0", "no", "false")


def togli_ragionamento(testo: str) -> str:
    """Il testo senza i blocchi <think>, anche quello lasciato aperto da un troncamento.

    Nel ragionamento il modello scrive bozze di codice: se la risposta si tronca li',
    l'ultimo blocco sarebbe una bozza scartata, scritta nel file come se fosse la risposta.
    """
    testo = re.sub(r"<think>.*?</think>", "", testo or "", flags=re.S)
    return re.sub(r"<think>.*\Z", "", testo, flags=re.S)


def estrai_codice(testo: str) -> str:
    """L'ultimo blocco di codice fuori dal ragionamento: e' quello che il modello presenta come risposta."""
    blocchi = re.findall(r"```[^\n`]*\n(.*?)```", togli_ragionamento(testo), re.S)
    if blocchi:
        return blocchi[-1]
    return ""


def genera_con_provider(prompt: str, temperatura: float,
                        should_cancel: Optional[Callable[[], bool]] = None) -> str:
    from core.harness.providers import stream_dev_generation
    pensa = ragionamento_attivo()
    pezzi: List[str] = []
    for chunk in stream_dev_generation(
        messages=[{"role": "system", "content": SISTEMA}, {"role": "user", "content": prompt}],
        prompt=prompt, system_prompt=SISTEMA, temperature=temperatura,
        max_tokens=TOKEN_MASSIMI + (TOKEN_RAGIONAMENTO if pensa else 0), thinking=pensa,
        cancel_check=should_cancel,
        # Uno slot suo: non deve sfrattare il prefisso del ruolo che l'ha chiamato.
        cache_slot="candidati",
    ):
        if chunk.get("error"):
            raise RuntimeError(chunk.get("message") or "errore di generazione")
        if chunk.get("token"):
            pezzi.append(chunk["token"])
    return "".join(pezzi)


def _coda(testo: str) -> str:
    testo = (testo or "").strip()
    return testo if len(testo) <= CODA_ERRORE else "..." + testo[-CODA_ERRORE:]


def candidati(path: str, istruzioni: str, comando: str, n: int,
              attuale: Optional[str],
              scrivi: Callable[[str, str], Dict[str, Any]],
              ripristina: Callable[[], Dict[str, Any]],
              esegui: Callable[[str], Dict[str, Any]],
              genera: Callable[[str, float], str],
              valida: Callable[[str, int, str, str], bool],
              should_cancel: Optional[Callable[[], bool]] = None,
              rifiutato: Optional[Callable[[str, int, str, str], str]] = None) -> Dict[str, Any]:
    """Genera fino a `n` versioni del file e tiene la prima che passa `comando`.

    Le dipendenze arrivano come funzioni perche' questo modulo non deve sapere
    come si scrive un file o si lancia un comando: lo sa il loop, con le sue
    regole. Cosi' si prova anche senza modello e senza workspace.
    """
    prompt = prompt_candidato(path, istruzioni, attuale, comando)
    prove: List[Dict[str, Any]] = []
    for i in range(n):
        if should_cancel and should_cancel():
            break
        try:
            codice = estrai_codice(genera(prompt, TEMPERATURA))
        except Exception as exc:
            log.warning("[candidati] generazione %d fallita: %s", i + 1, exc)
            prove.append({"candidato": i + 1, "esito": "generazione fallita", "errore": str(exc)})
            continue
        if not codice.strip():
            prove.append({"candidato": i + 1, "esito": "nessun blocco di codice"})
            continue
        scritto = scrivi(path, codice)
        if not scritto.get("success"):
            prove.append({"candidato": i + 1, "esito": "scrittura rifiutata",
                          "errore": _coda(str(scritto.get("error", "")))})
            continue
        r = esegui(comando)
        rc = int(r.get("returncode", 1) if r.get("returncode") is not None else 1)
        stdout, stderr = str(r.get("stdout", "")), str(r.get("stderr", ""))
        if valida(comando, rc, stdout, stderr):
            return {"tool": "candidati", "success": True, "path": path, "scritto": True,
                    "candidato": i + 1, "provati": i + 1, "command": comando,
                    "stdout": _coda(stdout), "diff": scritto.get("diff"),
                    "message": (f"Il candidato {i + 1} fa passare `{comando}`: e' ora il "
                                f"contenuto di {path}.")}
        motivo = rifiutato(comando, rc, stdout, stderr) if rifiutato else ""
        if motivo:
            # Se la shell non ha nemmeno eseguito il comando, gli altri candidati
            # fallirebbero allo stesso modo: si smette subito.
            ripristina()
            return {"tool": "candidati", "success": False, "path": path, "scritto": False,
                    "provati": i + 1, "command": comando, "ripristinato": True,
                    "error": (f"Il comando `{comando}` non e' stato eseguito: {motivo}. "
                              "Il file e' tornato com'era. Correggi il comando e riprova.")}
        prove.append({"candidato": i + 1, "esito": f"comando uscito con {rc}",
                      "errore": _coda(stderr or stdout)})
    ripristinato = ripristina()
    return {"tool": "candidati", "success": False, "path": path, "scritto": False,
            "provati": len(prove), "command": comando, "prove": prove,
            "ripristinato": bool(ripristinato.get("success")),
            "error": (f"Nessuno dei {len(prove)} candidati fa passare `{comando}`. Il file e' "
                      "tornato com'era. Leggi gli errori delle prove: se sono tutti uguali, "
                      "e' probabile che il problema sia nel test o nelle istruzioni.")}


def esegui_tool(params: Dict[str, Any], attuale: Optional[str],
                scrivi: Callable[[str, str], Dict[str, Any]],
                ripristina: Callable[[], Dict[str, Any]],
                esegui: Callable[[str], Dict[str, Any]],
                genera: Optional[Callable[[str, float], str]] = None,
                should_cancel: Optional[Callable[[], bool]] = None) -> Dict[str, Any]:
    """Normalizza i parametri del modello, poi `candidati`."""
    path = str(params.get("path") or params.get("file") or "").strip()
    istruzioni = str(params.get("instructions") or params.get("istruzioni")
                     or params.get("task") or params.get("goal") or "").strip()
    comando = str(params.get("command") or params.get("comando")
                  or params.get("test_command") or params.get("test") or "").strip()
    mancanti = [nome for nome, v in (("path", path), ("instructions", istruzioni),
                                      ("command", comando)) if not v]
    if mancanti:
        return {"tool": "candidati", "success": False,
                "error": ("Mancano " + ", ".join(mancanti) + '. Forma: {"path": "src/x.py", '
                          '"instructions": "cosa deve fare il file", '
                          '"command": "python -m pytest tests/test_x.py -q", "n": 4}')}
    try:
        n = int(params.get("n") or N_PREDEFINITO)
    except (TypeError, ValueError):
        n = N_PREDEFINITO
    n = max(1, min(N_MASSIMO, n))
    if attuale is not None and attuale.count("\n") > RIGHE_MASSIME:
        return {"tool": "candidati", "success": False, "path": path,
                "error": (f"{path} ha piu' di {RIGHE_MASSIME} righe: riscriverlo intero piu' "
                          "volte non e' affidabile. Correggi con edit_file la parte che "
                          "fallisce, oppure sposta la funzione in un file piu' piccolo.")}
    from core.harness.verification import parse_verification

    def valida(cmd: str, rc: int, out: str, err: str) -> bool:
        # Codice zero non basta: un pytest che non raccoglie niente esce pulito.
        return rc == 0 and parse_verification(cmd, rc, out, err).is_valid

    def rifiutato(cmd: str, rc: int, out: str, err: str) -> str:
        rapporto = parse_verification(cmd, rc, out, err)
        return rapporto.summary if rapporto.kind == "non_eseguito" else ""

    return candidati(path, istruzioni, comando, n, attuale, scrivi, ripristina, esegui,
                     genera or (lambda p, t: genera_con_provider(p, t, should_cancel)),
                     valida, should_cancel, rifiutato)
