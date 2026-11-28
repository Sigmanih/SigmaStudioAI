# ==============================================================================
# core/chat/riassunto.py — Il riassunto della parte di conversazione fuori finestra
#
# Quando la storia non entra piu', trim_history toglie un blocco intero dalla testa.
# Prima si diceva solo al modello "N messaggi non ti sono stati mostrati": le
# decisioni prese all'inizio sparivano. Qui quel blocco diventa un riassunto che
# riporta alla lettera cio' che un riassunto di solito sbaglia: nomi, numeri,
# percorsi, decisioni e vincoli dati dall'utente.
#
# Il riassunto si scrive DOPO la risposta, in un thread che aspetta il turno del
# motore: chi scrive non aspetta niente. Si conserva su disco per contenuto dei
# messaggi esclusi, quindi resta identico per tutti i turni in cui il taglio non
# si sposta, e l'inizio del prompt con lui: la cache di llama-server regge.
# ==============================================================================
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

from core.logger import get_logger

log = get_logger(__name__)

#: Token riservati al riassunto nel budget della storia, sempre gli stessi: un valore
#: che variasse con il riassunto sposterebbe il punto di taglio da un turno all'altro.
RISERVA_TOKEN = 1500
_MAX_CARATTERI = RISERVA_TOKEN * 3
_MAX_TOKEN_GENERATI = 1400
#: Quanto di ogni messaggio escluso arriva al riassuntore: i messaggi lunghi sono
#: quasi sempre codice o documenti incollati, che il riassunto deve solo nominare.
_MAX_PER_MESSAGGIO = 4000

_in_corso: set = set()
_lock = threading.Lock()

ISTRUZIONI = (
    "Riassumi la parte di conversazione qui sotto per chi la deve continuare senza "
    "poterla rileggere. Scrivi in italiano, a punti, al massimo 400 parole.\n"
    "Riporta ALLA LETTERA, senza parafrasare: nomi di file e percorsi, numeri e misure, "
    "nomi di funzioni o comandi, decisioni prese, preferenze e vincoli espressi "
    "dall'utente, domande rimaste aperte. Se c'e' un riassunto precedente, integralo: "
    "non perdere i fatti che contiene. Non aggiungere nulla che non sia scritto."
)


def _cartella() -> Path:
    from core import paths
    cartella = paths.var_dir() / "riassunti_chat"
    cartella.mkdir(parents=True, exist_ok=True)
    return cartella


def chiave(messaggi: List[Dict[str, str]]) -> str:
    """Impronta dei messaggi esclusi: stessi messaggi, stesso riassunto."""
    h = hashlib.sha256()
    for m in messaggi:
        h.update((m.get("role", "") + "\x00" + str(m.get("content", "")) + "\x01").encode("utf-8", "replace"))
    return h.hexdigest()[:32]


def _leggi(k: str) -> Optional[str]:
    try:
        dati = json.loads((_cartella() / f"{k}.json").read_text(encoding="utf-8"))
        return str(dati.get("riassunto") or "") or None
    except (OSError, ValueError):
        return None


def riassunto_pronto(esclusi: List[Dict[str, str]]) -> Optional[str]:
    """Il riassunto di questi messaggi, se e' gia' stato scritto."""
    return _leggi(chiave(esclusi)) if esclusi else None


def _precedente(esclusi: List[Dict[str, str]]) -> tuple:
    """Il riassunto piu' lungo gia' scritto per un inizio di questi messaggi, e dove finisce.

    Il taglio avanza a blocchi: il riassunto nuovo integra quello vecchio piu' il
    blocco appena uscito, invece di rileggere ogni volta tutta la conversazione.
    """
    for j in range(len(esclusi) - 1, 0, -1):
        testo = _leggi(chiave(esclusi[:j]))
        if testo:
            return testo, j
    return "", 0


def _richiesta(precedente: str, nuovi: List[Dict[str, str]]) -> str:
    righe = []
    for m in nuovi:
        testo = str(m.get("content", ""))
        if len(testo) > _MAX_PER_MESSAGGIO:
            testo = testo[:_MAX_PER_MESSAGGIO] + f"\n[... altri {len(testo) - _MAX_PER_MESSAGGIO} caratteri]"
        righe.append(f"{'UTENTE' if m.get('role') == 'user' else 'ASSISTENTE'}: {testo}")
    parti = [ISTRUZIONI, ""]
    if precedente:
        parti += ["Riassunto precedente:", precedente, ""]
    parti += ["Conversazione da riassumere:", "\n\n".join(righe)]
    return "\n".join(parti)


def genera_con_motore(richiesta: str) -> str:
    from core.harness.providers import stream_dev_generation
    pezzi: List[str] = []
    for chunk in stream_dev_generation(
        messages=[{"role": "user", "content": richiesta}], prompt=richiesta,
        temperature=0.2, max_tokens=_MAX_TOKEN_GENERATI, thinking=False,
        # Uno slot suo: non deve sfrattare il prefisso della chat che sta servendo.
        cache_slot="riassunto_chat",
    ):
        if chunk.get("error"):
            raise RuntimeError(chunk.get("message") or "errore di generazione")
        if chunk.get("token"):
            pezzi.append(chunk["token"])
    return "".join(pezzi).strip()


def scrivi_riassunto(esclusi: List[Dict[str, str]],
                     genera: Callable[[str], str] = genera_con_motore) -> Optional[str]:
    """Scrive e conserva il riassunto di `esclusi`. Sincrono: lo chiama il thread."""
    k = chiave(esclusi)
    gia = _leggi(k)
    if gia:
        return gia
    precedente, da = _precedente(esclusi)
    testo = genera(_richiesta(precedente, esclusi[da:]))
    if not testo:
        return None
    testo = testo[:_MAX_CARATTERI]
    (_cartella() / f"{k}.json").write_text(json.dumps(
        {"riassunto": testo, "messaggi": len(esclusi), "creato": time.time()}, ensure_ascii=False),
        encoding="utf-8")
    log.info("[Riassunto] %d messaggi riassunti in %d caratteri", len(esclusi), len(testo))
    return testo


def prepara_in_background(esclusi: List[Dict[str, str]],
                          genera: Callable[[str], str] = genera_con_motore) -> Optional[threading.Thread]:
    """Avvia la scrittura del riassunto se non c'e' e non e' gia' in corso.

    Il thread aspetta il turno del motore, che serve una generazione per volta:
    parte davvero quando la risposta corrente e' finita.
    """
    if not esclusi:
        return None
    k = chiave(esclusi)
    with _lock:
        if k in _in_corso or _leggi(k):
            return None
        _in_corso.add(k)

    def lavora():
        try:
            scrivi_riassunto(list(esclusi), genera)
        except Exception as exc:  # un riassunto mancato lascia solo l'avviso di prima
            log.warning("[Riassunto] non scritto: %s", exc)
        finally:
            with _lock:
                _in_corso.discard(k)

    t = threading.Thread(target=lavora, name="riassunto-chat", daemon=True)
    t.start()
    return t


def sezione(testo: str) -> str:
    """Come il riassunto entra nel prompt di sistema."""
    return ("\n\n## Conversazione precedente (riassunto)\n"
            "La parte iniziale di questa conversazione non ti e' mostrata; eccone il riassunto.\n"
            + testo)
