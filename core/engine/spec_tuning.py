# ==============================================================================
# core/engine/spec_tuning.py — Quanti token di bozza chiedere alla testa MTP
#
# La lunghezza giusta della bozza non e' una costante: dipende da quanto il
# modello indovina (codice si', prosa italiana a temperatura 0,7 molto meno) e
# da quanto costa una bozza nel runtime (ik rifa' un checkpoint ricorrente per
# passo, llama.cpp no). Un numero scritto a mano e' giusto per un modello e
# sbagliato per il successivo.
#
# Qui si tiene, per modello e runtime, quante bozze il server ha proposto e
# quante ne ha accettate nelle risposte vere. Dal rapporto si ricava la
# probabilita' che un token di bozza sia giusto, e al caricamento successivo
# si sceglie la lunghezza che massimizza i token per unita' di tempo.
# Lo stato sta in var/: si ricrea da solo usando la chat.
# ==============================================================================
from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core import paths
from core.logger import get_logger

log = get_logger(__name__)

_LOCK = threading.Lock()

#: Sotto questo numero di bozze il rapporto e' rumore: resta la lunghezza predefinita.
BOZZE_MINIME = 300
#: Le bozze contate oltre questo tetto si dimezzano: pesa l'uso recente, non quello di mesi fa.
TETTO_BOZZE = 20000
#: Lunghezze ammesse. Non oltre 4: ogni passo di bozza tiene buffer suoi in VRAM (454 MiB
#: con ik) e il pianificatore ne riserva per 3-4. sigma-fr994 con n_max=6 e' sceso da 84 a
#: 19 t/s sul codice (4/12/2026), con n_max=4 e p_min 0,5 ne faceva 79.
N_MIN, N_MAX = 1, 4

#: Costo delle bozze rispetto a un passo del modello intero, per runtime: una parte fissa per
#: passo (verifica di piu' token, checkpoint ricorrente) e una per token di bozza. Con ik su
#: sigma (27B qwen35, 5070 Ti, 4-5/12/2026): senza MTP 52 t/s, bozza 2 76, bozza 3 84 sul
#: codice, con accettazione 0,79/0,69/0,59 per profondita' -> 0,29 fisso e 0,20 per token.
#: Un costo solo per token (0,30) faceva scegliere la bozza 2, che misurata rende meno.
#: Valgono come ordine di grandezza per ogni modello con testa MTP a un solo strato.
COSTO_BOZZA = {"ik_llama": (0.29, 0.20), "llama.cpp": (0.0, 0.12)}


def _file(modello: str, runtime: str) -> Path:
    nome = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{modello}__{runtime}")
    return paths.var_dir() / "engine_spec" / f"{nome}.json"


def _leggi(percorso: Path) -> Dict[str, Any]:
    try:
        return json.loads(percorso.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as err:
        log.warning("[spec] stato illeggibile %s: %s", percorso.name, err)
        return {}


def _per_profondita(timings: Dict[str, Any], n_max: int) -> Optional[List[List[int]]]:
    """
    [bozze, accettate] dell'MTP a ogni profondita' 1..n_max, da `draft_by_depth` di ik.

    Con lo stadio suffix davanti, le profondita' basse mescolano le due fonti. I passi del
    suffix sono quelli che arrivano oltre n_max (l'MTP non ci arriva): si tolgono da ogni
    profondita', con le accettate di quella piu' profonda, che per un prefisso sono il minimo.
    Senza il campo (llama.cpp) None.
    """
    righe = timings.get("draft_by_depth")
    if not isinstance(righe, list) or not righe:
        return None
    try:
        tab = {int(r["depth"]): (int(r.get("draft_n") or 0), int(r.get("draft_n_accepted") or 0))
               for r in righe if isinstance(r, dict)}
    except (KeyError, TypeError, ValueError):
        return None
    oltre_b, oltre_a = tab.get(n_max + 1, (0, 0))
    uscita = []
    for i in range(1, n_max + 1):
        b, a = tab.get(i, (0, 0))
        b = max(b - oltre_b, 0)
        uscita.append([b, max(min(a - oltre_a, b), 0)])
    return uscita


def registra(modello: str, runtime: str, n_max: int, timings: Dict[str, Any]) -> None:
    """Somma le bozze di una risposta allo storico del modello."""
    try:
        bozze = int(timings.get("draft_n") or 0)
        accettate = int(timings.get("draft_n_accepted") or 0)
    except (TypeError, ValueError):
        return
    if bozze <= 0 or n_max <= 0 or not modello:
        return
    profondita = _per_profondita(timings, int(n_max))
    if profondita is not None:
        bozze = sum(b for b, _ in profondita)
        accettate = sum(a for _, a in profondita)
        if bozze <= 0:
            return
    percorso = _file(modello, runtime)
    with _LOCK:
        stato = _leggi(percorso)
        voce = stato.setdefault(str(int(n_max)), {"bozze": 0, "accettate": 0})
        voce["bozze"] += bozze
        voce["accettate"] += min(accettate, bozze)
        if profondita is not None:
            vecchie = voce.get("profondita") or []
            voce["profondita"] = [
                [b + (vecchie[i][0] if i < len(vecchie) else 0),
                 a + (vecchie[i][1] if i < len(vecchie) else 0)]
                for i, (b, a) in enumerate(profondita)]
        if voce["bozze"] > TETTO_BOZZE:
            voce["bozze"] //= 2
            voce["accettate"] //= 2
            if "profondita" in voce:
                voce["profondita"] = [[b // 2, a // 2] for b, a in voce["profondita"]]
        try:
            percorso.parent.mkdir(parents=True, exist_ok=True)
            percorso.write_text(json.dumps(stato, indent=1), encoding="utf-8")
        except OSError as err:
            log.warning("[spec] stato non salvato %s: %s", percorso.name, err)


def probabilita_token(rapporto: float, n: int) -> float:
    """
    La probabilita' p che un token di bozza sia accettato, dal rapporto accettate/bozze.

    Con n bozze per passo il server accetta il prefisso giusto: in media
    p + p^2 + ... + p^n token su n proposti. Si inverte per bisezione.
    """
    rapporto = min(max(rapporto, 0.0), 1.0)
    if n <= 1:
        return rapporto
    basso, alto = 0.0, 1.0
    for _ in range(50):
        p = (basso + alto) / 2
        if sum(p ** i for i in range(1, n + 1)) / n < rapporto:
            basso = p
        else:
            alto = p
    return (basso + alto) / 2


def resa(p: float, n: int, costo: Tuple[float, float]) -> float:
    """Token prodotti per unita' di tempo, relativi al modello senza bozze."""
    return _resa_curva([p ** i for i in range(1, n + 1)], costo)


def _resa_curva(attese: List[float], costo: Tuple[float, float]) -> float:
    fisso, per_token = costo
    return (1 + sum(attese)) / (1 + fisso + len(attese) * per_token)


def _attese_per_passo(voce: Dict[str, Any], n_usato: int) -> Optional[List[float]]:
    """
    Token accettati in media a ogni profondita', per passo, estesi fino a N_MAX.

    Oltre la profondita' misurata si prosegue col rapporto fra le ultime due: la curva vera
    invece di una geometrica supposta, che sovrastima le prime profondita' e sottostima le altre.
    """
    righe = voce.get("profondita")
    if not isinstance(righe, list) or len(righe) != n_usato or n_usato < 1:
        return None
    passi = righe[0][0]
    if passi * n_usato < BOZZE_MINIME:
        return None
    c = [min(max(a / passi, 0.0), 1.0) for _, a in righe]
    rapporto = (c[-1] / c[-2]) if len(c) >= 2 and c[-2] > 0 else (c[0] if c else 0.0)
    rapporto = min(max(rapporto, 0.0), 1.0)
    while len(c) < N_MAX:
        c.append(c[-1] * rapporto)
    return c


def n_max_consigliato(modello: str, runtime: str, predefinito: int) -> int:
    """La lunghezza di bozza migliore secondo lo storico, o quella predefinita."""
    stato = _leggi(_file(modello, runtime))
    voci = [(int(n), v) for n, v in stato.items()
            if str(n).isdigit() and int(v.get("bozze") or 0) >= BOZZE_MINIME]
    if not voci:
        return predefinito
    # La stima viene dalla lunghezza usata di piu': e' quella con meno rumore.
    n_usato, voce = max(voci, key=lambda nv: nv[1]["bozze"])
    costo = COSTO_BOZZA.get(runtime, COSTO_BOZZA["ik_llama"])
    curva = _attese_per_passo(voce, n_usato)
    if curva is not None:
        scelta = max(range(N_MIN, N_MAX + 1),
                     key=lambda n: _resa_curva(curva[:n], costo))
        dettaglio = "curva " + " ".join(f"{x:.2f}" for x in curva)
    else:
        p = probabilita_token(voce["accettate"] / voce["bozze"], n_usato)
        scelta = max(range(N_MIN, N_MAX + 1), key=lambda n: resa(p, n, costo))
        dettaglio = f"accettazione per token {p:.2f}"
    if scelta != predefinito:
        log.info("[spec] %s su %s: %s, bozza %d invece di %d",
                 modello, runtime, dettaglio, scelta, predefinito)
    return scelta


def stato(modello: str, runtime: str) -> Optional[Dict[str, Any]]:
    """Lo storico grezzo, per la diagnosi."""
    return _leggi(_file(modello, runtime)) or None
