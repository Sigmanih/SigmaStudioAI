"""Le misure di un run dell'agente, lette dagli eventi della CLI (`--json`).

Il numero che conta per il tempo al primo token e' `rielaborati`: i token del
prompt che il server ha dovuto valutare di nuovo perche' il prefisso in cache
non combaciava. Il TTFT dipende anche dal carico della macchina, questo no:
due run con lo stesso transcript lo danno uguale.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

#: Un turno che riusa meno di questa quota del prompt ha perso la cache.
QUOTA_RIUSO_COLPITO = 0.5


def leggi_eventi(percorso: Path) -> List[Dict[str, Any]]:
    eventi = []
    if not percorso.is_file():
        return eventi
    for riga in percorso.read_text(encoding="utf-8", errors="replace").splitlines():
        riga = riga.strip()
        if not riga:
            continue
        try:
            evento = json.loads(riga)
        except json.JSONDecodeError:
            continue
        if isinstance(evento, dict):
            eventi.append(evento)
    return eventi


def misure_del_run(eventi: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Turni, durata, TTFT e token rielaborati di un run; vuoto se il run non ha chiuso le metriche."""
    eventi = list(eventi)
    metriche = next((e for e in reversed(eventi) if e.get("type") == "run_metrics"), None)
    if metriche is None:
        return {"metriche": False}
    # Le righe senza numero di turno sono passaggi di servizio (letture tenute,
    # sintesi): non hanno un prompt dell'agente da misurare.
    turni = [r for r in metriche.get("turns_detail") or []
             if isinstance(r, dict) and r.get("turn") is not None]
    prompt = sum(int(r.get("prompt_tokens") or 0) for r in turni)
    riusati = sum(int(r.get("reuse_tokens") or 0) for r in turni)
    persi = [int(r["turn"]) for r in turni[1:]
             if int(r.get("prompt_tokens") or 0) > 0
             and int(r.get("reuse_tokens") or 0) < QUOTA_RIUSO_COLPITO * int(r["prompt_tokens"])]
    return {
        "metriche": True,
        "chiuso": bool(metriche.get("goal_reached")),
        "turni": int(metriche.get("turns") or 0),
        "durata_s": round(float(metriche.get("elapsed_s") or 0.0), 1),
        "ttft_s": round(sum(float(r.get("ttft_ms") or 0.0) for r in turni) / 1000, 1),
        "prompt_token": prompt,
        "riusati_token": riusati,
        "rielaborati_token": prompt - riusati,
        "prompt_massimo": max((int(r.get("prompt_tokens") or 0) for r in turni), default=0),
        "cache_persa_ai_turni": persi,
        # Dal 4/12 il loop scrive per turno quanti messaggi ha sfrattato: prima no, e manca.
        "turni_con_sfratto": [int(r["turn"]) for r in turni if r.get("sfrattati")],
        "token_generati": int(metriche.get("generated_tokens") or 0),
    }


def media(valori: List[float]) -> float:
    return round(sum(valori) / len(valori), 1) if valori else 0.0
