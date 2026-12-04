"""Esegue i banchi dell'agente con un modello vero e ne fa il rapporto.

Uso:
    python -m tools.banchi_agente --banco tutti --ripetizioni 3 --model sigma
    python -m tools.banchi_agente --banco registro --confronta var/banchi_agente/<run>/rapporto.json
    python -m tools.banchi_agente --solo-prepara --banco magazzino   # prepara e verifica, niente modello

Ogni ripetizione gira in una cartella sua sotto var/banchi_agente/<data-ora>/,
con gli eventi della CLI, lo stderr e il giudizio. Il rapporto finale sta li'
accanto (rapporto.json) e l'ultima riga dell'output e' sempre SIGMA-CHECK.

Non va lanciato mentre il server di sviluppo e' attivo sulla porta 8000: il
modello e la GPU sono gli stessi, e le misure non varrebbero niente.
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.logger import get_logger
from core.paths import var_dir
from tools.banchi_agente.banchi import BANCHI, Banco
from tools.banchi_agente.misure import leggi_eventi, media, misure_del_run

log = get_logger("banchi_agente")

RADICE_REPO = Path(__file__).resolve().parents[2]
#: Un run oltre questo tempo e' bloccato, non lento.
TIMEOUT_RUN_S = 2400
#: Le grandezze riportate in media nel rapporto e nel confronto.
CAMPI_MEDI = ("turni", "durata_s", "ttft_s", "rielaborati_token", "prompt_massimo")


def _porta_occupata(porta: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        return s.connect_ex(("127.0.0.1", porta)) == 0


def esegui_ripetizione(banco: Banco, cartella: Path, seme: int, args: argparse.Namespace) -> Dict[str, Any]:
    """Prepara, fa girare l'agente, giudica. Ritorna giudizio e misure."""
    ws = cartella / "ws"
    ws.mkdir(parents=True)
    stato = banco.prepara(ws, seme)
    (cartella / "stato.json").write_text(json.dumps(stato, ensure_ascii=False), encoding="utf-8")
    esito: Dict[str, Any] = {"banco": banco.nome, "seme": seme, "cartella": str(cartella)}

    if args.solo_prepara:
        esito["giudizio"] = banco.verifica(ws, stato)
        return esito

    comando = [sys.executable, "-m", "core.harness.cli", "--workspace", str(ws),
               "--provider", args.provider, "--model", args.model,
               "--max-turns", str(args.max_turni or banco.max_turni), "--json",
               "--goal", banco.obiettivo]
    inizio = time.monotonic()
    with open(cartella / "eventi.jsonl", "w", encoding="utf-8") as out, \
            open(cartella / "stderr.log", "w", encoding="utf-8") as err:
        try:
            r = subprocess.run(comando, cwd=RADICE_REPO, stdout=out, stderr=err, timeout=TIMEOUT_RUN_S)
            esito["uscita"] = r.returncode
        except subprocess.TimeoutExpired:
            esito["uscita"] = "timeout"
            log.warning("[Banchi] %s seme %d oltre %d s", banco.nome, seme, TIMEOUT_RUN_S)
    esito["orologio_s"] = round(time.monotonic() - inizio, 1)
    esito["misure"] = misure_del_run(leggi_eventi(cartella / "eventi.jsonl"))
    esito["giudizio"] = banco.verifica(ws, stato)
    (cartella / "esito.json").write_text(json.dumps(esito, ensure_ascii=False, indent=1), encoding="utf-8")
    return esito


def riassumi(esiti: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Per banco: quante ripetizioni passano e le medie delle misure."""
    per_banco: Dict[str, Dict[str, Any]] = {}
    for nome in dict.fromkeys(e["banco"] for e in esiti):
        suoi = [e for e in esiti if e["banco"] == nome]
        misurati = [e["misure"] for e in suoi if (e.get("misure") or {}).get("metriche")]
        voce: Dict[str, Any] = {
            "ripetizioni": len(suoi),
            "passati": sum(1 for e in suoi if e["giudizio"].get("passa")),
        }
        for campo in CAMPI_MEDI:
            voce[campo] = media([float(m[campo]) for m in misurati])
        per_banco[nome] = voce
    return per_banco


def _riga(nome: str, v: Dict[str, Any], prima: Optional[Dict[str, Any]] = None) -> str:
    def cella(campo: str, fmt: str) -> str:
        testo = fmt % v[campo]
        if prima and campo in prima and prima[campo]:
            delta = (v[campo] - prima[campo]) / prima[campo] * 100
            testo += " (%+.0f%%)" % delta
        return testo
    return ("%-10s %d/%d  turni %s  durata %s s  TTFT %s s  rielaborati %s  prompt max %s" % (
        nome, v["passati"], v["ripetizioni"], cella("turni", "%.1f"), cella("durata_s", "%.0f"),
        cella("ttft_s", "%.0f"), cella("rielaborati_token", "%.0f"), cella("prompt_massimo", "%.0f")))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Banchi di collaudo dell'agente.")
    parser.add_argument("--banco", default="tutti", choices=["tutti", *BANCHI])
    parser.add_argument("--ripetizioni", type=int, default=1)
    parser.add_argument("--seme", type=int, default=1, help="seme della prima ripetizione")
    parser.add_argument("--model", default="sigma")
    parser.add_argument("--provider", default="sigma_engine")
    parser.add_argument("--max-turni", type=int, default=0, help="0: quelli del banco")
    parser.add_argument("--confronta", type=Path, help="un rapporto.json precedente")
    parser.add_argument("--solo-prepara", action="store_true",
                        help="prepara e giudica lo spazio intatto, senza modello")
    args = parser.parse_args(argv)

    if not args.solo_prepara and _porta_occupata(8000):
        print("La porta 8000 e' occupata: ferma il server di sviluppo prima dei banchi.")
        print('SIGMA-CHECK {"check": "banchi_agente", "checked": 0, "problems": 1}')
        return 2

    radice = Path(var_dir()) / "banchi_agente" / time.strftime("%Y%m%d-%H%M%S")
    banchi = list(BANCHI.values()) if args.banco == "tutti" else [BANCHI[args.banco]]
    esiti = []
    for banco in banchi:
        for i in range(max(1, args.ripetizioni)):
            seme = args.seme + i
            cartella = radice / f"{banco.nome}_{seme}"
            print(f"[{banco.nome} seme {seme}] ...", flush=True)
            esito = esegui_ripetizione(banco, cartella, seme, args)
            esiti.append(esito)
            m = esito.get("misure") or {}
            print(f"[{banco.nome} seme {seme}] passa={esito['giudizio'].get('passa')} "
                  f"turni={m.get('turni')} durata={m.get('durata_s')} s "
                  f"rielaborati={m.get('rielaborati_token')} cache persa ai turni {m.get('cache_persa_ai_turni')}",
                  flush=True)

    riepilogo = riassumi(esiti)
    rapporto = {"modello": args.model, "provider": args.provider, "quando": time.strftime("%Y-%m-%d %H:%M"),
                "solo_prepara": args.solo_prepara, "banchi": riepilogo, "esiti": esiti}
    radice.mkdir(parents=True, exist_ok=True)
    (radice / "rapporto.json").write_text(json.dumps(rapporto, ensure_ascii=False, indent=1), encoding="utf-8")

    precedente: Dict[str, Any] = {}
    if args.confronta:
        try:
            precedente = json.loads(args.confronta.read_text(encoding="utf-8")).get("banchi") or {}
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Confronto impossibile con {args.confronta}: {exc}")
    print(f"\nRapporto: {radice / 'rapporto.json'}")
    for nome, voce in riepilogo.items():
        print(_riga(nome, voce, precedente.get(nome)))

    falliti = sum(v["ripetizioni"] - v["passati"] for v in riepilogo.values())
    print("SIGMA-CHECK " + json.dumps({"check": "banchi_agente", "checked": len(esiti), "problems": falliti}))
    return 0 if falliti == 0 or args.solo_prepara else 1


if __name__ == "__main__":
    sys.exit(main())
