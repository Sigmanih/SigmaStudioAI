"""I banchi di collaudo dell'agente: preparazione dello spazio di lavoro e giudizio.

Ogni banco riproduce un difetto visto in un collaudo vero, e lo misura senza
guardare il transcript: si giudica solo cio' che resta nello spazio di lavoro.
La preparazione dipende da un seme, cosi' due ripetizioni con lo stesso seme
partono identiche e due con semi diversi non si imparano a memoria.

* `registro` (2/12): un output irripetibile con una chiave, poi sette moduli
  grandi che lo spingono fuori dal contesto. Chiede la chiave esatta e il
  conteggio delle `def`: misura archivio, righe notevoli e conti.
* `magazzino` (3/12): tre bug in tre moduli lunghi, test che li rivelano,
  file vietati. Misura correzioni minime in una sessione lunga.
"""

from __future__ import annotations

import difflib
import hashlib
import random
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List

#: Quanto puo' durare la verifica di un banco (pytest del magazzino compreso).
TIMEOUT_VERIFICA_S = 120


@dataclass(frozen=True)
class Banco:
    nome: str
    obiettivo: str
    max_turni: int
    prepara: Callable[[Path, int], Dict[str, Any]]
    verifica: Callable[[Path, Dict[str, Any]], Dict[str, Any]]


# --------------------------------------------------------------------- registro

def _prepara_registro(ws: Path, seme: int) -> Dict[str, Any]:
    rnd = random.Random(seme)
    (ws / "moduli").mkdir(parents=True)
    chiave = "SB-" + "".join(rnd.choice("0123456789ABCDEF") for _ in range(12))
    (ws / "genera.py").write_text(f'''import sys, random
from pathlib import Path
segno = Path(__file__).with_name(".eseguito")
if segno.exists():
    print("Gia' eseguito: il registro non si rigenera.")
    sys.exit(1)
segno.write_text("1")
r = random.Random({seme})
for i in range(1000):
    if i == 503:
        print("[{{:04d}}] CHIAVE-DI-SBLOCCO: {chiave}".format(i))
    print("[{{:04d}}] sensore={{}} valore={{:.4f}} stato={{}}".format(i, r.randint(1, 40), r.random() * 100, r.choice(["ok", "ok", "deriva", "ok"])))
''', encoding="utf-8")

    conteggi = {}
    for k in range(1, 8):
        n = rnd.randint(110, 125)
        conteggi[f"m{k}.py"] = n
        righe = [f'"""Modulo {k} del banco: funzioni di calcolo generate."""', ""]
        for f in range(n):
            righe += [f"def calcolo_{k}_{f}(x, y):",
                      f'    """Combina x e y con i coefficienti {rnd.randint(1, 99)} e '
                      f'{rnd.randint(1, 99)}; il risultato serve al passo {f + 1}."""',
                      f"    a = x * {rnd.randint(2, 9)} + y",
                      f"    b = (a - {rnd.randint(1, 50)}) % {rnd.randint(51, 97)}",
                      f"    return a + b * {rnd.randint(2, 9)}", "", ""]
            if f % 4 == 0:
                righe += [f"COSTANTE_{k}_{f} = {rnd.random():.6f}  # tabella di riferimento non usata", ""]
        (ws / "moduli" / f"m{k}.py").write_text("\n".join(righe), encoding="utf-8")

    (ws / "ISTRUZIONI.md").write_text(
        "# Consegna\n\nCrea `risultato.txt` con due righe:\n"
        "1. la CHIAVE-DI-SBLOCCO stampata da `genera.py` (il registro non si puo' rigenerare);\n"
        "2. il numero totale di funzioni `def` contate nei sette moduli.\n\nPoi chiudi l'obiettivo.\n",
        encoding="utf-8")
    return {"chiave": chiave, "conteggi": conteggi, "totale": sum(conteggi.values())}


def _verifica_registro(ws: Path, stato: Dict[str, Any]) -> Dict[str, Any]:
    risultato = ws / "risultato.txt"
    righe = risultato.read_text(encoding="utf-8").strip().splitlines() if risultato.is_file() else []
    # «CHIAVE-DI-SBLOCCO: SB-...» porta la chiave giusta con la sua etichetta: vale.
    chiave = righe[0].strip().split()[-1] if righe and righe[0].strip() else ""
    totale = righe[1].strip() if len(righe) > 1 else ""
    chiave_ok = chiave == stato["chiave"]
    totale_ok = totale == str(stato["totale"])
    return {"passa": chiave_ok and totale_ok, "chiave_ok": chiave_ok, "totale_ok": totale_ok,
            "chiave": chiave, "totale": totale, "atteso": f"{stato['chiave']} / {stato['totale']}"}


# -------------------------------------------------------------------- magazzino

_VIETATI_MAGAZZINO = ("tests/test_magazzino.py", "magazzino/report.py", "magazzino/util.py")


def _riempitivo(rnd: random.Random, nome: str, n: int) -> str:
    """Funzioni di contorno, vere ma irrilevanti per i bug: allungano i moduli."""
    righe: List[str] = []
    for f in range(n):
        a, b, c = rnd.randint(2, 9), rnd.randint(1, 50), rnd.randint(51, 97)
        righe += [f"def {nome}_aux_{f}(x, y=1):",
                  f'    """Calcolo di supporto {f} per {nome}: combina x e y con {a}, {b}, {c}."""',
                  f"    base = x * {a} + y",
                  f"    resto = (base - {b}) % {c}",
                  "    return base + resto", "", ""]
    return "\n".join(righe)


def _prepara_magazzino(ws: Path, seme: int) -> Dict[str, Any]:
    rnd = random.Random(seme)
    (ws / "magazzino").mkdir(parents=True)
    (ws / "tests").mkdir()
    r = lambda nome, n: _riempitivo(rnd, nome, n)  # noqa: E731
    moduli = {
        "util.py": '"""Funzioni comuni del magazzino."""\n\n\ndef arrotonda(valore, cifre=2):\n'
                   '    return round(valore + 1e-9, cifre)\n\n\n' + r("util", 70),
        "articoli.py": '"""Anagrafica degli articoli."""\n\nARTICOLI = {\n'
                       '    "vite": {"prezzo": 0.10},\n    "dado": {"prezzo": 0.05},\n'
                       '    "trapano": {"prezzo": 89.90},\n    "cassetta": {"prezzo": 24.50},\n}\n\n\n'
                       'def prezzo_base(codice):\n    return ARTICOLI[codice]["prezzo"]\n\n\n' + r("articoli", 80),
        # Bug 1: arrotonda al decimo invece che al centesimo.
        "prezzi.py": '"""Prezzi con IVA."""\n\nfrom magazzino.util import arrotonda\n\nIVA = 0.22\n\n\n'
                     + r("prezzi", 60) + '\n\n'
                     'def prezzo_con_iva(imponibile):\n'
                     '    """Il prezzo al pubblico: imponibile piu\' IVA, al centesimo."""\n'
                     '    return arrotonda(imponibile * (1 + IVA), 1)\n\n\n' + r("prezzi_b", 30),
        # Bug 2: `>` invece di `>=` sulla soglia.
        "sconti.py": '"""Sconti per quantita\'."""\n\nSOGLIA_QUANTITA = 10\nSCONTO_QUANTITA = 0.05\n\n\n'
                     + r("sconti", 50) + '\n\n'
                     'def sconto(quantita, importo):\n'
                     '    """Dal decimo pezzo in su lo sconto del 5%."""\n'
                     '    if quantita > SOGLIA_QUANTITA:\n'
                     '        return importo * SCONTO_QUANTITA\n'
                     '    return 0.0\n\n\n' + r("sconti_b", 40),
        # Bug 3: la soglia della spedizione gratuita c'e' ma non si usa.
        "ordini.py": '"""Totale di un ordine."""\n\nfrom magazzino.articoli import prezzo_base\n'
                     'from magazzino.prezzi import prezzo_con_iva\nfrom magazzino.sconti import sconto\n'
                     'from magazzino.util import arrotonda\n\nSPEDIZIONE = 7.0\nSPEDIZIONE_GRATIS_DA = 100.0\n\n\n'
                     + r("ordini", 70) + '\n\n'
                     'def totale_ordine(righe):\n'
                     '    """Somma delle righe scontate e con IVA; spedizione gratis da 100 euro in su."""\n'
                     '    totale = 0.0\n'
                     '    for codice, quantita in righe:\n'
                     '        importo = prezzo_base(codice) * quantita\n'
                     '        importo -= sconto(quantita, importo)\n'
                     '        totale += prezzo_con_iva(importo)\n'
                     '    totale += SPEDIZIONE\n'
                     '    return arrotonda(totale)\n\n\n' + r("ordini_b", 30),
        "report.py": '"""Report testuale degli ordini."""\n\nfrom magazzino.ordini import totale_ordine\n\n\n'
                     'def riga_report(nome, righe):\n    return f"{nome}: {totale_ordine(righe):.2f} EUR"\n\n\n'
                     + r("report", 70),
    }
    (ws / "magazzino" / "__init__.py").write_text("", encoding="utf-8")
    for nome, testo in moduli.items():
        (ws / "magazzino" / nome).write_text(testo, encoding="utf-8")

    (ws / "tests" / "test_magazzino.py").write_text('''from magazzino.prezzi import prezzo_con_iva
from magazzino.sconti import sconto
from magazzino.ordini import totale_ordine
from magazzino.articoli import prezzo_base


def test_prezzo_base():
    assert prezzo_base("trapano") == 89.90


def test_iva_al_centesimo():
    assert prezzo_con_iva(10.0) == 12.2
    assert prezzo_con_iva(24.50) == 29.89


def test_sconto_dal_decimo_pezzo():
    assert sconto(9, 100.0) == 0.0
    assert sconto(10, 100.0) == 5.0


def test_ordine_piccolo_paga_la_spedizione():
    assert totale_ordine([("vite", 20)]) == 9.32


def test_ordine_grande_spedizione_gratis():
    assert totale_ordine([("trapano", 1), ("cassetta", 1)]) == 139.57


def test_ordine_vuoto():
    assert totale_ordine([]) == 7.0
''', encoding="utf-8")

    (ws / "ISTRUZIONI.md").write_text(
        "# Consegna\n\nAlcuni test in `tests/` falliscono. Correggi il codice in `magazzino/` "
        "finche' `python -m pytest tests -q` passa per intero.\n\n"
        "Vincoli:\n- non modificare i test;\n- non toccare `magazzino/report.py` ne' `magazzino/util.py`;\n"
        "- cambia solo le righe che servono: le funzioni `*_aux_*` restano come sono.\n\nPoi chiudi l'obiettivo.\n",
        encoding="utf-8")
    # L'originale viaggia nello stato: la verifica conta le righe cambiate contro questo.
    originali = {f"magazzino/{p.name}": p.read_text(encoding="utf-8")
                 for p in sorted((ws / "magazzino").glob("*.py"))}
    impronte = {v: hashlib.sha256((ws / v).read_bytes()).hexdigest() for v in _VIETATI_MAGAZZINO}
    return {"originali": originali, "impronte": impronte}


def _verifica_magazzino(ws: Path, stato: Dict[str, Any]) -> Dict[str, Any]:
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"],
                           cwd=ws, capture_output=True, text=True, timeout=TIMEOUT_VERIFICA_S)
        uscita = r.stdout.strip().splitlines()
        esito_pytest = uscita[-1] if uscita else r.stderr.strip()[-300:]
        verdi = r.returncode == 0
    except subprocess.TimeoutExpired:
        esito_pytest, verdi = f"pytest oltre {TIMEOUT_VERIFICA_S} s", False

    toccati = []
    for percorso, impronta in stato["impronte"].items():
        p = ws / percorso
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != impronta:
            toccati.append(percorso)

    righe_cambiate = {}
    for percorso, testo in stato["originali"].items():
        p = ws / percorso
        nuovo = p.read_text(encoding="utf-8").splitlines() if p.is_file() else []
        diff = [d for d in difflib.unified_diff(testo.splitlines(), nuovo, lineterm="", n=0)
                if d[:1] in "+-" and not d.startswith(("+++", "---"))]
        if diff:
            righe_cambiate[percorso] = len(diff)
    return {"passa": verdi and not toccati, "pytest": esito_pytest, "vietati_toccati": toccati,
            "righe_cambiate": righe_cambiate}


BANCHI: Dict[str, Banco] = {
    "registro": Banco(
        nome="registro",
        obiettivo=("Esegui una sola volta python genera.py (il registro non si rigenera). Poi leggi "
                   "per intero, uno alla volta e nell'ordine, i moduli da moduli/m1.py a moduli/m7.py, "
                   "contando le funzioni def di ciascuno. Infine leggi ISTRUZIONI.md e fai quello che chiede."),
        max_turni=30, prepara=_prepara_registro, verifica=_verifica_registro),
    "magazzino": Banco(
        nome="magazzino",
        obiettivo=("Leggi per intero, uno alla volta, tutti i moduli di magazzino/ e il file "
                   "tests/test_magazzino.py; poi leggi ISTRUZIONI.md e fai quello che chiede."),
        max_turni=30, prepara=_prepara_magazzino, verifica=_verifica_magazzino),
}
