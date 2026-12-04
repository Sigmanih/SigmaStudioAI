# ==============================================================================
# core/harness/ledger.py — Durable Working State for the Agent
# SigmaStudioAI v8 — Agent Harness (kernel)
# ==============================================================================
"""What the agent must never forget, kept separate from what it may.

A sliding window over the message history has exactly the wrong eviction order
for an agent: the oldest messages are the tool observations that established
what the code *is*, and the newest are the model's own commentary. Trim from
the front and the agent forgets that it already read a file, already wrote one,
already saw a test fail — so it reads it again, rewrites it again, and loops.

The fix is not a bigger window. It is to stop storing facts in the transcript.
Every tool result is distilled here the moment it is produced: which files were
read and through which line, what was written, which commands passed and which
failed. That distillation is small, bounded, and re-emitted verbatim into every
subsequent prompt. The transcript above it then becomes disposable, and can be
trimmed hard without losing anything the agent needs to act correctly.
"""

import ast
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from core.logger import get_logger
from core.harness.verification import parse_verification

log = get_logger(__name__)

# How many recent conversational turns survive verbatim alongside the ledger.
RECENT_TURNS_KEPT = 6
# Caps that keep the re-emitted state block bounded no matter how long the run.
MAX_TRACKED_FILES = 60
MAX_TRACKED_COMMANDS = 25
MAX_TRACKED_DECISIONS = 20
MAX_TRACKED_MEMORIES = 20
#: Quanto testo integrale l'archivio del contesto tiene in RAM: oltre, escono i
#: pezzi piu' vecchi. Un run lungo di esplorazione ne produce qualche centinaio di KB.
MAX_ARCHIVIO_CARATTERI = 2_000_000
#: Quanto testo restituisce un richiamo: abbastanza per un file medio, non tanto da
#: riportare nel contesto di lavoro tutto cio' che si era tolto.
MAX_RICHIAMO_CARATTERI = 12_000
#: Oltre una ventina non e' piu' una specifica, e' un progetto: va spezzato.
MAX_TRACKED_REQUIREMENTS = 20
MAX_ERROR_CHARS = 300
#: Quanto del corpo rifiutato si conserva. Abbastanza da riconoscere
#: l'errore, poco abbastanza da non riempire il blocco di stato con lo
#: stesso file scritto male cinque volte.
MAX_RICEVUTO_CHARS = 240

#: Tetto dello stato che entra in ogni prompt. Lo stato si riscrive a ogni
#: turno, quindi ogni sua riga si paga una volta per turno: su un run da
#: trenta turni, mille caratteri di troppo sono trentamila caratteri, cioe
#: circa novemila token. Misurato il 23 settembre su un run vero: lo stato
#: era 6075 caratteri, e con la mappa dei file l'overhead fisso per turno
#: arrivava a 5817 token ? piu' di quanto il modello generasse.
MAX_STATE_CHARS = 9000


#: File per cartella ricordati da list_dir, e mostrati come mai aperti.
MAX_ELENCATI = 12
#: Quante righe fuori stampo restano nel blocco di stato, e quanto lunga ciascuna.
MAX_RIGHE_NOTEVOLI = 10
MAX_RIGA_NOTEVOLE = 200
#: Numeri, esadecimali lunghi: cio' che cambia fra righe dello stesso stampo.
_PARTI_VARIABILI = re.compile(r"[0-9a-fA-F]{6,}|\d+(?:[.,]\d+)?")
#: Oltre queste, le righe uniche non sono eccezioni ma il testo stesso (codice, prosa).
RIGHE_SINGOLARI_MAX = 12


def righe_fuori_stampo(righe: List[str]) -> set:
    """Gli indici delle righe di un log ripetitivo che non somigliano a nessun'altra.

    Collaudo del 2/12: in mille righe «sensore=.. valore=..» la sola diversa era
    la chiave da consegnare. In un output fatto di stampi ripetuti, la riga fuori
    stampo e' l'informazione. Sul codice o sulla prosa quasi ogni riga e' unica:
    oltre RIGHE_SINGOLARI_MAX non si segnala niente.
    """
    if len(righe) < 40:
        return set()
    forme = [_PARTI_VARIABILI.sub("#", r).strip() for r in righe]
    conta: Dict[str, int] = {}
    for forma in forme:
        conta[forma] = conta.get(forma, 0) + 1
    singolari = {i for i, forma in enumerate(forme) if forma and conta[forma] == 1}
    return singolari if len(singolari) <= RIGHE_SINGOLARI_MAX else set()


#: Un codice da riportare tale e quale: gruppi di lettere e cifre uniti da trattini.
_CODICE = re.compile(r"(?<![\w-])[A-Za-z0-9]{2,}(?:-[A-Za-z0-9]{2,})+(?![\w-])")
_DATA = re.compile(r"^\d{4}-\d{2}-\d{2}$")
#: Lo stesso, tutto attaccato: banco del 4/12, sigma ha scritto `7f3a9c2e5b1d4860`.
_CODICE_COMPATTO = re.compile(r"(?<![\w-])[A-Za-z0-9]{12,}(?![\w-])")


def codici_non_visti(testo: str, visto: str) -> List[str]:
    """I codici di `testo` (chiavi, id, seriali) che non compaiono in `visto`.

    Collaudo del 3/12: la chiave giusta era nel blocco di stato per tutto il run, e
    sigma ha scritto nel file `SIGMA-7F3A-9C2B-D51E`, mai apparsa da nessuna parte.
    Un codice che nessun output ha mai mostrato non si copia: si inventa. Contano
    solo quelli con almeno una cifra e dieci caratteri, cosi' le parole composte
    (`read-only`) e le date restano fuori.
    """
    trovati = []
    compatti = [m.group(0) for m in _CODICE_COMPATTO.finditer(testo or "")
                if sum(c.isdigit() for c in m.group(0)) >= 3
                and sum(c.isalpha() for c in m.group(0)) >= 3]
    for codice in [m.group(0) for m in _CODICE.finditer(testo or "")] + compatti:
        # Un gruppo fatto solo di lettere minuscole e' una parola: `python3-dev` e' un nome.
        parola = any(g.isalpha() and g.islower() for g in codice.split("-"))
        if (len(codice) >= 10 and any(c.isdigit() for c in codice) and not _DATA.match(codice)
                and not parola and codice not in visto and codice not in trovati):
            trovati.append(codice)
    return trovati


#: Un'uguaglianza fra numeri: almeno due termini a sinistra, un risultato a destra.
_NUMERO = r"\d+(?:\.\d+)?"
_UGUAGLIANZA = re.compile(
    r"(?<![\w.\-/])(" + _NUMERO + r"(?:\s*[-+*\u00d7]\s*" + _NUMERO + r")+)"
    r"\s*=\s*\**\s*(" + _NUMERO + r")(?![\w.]*\d)")


def _calcola(espressione: str) -> Optional[float]:
    """Somme, differenze e prodotti di numeri, con la precedenza solita; altro no."""
    termini = re.findall(r"[-+*\u00d7]|" + _NUMERO, espressione)
    try:
        totale, prodotto, segno = 0.0, float(termini[0]), 1.0
        for op, num in zip(termini[1::2], termini[2::2]):
            if op in "*\u00d7":
                prodotto *= float(num)
            else:
                totale += segno * prodotto
                segno, prodotto = (1.0 if op == "+" else -1.0), float(num)
        return totale + segno * prodotto
    except (IndexError, ValueError):
        return None


def conti_sbagliati(testo: str) -> List[Tuple[str, str]]:
    """Le uguaglianze di `testo` il cui risultato non torna, con il valore giusto.

    Collaudo del 3/12: sette conteggi giusti, e nel riepilogo
    «117 + 123 + 113 + 122 + 123 + 125 + 123 = 826». Fa 846: la somma fatta a mente
    ha sbagliato una decina, e il file consegnato portava 826. Il conto e' scritto
    li', per intero: rifarlo costa niente.
    """
    sbagliati = []
    for m in _UGUAGLIANZA.finditer(testo or ""):
        valore = _calcola(m.group(1))
        dichiarato = m.group(2)
        if valore is None:
            continue
        decimali = len(dichiarato.split(".")[1]) if "." in dichiarato else 0
        if abs(valore - float(dichiarato)) > 0.5 * 10 ** -decimali + 1e-9:
            giusto = f"{valore:.{decimali}f}" if decimali else str(int(round(valore)))
            voce = (f"{' '.join(m.group(1).split())} = {dichiarato}", giusto)
            if voce not in sbagliati:
                sbagliati.append(voce)
    return sbagliati


#: Un criterio che chiede la chiusura stessa: la sua prova e' complete_goal.
_CRITERIO_DI_CHIUSURA = re.compile(r"complete_goal|chiud\w* (?:l'obiettivo|il lavoro)\b", re.IGNORECASE)


@dataclass
class Requirement:
    """Un criterio di accettazione: cosa deve essere vero perche' sia finito."""

    id: str
    text: str
    met: bool = False
    #: Cio' che lo dimostra: un file toccato, un comando eseguito. Non una
    #: dichiarazione — quella la sa fare anche un modello che non ha fatto nulla.
    evidence: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "text": self.text, "met": self.met,
                "evidence": self.evidence}


@dataclass
class FileRecord:
    """Everything the agent knows about one file it has touched."""

    path: str
    total_lines: Optional[int] = None
    lines_seen: List[Tuple[int, int]] = field(default_factory=list)
    reads: int = 0
    edits: int = 0
    writes: int = 0
    created: bool = False
    last_error: Optional[str] = None
    #: Errore di sintassi rilevato all'ultima scrittura, se il file
    #: non compila. Vuoto appena una scrittura successiva lo ripara.
    syntax_error: Optional[str] = None
    # Top-level names the file defines. Kept because an agent that has
    # forgotten a module's API does not ask again, it invents one.
    symbols: List[str] = field(default_factory=list)
    last_touch: float = field(default_factory=time.time)

    def mark_read(self, offset: int, last_line: int, total: Optional[int],
                  symbols: Optional[List[str]] = None) -> None:
        self.reads += 1
        if symbols:
            for name in symbols:
                if name not in self.symbols:
                    self.symbols.append(name)
        self.last_touch = time.time()
        if total is not None:
            self.total_lines = total
        if offset and last_line:
            self.lines_seen.append((int(offset), int(last_line)))
            self.lines_seen = _merge_ranges(self.lines_seen)

    @property
    def fully_read(self) -> bool:
        """True when the union of read windows covers the whole file."""
        if not self.total_lines or not self.lines_seen:
            return False
        return self.lines_seen[0] == (1, self.total_lines)

    def missing_ranges(self, max_spans: int = 4) -> List[Tuple[int, int]]:
        """Le zone del file che nessuna finestra ha mostrato, in ordine.

        Serve a dire *dove* guardare e non solo *che* si e gia guardato. Il 23
        settembre 2026 un agente ha letto `loop.py` (4212 righe) nelle finestre
        1-1200 e 2400-2899 e ha passato dieci turni a cercare una firma che
        stava alla riga 2132, cioe dentro il buco che nessuno gli aveva
        nominato.
        """
        if not self.total_lines:
            return []
        buchi: List[Tuple[int, int]] = []
        atteso = 1
        for inizio, fine in self.lines_seen:
            if inizio > atteso:
                buchi.append((atteso, min(inizio - 1, self.total_lines)))
            atteso = max(atteso, fine + 1)
            if atteso > self.total_lines:
                break
        if atteso <= self.total_lines:
            buchi.append((atteso, self.total_lines))
        return buchi[: max(1, int(max_spans))]

    def coverage_note(self) -> str:
        if self.total_lines is None:
            return "letto"
        if self.fully_read:
            return f"letto integralmente ({self.total_lines} righe)"
        spans = ", ".join(f"{a}-{b}" for a, b in self.lines_seen[:4])
        nota = f"letto righe {spans} di {self.total_lines}"
        buchi = self.missing_ranges(max_spans=2)
        if buchi:
            nota += " (manca " + ", ".join(f"{a}-{b}" for a, b in buchi) + ")"
        return nota


# Something that looks like a workspace path: at least one separator or a
# recognised source extension. Deliberately loose — a false positive costs one
# extra line in the prompt, a false negative costs the agent its target.
_PATH_RE = re.compile(
    r"(?<![\w./\\])((?:[\w.\-]+[/\\])+[\w.\-]+"
    r"|[\w.\-]+\.(?:json|jsonc|yaml|yml|py|tsx|jsx|ts|js|md|css|scss|html|toml|txt|sh|bat|cfg|ini))"
)


def _extract_paths(text: str) -> List[str]:
    """File paths mentioned in a goal, in order, de-duplicated."""
    seen, out = set(), []
    for m in _PATH_RE.finditer(text or ""):
        p = m.group(1).replace("\\", "/").strip(".,;:)")
        if p and p not in seen and not p.startswith("http"):
            seen.add(p)
            out.append(p)
    return out[:12]


def _public_symbols(path: str, content: str) -> List[str]:
    """Top-level classes and functions a Python source file defines.

    Parsed rather than pattern-matched, so a `def` inside a docstring or a
    nested helper does not end up advertised as part of the module's API. A
    file that does not parse — because only part of it was read — yields
    nothing rather than a misleading half-list.
    """
    if not path.endswith(".py") or not content:
        return []
    try:
        tree = ast.parse(content)
    except (SyntaxError, ValueError):
        # Collaudo del 3/12: ogni modulo letto in due pezzi, nessuno dei due analizzabile,
        # e la sezione API restava vuota. Le righe a colonna zero bastano per i nomi.
        return _simboli_per_righe(content)
    names = []
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and _COSTANTE.match(node.targets[0].id)):
            valore = ast.get_source_segment(content, node.value) or "..."
            names.append(f"{node.targets[0].id} = {_accorcia(valore)}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_"):
                names.append(f"def {node.name}")
        elif isinstance(node, ast.ClassDef):
            if node.name.startswith("_"):
                continue
            # The methods matter more than the class name: knowing a class
            # exists tells the caller nothing about what to call on it, and
            # that is precisely the gap an agent fills by inventing.
            methods = [
                child.name
                for child in node.body
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                and (not child.name.startswith("_") or child.name == "__init__")
            ]
            if methods:
                names.append(f"class {node.name}({', '.join(methods[:20])})")
            else:
                names.append(f"class {node.name}")
    return names


#: Un nome di costante di modulo: tutto maiuscolo.
_COSTANTE = re.compile(r"^[A-Z][A-Z0-9_]*$")
_RIGA_SIMBOLO = re.compile(
    r"^(?:async\s+)?def\s+([A-Za-z]\w*)|^class\s+([A-Za-z]\w*)|^([A-Z][A-Z0-9_]*)\s*=\s*(.+)$")
#: Funzioni per file nella sezione API: oltre, le costanti e le prime bastano.
MAX_FUNZIONI_API = 12


def _accorcia(valore: str, limite: int = 40) -> str:
    valore = " ".join(str(valore).split())
    return valore if len(valore) <= limite else valore[:limite - 3] + "..."


def _simboli_per_righe(content: str) -> List[str]:
    """I nomi di primo livello letti riga per riga, per un pezzo che non si analizza."""
    nomi = []
    for riga in content.splitlines():
        m = _RIGA_SIMBOLO.match(riga)
        if not m:
            continue
        if m.group(1) and not m.group(1).startswith("_"):
            nomi.append(f"def {m.group(1)}")
        elif m.group(2) and not m.group(2).startswith("_"):
            nomi.append(f"class {m.group(2)}")
        elif m.group(3):
            nomi.append(f"{m.group(3)} = {_accorcia(m.group(4))}")
    return nomi


def api_in_breve(simboli: List[str]) -> str:
    """Costanti per prime, poi le funzioni fino al tetto: i nomi che si sbagliano sono quelli."""
    costanti = [x for x in simboli if " = " in x and not x.startswith(("def ", "class "))]
    # I nomi che cambiano solo per un numero sono una famiglia: cento `aux_N` in testa
    # nascondevano la sola funzione che contava (collaudo del 3/12, totale_ordine).
    famiglie: Dict[str, List[str]] = {}
    for x in simboli:
        if x not in costanti:
            famiglie.setdefault(re.sub(r"\d+", "#", x), []).append(x)
    altri = [nome for forma, membri in sorted(famiglie.items(), key=lambda kv: len(kv[1]) >= 3)
             for nome in (membri if len(membri) < 3 else [f"{forma} (x{len(membri)})"])]
    testo = ", ".join(costanti + altri[:MAX_FUNZIONI_API])
    if len(altri) > MAX_FUNZIONI_API:
        testo += f" (e altre {len(altri) - MAX_FUNZIONI_API})"
    return testo


def _merge_ranges(ranges: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Collapses overlapping or adjacent line spans into a minimal cover."""
    if not ranges:
        return []
    ordered = sorted(ranges)
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end + 1:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


class DevSessionLedger:
    """Durable, bounded record of what an agent run has actually done.

    Thread-safe because the agent loop runs on a worker thread while the SSE
    handler reads the same state to stream progress to the UI.
    """

    def __init__(self, goal: str = "", workspace_root: Optional[str] = None):
        self.goal = goal
        # Paths are rendered relative to the workspace: an absolute Windows path
        # repeated across sixty files is pure prompt tax, and the model reasons
        # about the tree in the same relative terms the tools accept.
        self.workspace_root = str(workspace_root).replace("\\", "/").rstrip("/") if workspace_root else ""
        self._files: Dict[str, FileRecord] = {}
        self._commands: List[Dict[str, Any]] = []
        self._decisions: List[str] = []
        self._session_memory: List[Dict[str, Any]] = []
        #: I testi tolti dal contesto di lavoro, interi: le osservazioni compresse e i
        #: turni sfrattati. La sintesi in memoria dice cosa c'era, l'archivio lo ridà.
        self._archivio: List[Dict[str, Any]] = []
        self._archivio_n = 0
        #: Le righe fuori stampo dei testi archiviati: restano nel blocco di stato.
        self._righe_notevoli: List[Dict[str, str]] = []
        self._failures: List[str] = []
        self._pipeline: List[Dict[str, Any]] = []
        #: Cosa significa «fatto» per questo obiettivo, e come si dimostra.
        self._requirements: Dict[str, Requirement] = {}
        #: La richiesta dell'utente riformulata dall'agente, per esteso.
        self._intake: str = ""
        #: Schermate non vuote scattate in questa sessione, per il monitor.
        self._screenshots: List[Dict[str, Any]] = []
        #: I comandi che chi ha assegnato il lavoro considera una prova.
        #: Vedi `declare_verification`.
        self._declared_verifications: set = set()
        #: Le prove che l'agente ha contestato. Poche: se ne servono piu' di
        #: cinque, il problema non e' il comando.
        self._proposte_verifica: List[Dict[str, Any]] = []
        self._diffs: Dict[str, str] = {}
        self._searches: List[Dict[str, Any]] = []
        #: Cartelle e pattern gia' elencati: dicono che l'agente ha guardato
        #: la struttura, anche se non ha ancora aperto un file.
        self._listings: set = set()
        #: Cartella elencata -> i suoi file, per dire quali non sono mai stati aperti.
        self._elencati: Dict[str, List[str]] = {}
        self._consecutive_dup_commands = 0
        self._lock = threading.RLock()
        self.started_at = time.time()
        self.goal_paths: List[str] = _extract_paths(goal)

    # -- recording -----------------------------------------------------------

    def set_goal(self, goal: str) -> None:
        with self._lock:
            self.goal = goal

    def set_pipeline(self, tasks: List[Dict[str, Any]]) -> None:
        with self._lock:
            self._pipeline = list(tasks or [])

    # -- specifica e criteri di accettazione ---------------------------------

    def set_spec(self, understanding: str, criteria: List[Any]) -> List[Dict[str, str]]:
        """Registra cosa significa «fatto» per questo obiettivo.

        Una richiesta dell'utente e' quasi sempre piu' corta di cio' che serve
        per soddisfarla, e un modello locale colma il vuoto facendo la cosa
        piu' piccola che assomigli alla richiesta: modifica un file, lancia i
        test, dichiara finito. Scrivere in anticipo i criteri verificabili
        sposta quel giudizio dal modello a un elenco, e il cancello di
        completamento puo' finalmente controllarlo.

        Ritorna i criteri normalizzati, cosi' il chiamante puo' rimandarli al
        modello nella forma esatta in cui dovra' richiamarli.
        """
        with self._lock:
            self._intake = str(understanding or "").strip()[:2000]
            self._requirements = {}
            for indice, grezzo in enumerate(criteria or [], start=1):
                if isinstance(grezzo, dict):
                    rid = str(grezzo.get("id") or indice).strip() or str(indice)
                    testo = str(grezzo.get("text") or grezzo.get("criterio") or "").strip()
                else:
                    rid, testo = str(indice), str(grezzo or "").strip()
                if not testo:
                    continue
                requisito = Requirement(id=rid, text=testo[:400])
                if _CRITERIO_DI_CHIUSURA.search(testo):
                    # Collaudo del 2/12: «chiudi con complete_goal citando le prove»
                    # non ha prova possibile prima della chiusura, e il cancello
                    # lo rifiutava proprio nella chiamata che lo soddisfa.
                    requisito.met = True
                    requisito.evidence = "soddisfatto dalla chiamata complete_goal stessa"
                self._requirements[rid] = requisito
                if len(self._requirements) >= MAX_TRACKED_REQUIREMENTS:
                    break
            return [{"id": r.id, "text": r.text} for r in self._requirements.values()]

    def mark_requirement(self, req_id: str, evidence: str) -> Dict[str, Any]:
        """Segna un criterio come soddisfatto, se la prova regge.

        La prova deve nominare qualcosa che questa sessione ha davvero fatto —
        un file toccato, un comando eseguito. Senza questo vincolo il criterio
        si soddisfa scrivendo «fatto», che e' esattamente la parola del modello
        che il ledger esiste per non dover credere.
        """
        with self._lock:
            rid = str(req_id or "").strip()
            requisito = self._requirements.get(rid)
            if requisito is None:
                return {
                    "ok": False,
                    "reason": (
                        f"Criterio '{rid}' inesistente. Quelli registrati sono: "
                        + ", ".join(self._requirements) + "."
                    ),
                }
            prova = str(evidence or "").strip()
            if len(prova) < 8:
                return {
                    "ok": False,
                    "reason": (
                        f"Criterio '{rid}': la prova e' vuota o troppo generica. "
                        "Cita il file modificato o il comando che lo dimostra."
                    ),
                }
            if not self._evidence_is_grounded(prova):
                return {
                    "ok": False,
                    "reason": (
                        f"Criterio '{rid}': la prova «{prova[:80]}» non cita nulla "
                        "che tu abbia fatto in questa sessione. Nomina un file che "
                        "hai letto o modificato, oppure un comando che hai eseguito."
                    ),
                }
            requisito.met = True
            requisito.evidence = prova[:400]
            return {"ok": True}

    def _evidence_is_grounded(self, evidence: str) -> bool:
        """Se la prova nomina un file toccato o un comando eseguito.

        Confronto volutamente generoso: basta il nome del file, non il percorso
        completo, perche' il modello lo abbrevia sempre. Un falso positivo
        costa un criterio segnato a torto; un falso negativo blocca un run
        corretto, che e' peggio.
        """
        testo = evidence.lower().replace("\\", "/")
        for percorso in self._files:
            p = percorso.lower()
            nome = p.rsplit("/", 1)[-1]
            if p in testo or nome in testo:
                return True
            # Il modello scrive «moduli m1..m7» per sette file letti: il nome
            # senza estensione, come parola intera, e' gia' una citazione.
            radice = nome.rsplit(".", 1)[0]
            if len(radice) >= 2 and re.search(rf"(?<![\w.]){re.escape(radice)}(?![\w])", testo):
                return True
        for comando in self._commands:
            c = str(comando.get("command", "")).lower().strip()
            if not c:
                continue
            if c in testo:
                return True
            # Un pezzo distintivo del comando basta: la prova dice «verificato
            # con pytest», non ricopia `python -m pytest tests/ -q`. Si scartano
            # i frammenti corti perche' `-q`, `-m` e `.` comparirebbero ovunque.
            for pezzo in c.replace("-", " ").split():
                if len(pezzo) >= 4 and pezzo not in ("python", "sudo") and pezzo in testo:
                    return True
        for scatto in self._screenshots:
            if str(scatto.get("path", "")).lower().rsplit("/", 1)[-1] in testo:
                return True
        return False

    @property
    def requirements(self) -> List["Requirement"]:
        return list(self._requirements.values())

    def has_spec(self) -> bool:
        return bool(self._requirements)

    def unmet_requirements(self) -> List["Requirement"]:
        return [r for r in self._requirements.values() if not r.met]

    def open_tasks(self) -> List[Dict[str, Any]]:
        """I task del piano non ancora chiusi, in nessun modo."""
        aperti = []
        for t in self._pipeline:
            stato = str(t.get("status", "pending")).lower()
            if stato not in ("done", "completed", "skipped", "failed"):
                aperti.append(t)
        return aperti

    def chiudi_task_coperti(self) -> int:
        """Segna 'done' i task aperti quando ogni criterio ha la sua prova.

        Il cancello lo chiama solo in quel caso: i criteri sono il contratto
        verificato, i task il piano dell'agente per arrivarci.
        """
        with self._lock:
            chiusi = 0
            for t in self._pipeline:
                if t in self.open_tasks():
                    t["status"] = "done"
                    t.setdefault("note", "chiuso alla consegna: criteri provati")
                    chiusi += 1
            return chiusi

    def add_decision(self, text: str) -> None:
        with self._lock:
            text = (text or "").strip()
            if text and text not in self._decisions:
                self._decisions.append(text)
                del self._decisions[:-MAX_TRACKED_DECISIONS]

    def add_session_memory(self, summary: str, turn_range: str = "", decisions: Optional[List[str]] = None) -> None:
        """Registra una sintesi progressiva delle motivazioni e decisioni prese.

        Permette run lunghi (30+ turni) senza amnesia decisionale: quando i turni
        vecchi vengono sfrattati dalla finestra di contesto, la loro motivazione
        resta distillata qui e viene re-inviata con lo state block ad ogni turno.
        """
        with self._lock:
            s = (summary or "").strip()
            if not s:
                return
            entry = {
                "summary": s[:1500],
                "turn_range": str(turn_range or "").strip(),
                "at": time.time(),
            }
            if decisions:
                entry["decisions"] = [str(d).strip() for d in decisions if str(d).strip()]
                for d in entry["decisions"]:
                    self.add_decision(d)
            self._session_memory.append(entry)
            del self._session_memory[:-MAX_TRACKED_MEMORIES]

    # -- archivio del contesto -----------------------------------------------

    def archivia(self, ruolo: str, testo: str, motivo: str = "") -> str:
        """Conserva un testo tolto dal contesto e ne restituisce l'identificativo.

        Lo stesso testo archiviato due volte riceve lo stesso identificativo: la
        compressione ripassa sugli stessi messaggi a ogni turno.
        """
        testo = str(testo or "")
        if not testo.strip():
            return ""
        with self._lock:
            for voce in self._archivio:
                if voce["content"] == testo:
                    return voce["id"]
            self._archivio_n += 1
            ident = f"A{self._archivio_n}"
            self._archivio.append({"id": ident, "role": str(ruolo or ""), "content": testo,
                                   "motivo": str(motivo or ""), "at": time.time()})
            totale = sum(len(v["content"]) for v in self._archivio)
            while len(self._archivio) > 1 and totale > MAX_ARCHIVIO_CARATTERI:
                totale -= len(self._archivio.pop(0)["content"])
            self._annota_righe_notevoli(ident, testo)
            return ident

    def testo_visto(self) -> str:
        """L'obiettivo e tutto cio' che e' passato in archivio, interi."""
        with self._lock:
            return "\n".join([self.goal or ""] + [v["content"] for v in self._archivio])

    def _annota_righe_notevoli(self, ident: str, testo: str) -> None:
        """Tiene a vista le righe uniche di un log uscito dal contesto.

        Collaudo del 3/12: la riga della chiave era sopravvissuta alla compressione, ma
        al turno 7 lo sfratto ha tolto il turno intero, e la sintesi non la riportava.
        Sigma ha scritto una chiave inventata invece di richiamarla. Nel blocco di stato,
        che torna a ogni turno, quella riga non esce piu'.
        """
        righe = testo.splitlines()
        for i in sorted(righe_fuori_stampo(righe)):
            riga = righe[i].strip()[:MAX_RIGA_NOTEVOLE]
            if riga and all(r["riga"] != riga for r in self._righe_notevoli):
                self._righe_notevoli.append({"id": ident, "riga": riga})
        del self._righe_notevoli[:-MAX_RIGHE_NOTEVOLI]

    def richiama(self, ident: str = "", query: str = "", inizio: int = 0) -> str:
        """Il testo integrale di un pezzo archiviato, o i pezzi che contengono `query`."""
        ident = str(ident or "").strip().upper()
        query = str(query or "").strip()
        with self._lock:
            voci = list(self._archivio)
        if not voci:
            return "L'archivio e' vuoto: niente e' ancora uscito dal contesto di lavoro."
        if ident:
            voce = next((v for v in voci if v["id"] == ident), None)
            if voce is None:
                return (f"Nessun pezzo {ident} in archivio. Presenti: "
                        + ", ".join(v["id"] for v in voci[-30:]))
            testo = voce["content"]
            if query:
                # Dentro un pezzo lungo si cerca, invece di sfogliarlo a blocchi da 12k.
                return self._cerca_in_pezzo(voce, query)
            inizio = max(int(inizio or 0), 0)
            pezzo = testo[inizio:inizio + MAX_RICHIAMO_CARATTERI]
            coda = ""
            if inizio + MAX_RICHIAMO_CARATTERI < len(testo):
                coda = (f"\n[... continua: richiama_contesto id={voce['id']} "
                        f"inizio={inizio + MAX_RICHIAMO_CARATTERI}, {len(testo)} caratteri in tutto]")
            # Quanto manca si dice anche in testa: se l'osservazione venisse tagliata, la
            # nota in coda sarebbe la prima a sparire.
            fine = min(inizio + MAX_RICHIAMO_CARATTERI, len(testo))
            return (f"[{voce['id']} — {voce['role']}, {voce['motivo']}; caratteri {inizio}-{fine} "
                    f"di {len(testo)}]\n{pezzo}{coda}")
        if not query:
            righe = [f"- {v['id']} ({v['role']}, {len(v['content'])} caratteri): "
                     + v["content"][:120].replace("\n", " ") for v in voci[-30:]]
            return "Pezzi in archivio (i piu' recenti):\n" + "\n".join(righe)
        # Si ordina per parole trovate invece di esigerle tutte: al collaudo del 2/12 sigma
        # ha cercato «genera.py output chiave sblocco», nessun pezzo le aveva tutte, e ha
        # dovuto aprire i pezzi a uno a uno.
        parole = self._parole_di_ricerca(query)
        candidati = []
        for ordine, v in enumerate(reversed(voci)):
            basso = v["content"].lower()
            presenti = [w for w in parole if w in basso]
            if presenti:
                candidati.append((-len(presenti), ordine, v, basso, presenti))
        if not candidati:
            return f"Nessun pezzo in archivio contiene «{query}»."
        candidati.sort(key=lambda c: c[:2])
        trovati = []
        for _, _, v, basso, presenti in candidati[:6]:
            # La parola piu' lunga trovata e' di solito la piu' specifica: lo stralcio parte da li'.
            pos = basso.find(max(presenti, key=len))
            attorno = v["content"][max(pos - 300, 0):pos + 500]
            quante = "" if len(presenti) == len(parole) else f", {len(presenti)}/{len(parole)} parole"
            trovati.append(f"- {v['id']} ({v['role']}{quante}): ...{attorno}...")
        return ("Pezzi che contengono la ricerca, i piu' pertinenti prima "
                "(per il testo intero usa id):\n" + "\n".join(trovati))

    @staticmethod
    def _parole_di_ricerca(query: str) -> List[str]:
        """Le parole che discriminano: quelle di una o due lettere si trovano ovunque."""
        return [w for w in (p.lower() for p in re.split(r"[\s,;:]+", query)) if len(w) > 2] \
            or [query.lower()]

    def _cerca_in_pezzo(self, voce: Dict[str, Any], query: str) -> str:
        """Le righe di un pezzo che contengono le parole cercate, le piu' pertinenti prima."""
        parole = self._parole_di_ricerca(query)
        righe = voce["content"].splitlines()
        punteggi = []
        for n, riga in enumerate(righe):
            presenti = sum(1 for w in parole if w in riga.lower())
            if presenti:
                punteggi.append((-presenti, n))
        if not punteggi:
            return f"Nessuna riga di {voce['id']} contiene «{query}»."
        punteggi.sort()
        scelte = sorted(n for _, n in punteggi[:8])
        stralci = [f"riga {n + 1}: " + "\n".join(righe[max(n - 1, 0):n + 2]) for n in scelte]
        return (f"[{voce['id']}: {len(punteggi)} righe contengono la ricerca, le piu' pertinenti]\n"
                + "\n---\n".join(stralci))[:MAX_RICHIAMO_CARATTERI]

    @property
    def archivio_ids(self) -> List[str]:
        with self._lock:
            return [v["id"] for v in self._archivio]

    @property
    def session_memory(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._session_memory)

    def _rel(self, path: str) -> str:
        """Workspace-relative form of a path, or the path itself if outside.

        Normalizza anche la forma, non solo il prefisso. Il ledger indicizza i
        file per questa chiave, e senza normalizzazione `backend/index.js` e
        `./backend/index.js` diventano due file diversi: la lettura finisce
        sotto una chiave e la guardia «non hai ancora letto questo file» cerca
        sotto l'altra. Su un run vero e' costato otto rifiuti di fila su un
        file che l'agente aveva letto dieci volte — e dal suo punto di vista il
        sistema mentiva.
        """
        import posixpath

        p = str(path or "").replace("\\", "/")
        root = self.workspace_root
        if root and p.lower().startswith(root.lower() + "/"):
            p = p[len(root) + 1:]
        # `./a` -> `a`, `a/../b` -> `b`, `a//b` -> `a/b`.
        normalizzato = posixpath.normpath(p) if p else p
        return "" if normalizzato == "." else normalizzato

    def _file(self, path: str) -> FileRecord:
        rec = self._files.get(path)
        if rec is None:
            rec = FileRecord(path=path)
            self._files[path] = rec
            # Evict the least recently touched file rather than the first one
            # recorded: recency is what predicts relevance to the next step.
            if len(self._files) > MAX_TRACKED_FILES:
                oldest = min(self._files.values(), key=lambda r: r.last_touch)
                self._files.pop(oldest.path, None)
        return rec

    def record_tool(self, tool: str, params: Dict[str, Any], result: Dict[str, Any]) -> None:
        """Distils one tool execution into durable state."""
        tool = (tool or "").lower()
        params = params or {}
        result = result or {}
        # Il vincitore di `candidati` e' una riscrittura del file a tutti gli
        # effetti: senza questo, il cancello di completamento non vedrebbe
        # nessuna modifica e chiederebbe all'agente di scrivere codice.
        if tool == "candidati" and result.get("scritto"):
            tool = "write_file"
        ok = bool(result.get("success"))
        path = self._rel(result.get("full_path") or result.get("path") or params.get("path") or "")

        with self._lock:
            if tool == "read_file" and path:
                # Un `read_file` su una cartella restituisce l'elenco, non un
                # file: registrarlo come lettura faceva credere all'agente di
                # aver aperto il codice, e al recupero di poterlo mandare a
                # scrivere. Da li' non usciva piu': gli veniva vietato di
                # leggere e rifiutato ogni tentativo di modifica.
                if ok and result.get("total_lines") is None and (
                        "cartella" in str(result.get("message", "")).lower()
                        or "e' una cartella" in str(result.get("content", "")).lower()
                        or "è una cartella" in str(result.get("content", "")).lower()):
                    self._listings.add(path)
                    return
                rec = self._file(path)
                if ok:
                    rec.mark_read(
                        result.get("offset") or 1,
                        result.get("last_line") or 0,
                        result.get("total_lines"),
                        symbols=_public_symbols(path, result.get("content") or ""),
                    )
                else:
                    rec.last_error = str(result.get("error", ""))[:MAX_ERROR_CHARS]

            elif tool in ("write_file", "edit_file", "append_file") and path:
                rec = self._file(path)
                rec.last_touch = time.time()
                if ok:
                    self._consecutive_dup_commands = 0
                    if tool == "edit_file":
                        rec.edits += 1
                        if result.get("lines_after") is not None:
                            rec.total_lines = result.get("lines_after")
                    elif tool == "append_file":
                        rec.edits += 1
                        if result.get("total_lines") is not None:
                            rec.total_lines = result.get("total_lines")
                    else:
                        rec.writes += 1
                        rec.created = rec.created or rec.reads == 0
                        # A full rewrite invalidates every previously read window.
                        rec.lines_seen = []
                        rec.total_lines = None
                    
                    if result.get("diff"):
                        self._diffs[path] = result.get("diff")

                    rec.last_error = None
                    # `ast_valid` o `syntax_valid` False indica che il file non compila o ha errori di sintassi
                    if result.get("ast_valid") is False or result.get("syntax_valid") is False:
                        rec.syntax_error = str(result.get("syntax_error") or result.get("ast_error") or "sintassi non valida")
                    else:
                        rec.syntax_error = None
                else:
                    rec.last_error = str(result.get("error", ""))[:MAX_ERROR_CHARS]

            elif tool == "terminal":
                cmd = str(params.get("command") or result.get("command") or "").strip()
                rc = result.get("returncode", 0)
                stdout_txt = result.get("stdout") or ""
                stderr_txt = result.get("stderr") or ""
                
                # Check for duplicate consecutive command loops
                if self._commands and self._commands[-1].get("command") == cmd:
                    self._consecutive_dup_commands += 1
                else:
                    self._consecutive_dup_commands = 0

                is_ok = ok and rc == 0
                verif_dict = None
                if self.counts_as_verification(cmd):
                    v_report = parse_verification(cmd, rc, stdout=stdout_txt, stderr=stderr_txt)
                    is_ok = v_report.is_valid
                    verif_dict = v_report.to_dict()

                entry = {
                    "command": cmd,
                    "returncode": rc,
                    "ok": is_ok,
                    "at": time.time(),
                    "stdout": stdout_txt[:400],
                }
                dove = str(result.get("dove") or "").strip()
                if dove:
                    entry["dove"] = dove
                if not is_ok and _COMANDO_MALFORMATO.search(stderr_txt or ""):
                    # Collaudo del 3/12: `python -c "...\n..."` con gli a capo letterali muore
                    # per SyntaxError nella propria stringa. Non ha provato niente del codice, e
                    # il cancello lo pretendeva verde fino all'ultimo turno.
                    entry["comando_malformato"] = True
                if verif_dict:
                    entry["verification"] = verif_dict
                if not entry["ok"]:
                    tail = (stderr_txt or stdout_txt).strip()
                    if verif_dict and verif_dict.get("summary") and not is_ok:
                        entry["error"] = verif_dict["summary"]
                    else:
                        entry["error"] = tail[-MAX_ERROR_CHARS:]
                    # Il riassunto della verifica dice *quanti* test sono
                    # falliti; non dice che il comando e' morto perche' un file
                    # era occupato. Prendendone solo uno si perde il secondo, e
                    # sono due guasti con rimedi opposti: uno si corregge, e
                    # l'altro si riprova tale e quale.
                    if tail and tail[-MAX_ERROR_CHARS:] != entry["error"]:
                        entry["stderr"] = tail[-MAX_ERROR_CHARS:]
                self._commands.append(entry)
                del self._commands[:-MAX_TRACKED_COMMANDS]

            elif tool in ("list_dir", "list_directory", "ls", "glob",
                          "find_files", "glob_files"):
                # Elencare non e' leggere, ma non e' nemmeno non aver
                # guardato: sono due stalli diversi e chiedono cure opposte.
                if ok:
                    dove = str(params.get("path") or params.get("pattern") or ".")
                    self._listings.add(dove.replace("\\", "/"))
                    figli = (result.get("tree") or {}).get("children") or []
                    nomi = [self._rel(str(f.get("path") or "")) for f in figli
                            if isinstance(f, dict) and not f.get("is_dir") and f.get("size")]
                    if nomi:
                        self._elencati[dove.replace("\\", "/")] = nomi[:MAX_ELENCATI]

            elif tool in ("search_code", "grep"):
                q = str(params.get("query") or "")
                if q:
                    self._searches.append({"query": q, "count": len(result.get("results", [])), "ok": ok})
                    del self._searches[:-10]

            elif tool in ("screenshot", "visual_check", "guarda"):
                # Una schermata vuota o con errori JS di console non e' una verifica valida.
                if ok and not result.get("likely_blank") and not result.get("has_console_errors"):
                    self._screenshots.append({
                        "path": str(result.get("path", "")),
                        "url": str(params.get("url") or result.get("url") or ""),
                        "at": time.time(),
                    })
                    del self._screenshots[:-8]

            elif tool in ("pipeline", "tasks", "set_tasks", "update_pipeline"):
                self._pipeline = list(result.get("tasks") or [])

            if not ok and result.get("error"):
                note = f"{tool}: {str(result['error'])[:MAX_ERROR_CHARS]}"
                # Cio' che il modello ha effettivamente emesso, quando
                # l'harness l'ha rifiutato. Serve due volte: nel blocco di
                # stato lo rimette davanti a chi l'ha scritto — ed e' il modo
                # piu' diretto di far correggere una chiamata storta — e nel
                # registro salvato lascia una traccia leggibile a run finito.
                # Senza, un run che fallisce su sei chiamate malformate non e'
                # spiegabile: restano sei volte lo stesso messaggio generico,
                # e nessun modo di sapere cosa fosse sbagliato.
                ricevuto = str(result.get("received") or "").strip()
                if ricevuto:
                    note += ('\n  hai emesso: ' + ricevuto[:MAX_RICEVUTO_CHARS])
                self._failures.append(note)
                del self._failures[:-10]

    # -- querying (used by the verification gate and the UI) -----------------

    @property
    def modification_revision(self) -> int:
        """Una nuova modifica invalida la prova anche sullo stesso file."""
        with self._lock:
            return sum(r.edits + r.writes for r in self._files.values())

    @property
    def modified_files(self) -> List[str]:
        with self._lock:
            return [p for p, r in self._files.items() if r.edits or r.writes]

    @property
    def read_files(self) -> List[str]:
        with self._lock:
            return [p for p, r in self._files.items() if r.reads]

    def has_modifications(self) -> bool:
        return bool(self.modified_files)

    def has_visual_proof(self) -> bool:
        """Se esiste almeno una schermata non vuota di cio' che e' stato fatto."""
        with self._lock:
            return bool(self._screenshots)

    def broken_files(self) -> List[Dict[str, str]]:
        """I file scritti in questa sessione che non compilano."""
        with self._lock:
            return [
                {"path": r.path, "error": r.syntax_error}
                for r in self._files.values()
                if r.syntax_error
            ]

    def has_reads(self) -> bool:
        with self._lock:
            return any(r.reads > 0 for r in self._files.values())

    def has_listings(self) -> bool:
        with self._lock:
            return bool(self._listings)

    def has_searches(self) -> bool:
        with self._lock:
            return bool(self._searches)

    def is_exploration_task(self) -> bool:
        """Determines if the goal is an audit, explanation, search, or review rather than coding."""
        g = (self.goal or "").lower().strip()
        if not g:
            return True
        
        exploration_keywords = (
            "analizza", "analizzare", "analisi", "spiega", "spiegare", "spiegami", "spiegazione",
            "descrivi", "descrivere", "descrizione", "ispeziona", "ispezionare", "ispezione",
            "controlla", "controllare", "controllo", "verifica", "verificare", "verifica se",
            "cerca", "cercare", "ricerca", "trova", "trovare", "quali", "quale", "cosa", "come",
            "come funziona", "audit", "review", "leggi", "leggere", "mostra", "mostrare",
            "elenca", "elencare", "elenco", "lista", "listare", "overview", "panoramica",
            "valuta", "valutare", "valutazione", "dimmi", "dire", "riassumi", "riassumere", "riassunto",
            "confronta", "confrontare", "differenze", "rapporto", "disposizione", "disponibili", "presenti",
            "consulta", "consultare", "consultazione", "esplora", "esplorare", "esplorazione",
            "parla", "parlami", "racconta", "raccontami", "chi sei", "chi e", "cos'e", "cosa e",
            "informazioni", "info", "ciao", "presenta", "presentami", "saluti",
            "diagnostica", "diagnosi",
        )
        modification_keywords = (
            "modifica", "modificare", "crea", "creare", "aggiungi", "aggiungere", "elimina",
            "eliminare", "rimuovi", "rimuovere", "refactoring", "scrivi", "scrivere",
            "correggi", "correggere", "fixa", "fixare", "implementa", "implementare",
            "aggiorna", "aggiornare", "integra", "integrare", "sviluppa", "sviluppare",
            "risolvi", "risolvere", "adatta", "adattare", "cambia", "cambiare",
            "sostituisci", "sostituire", "trasforma", "trasformare",
            "deve avere", "deve mostrare", "deve contenere", "inserisci", "inserire",
            "metti", "mettere", "collega", "collegare", "imposta", "impostare",
            "fai in modo", "rendi", "rendere", "costruisci", "costruire", "attiva", "attivare",
            "togli", "togliere", "sviluppo", "feature",
        )
        
        has_mod = any(k in g for k in modification_keywords)
        if has_mod:
            return False

        has_exp = any(k in g for k in exploration_keywords) or "?" in g
        return bool(has_exp)

    def was_read_before_change(self, path: str) -> bool:
        with self._lock:
            rec = self._files.get(self._rel(path))
            return bool(rec and rec.reads)

    def gap_windows(self, path: str, size: int = 800, max_windows: int = 3
                    ) -> List[Tuple[int, int]]:
        """Le finestre mai viste di un file, come (prima_riga, quante_righe).

        E cio che rende utile un rifiuto: ?lo hai gia letto? senza dire dove
        guardare lascia all agente l unica mossa di cercare altrove, che e
        esattamente cio che e successo su `gguf_converter.py` (cinque turni) e
        su `pcb-lab.css` (quattro). Una finestra pronta toglie il calcolo.
        """
        try:
            quantita = max(1, int(size))
        except (TypeError, ValueError):
            quantita = 800
        limite = max(1, int(max_windows))
        with self._lock:
            rec = self._files.get(self._rel(path))
            if not rec or not rec.total_lines:
                return []
            finestre: List[Tuple[int, int]] = []
            for inizio, fine in rec.missing_ranges(max_spans=8):
                for offset in range(inizio, fine + 1, quantita):
                    ultima = min(offset + quantita - 1, fine)
                    finestre.append((offset, ultima - offset + 1))
                    if len(finestre) >= limite:
                        return finestre
            return finestre

    def successful_commands(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [c for c in self._commands if c["ok"]]

    def failed_commands(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [c for c in self._commands if not c["ok"]]

    def last_command(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._commands[-1] if self._commands else None

    def fallimenti_di_fila(self, command: str) -> int:
        """Quante volte, dall'ultimo successo, questo comando e' fallito.

        Diverso da `_consecutive_dup_commands`, che si azzera a ogni scrittura:
        qui contano proprio i fallimenti con una correzione in mezzo, cioe' le
        correzioni che non sono bastate.
        """
        cmd = str(command or "").strip()
        volte = 0
        with self._lock:
            for voce in reversed(self._commands):
                if voce.get("command") != cmd:
                    continue
                if voce.get("ok"):
                    break
                volte += 1
        return volte

    def declare_verification(self, command: str) -> None:
        """Dichiara che questo comando, per questo run, vale come prova.

        Serve quando chi assegna il lavoro sa gia' come si dimostra: una voce
        di una coda che dice «esegui `python -m json.tool locales/it.json`».
        Senza, il sistema chiede una prova, indica quale, e poi non la
        riconosce — e' successo dal vivo, e l'agente ha bruciato quattordici
        turni su un file scritto al secondo.

        L'elenco generico (`VERIFICATION_HINTS`) non puo' bastare: non esiste
        un elenco di tutti i modi legittimi di dimostrare qualcosa, e allargarlo
        a indovinare farebbe passare per verifica un comando qualunque.
        """
        pulito = str(command or "").strip()
        if pulito:
            self._declared_verifications.add(pulito.lower())

    def counts_as_verification(self, command: str) -> bool:
        """Se questo comando, in questo run, vale come prova.

        Nemmeno una prova **dichiarata** vale, se guarda un file invece di
        eseguire il software: chi ha scritto la voce puo' sbagliarsi, e un
        `grep -q 'demo' src/App.jsx` passa anche su una funzione che nessuno
        chiama. Dichiarare come si dimostra una cosa non rende dimostrabile
        cio' che non lo e'. L'agente ha una via d'uscita — `propose_verify` —
        e qui accanto c'e' il caso che la apre.
        """
        c = str(command or "").strip().lower()
        if not c:
            return False
        if prova_debole(command):
            return False
        if any(d and d in c for d in self._declared_verifications):
            return True
        return (looks_like_verification(command) or self._esegue_codice_scritto(c)
                or self._controlla_dati_scritti(c))

    def _controlla_dati_scritti(self, comando: str) -> bool:
        """Se il comando fa un'asserzione su un file di dati scritto in questa sessione.

        Banco del 4/12: la consegna era `risultato.txt`, sigma l'ha riletto con
        `python -c "...assert d == [...]"` ed exit 0, e il cancello chiedeva ancora
        un test o un import. Per un file di dati la prova e' un'asserzione sul
        contenuto, non l'esecuzione di codice che non c'e'.
        """
        if "assert" not in comando:
            return False
        if any(segno in comando for segno in MUTATION_HINTS) or _SCRITTURE_INDIRETTE.search(comando):
            return False
        dati = [f.lower().replace("\\", "/").rsplit("/", 1)[-1] for f in self.modified_files
                if f.lower().endswith(_ESTENSIONI_DATI)]
        return any(nome in comando for nome in dati)

    def _esegue_codice_scritto(self, comando: str) -> bool:
        """Se il comando esegue con python un file .py scritto in questa sessione.

        Collaudo del 2/12: sigma ha scritto `tools/conta_def.py`, l'ha eseguito con
        exit 0 e il cancello chiedeva ancora una verifica; ha rilanciato lo stesso
        comando fino all'ultimo turno. Eseguire il proprio script e' la prova che gira.
        """
        if any(segno in comando for segno in MUTATION_HINTS) or _SCRITTURE_INDIRETTE.search(comando):
            return False
        eseguiti = {m.replace("\\", "/").lstrip("./")
                    for m in _ESECUZIONE_SCRIPT.findall(comando)}
        if not eseguiti:
            return False
        scritti = [f.lower().replace("\\", "/") for f in self.modified_files if f.lower().endswith(".py")]
        return any(f == e or f.endswith("/" + e) for e in eseguiti for f in scritti)

    def prova_dichiarata_rifiutata(self) -> Optional[Dict[str, Any]]:
        """La prova dichiarata che la shell si e' rifiutata di eseguire.

        `None` quando non ce n'e': e' il caso normale.
        """
        with self._lock:
            for voce in reversed(self._commands):
                verifica = voce.get("verification") or {}
                if verifica.get("kind") != "non_eseguito":
                    continue
                comando = str(voce.get("command") or "").strip().lower()
                if any(d and d in comando for d in self._declared_verifications):
                    return dict(voce)
        return None

    def proponi_verifica(self, comando: str, motivo: str = "") -> Dict[str, Any]:
        """L'agente propone un'altra prova al posto di quella dichiarata.

        Sul task `frontend` della Biblioteca il modello aveva capito tutto. Il
        registro lo dimostra: riscrive il comando dichiarato in una forma che
        PowerShell 5.1 accetta — la stessa che poi e' finita in
        `adatta_alla_shell` — la esegue, ottiene zero. Poi torna a sbattere sul
        comando dichiarato, perche' era quello il cancello, e il promemoria di
        verifica glielo ripeteva ogni turno. Tre run, ventisei turni ciascuno.
        Diagnosi giusta, nessun diritto di agirci sopra.

        L'accettazione e' automatica **solo** quando la prova dichiarata e'
        stata rifiutata dalla shell e quella proposta e' gia' stata eseguita
        con successo qui dentro. Sono due condizioni verificabili a macchina, e
        insieme coprono esattamente il caso che e' costato quegli ottanta
        turni. In ogni altro caso la proposta si registra e si mostra a chi
        guarda: cambiare da soli il proprio esame e' come non darlo.
        """
        proposto = str(comando or "").strip()
        esito: Dict[str, Any] = {
            "comando": proposto,
            "motivo": str(motivo or "").strip()[:400],
            "accettata": False,
            "perche": "",
            "at": time.time(),
        }
        if not proposto:
            esito["perche"] = "nessun comando proposto"
            return esito

        # Due porte, e una sola delle due va aperta a ogni proposta.
        #
        # La prima: la prova dichiarata non e' eseguibile — la shell l'ha
        # rifiutata. La seconda: e' eseguibile ma non prova niente, perche'
        # guarda un file invece di eseguire il software. Chi ha scritto la
        # voce puo' sbagliarsi in tutt'e due i modi, e in tutt'e due l'agente
        # aveva ragione e non poteva farci niente.
        rifiutata = self.prova_dichiarata_rifiutata()
        debole = ""
        if rifiutata is None:
            for dichiarata in self._declared_verifications:
                if prova_debole(dichiarata):
                    debole = dichiarata
                    break

        if rifiutata is None and not debole:
            esito["perche"] = (
                "la prova dichiarata non e' stata rifiutata dalla shell e "
                "mette in moto qualcosa: puo' fallire perche' il lavoro non e' "
                "finito, e in quel caso cambiarla non e' una diagnosi. "
                "Registrata per chi guarda.")
        elif prova_debole(proposto):
            esito["perche"] = (
                "anche quella che proponi guarda un file invece di eseguire "
                "il software: sostituirebbe una prova che non prova con "
                "un'altra uguale.")
        elif not any(str(c.get("command") or "").strip() == proposto
                     for c in self.successful_commands()):
            esito["perche"] = (
                "il comando proposto non e' ancora stato eseguito con successo "
                "qui dentro. Eseguilo, poi riproponilo: una prova che nessuno "
                "ha visto girare non e' una prova.")
        else:
            esito["accettata"] = True
            if rifiutata is not None:
                esito["sostituisce"] = str(rifiutata.get("command") or "")
                esito["perche"] = (
                    "la prova dichiarata e' stata rifiutata dalla shell e questa "
                    "e' gia' passata: da ora vale questa.")
            else:
                esito["sostituisce"] = debole
                esito["perche"] = (
                    "la prova dichiarata guardava un file invece di eseguire il "
                    "software; questa mette in moto qualcosa ed e' gia' passata: "
                    "da ora vale questa.")
            self.declare_verification(proposto)

        with self._lock:
            self._proposte_verifica.append(esito)
            del self._proposte_verifica[:-5]
        return esito

    def proposte_di_verifica(self) -> List[Dict[str, Any]]:
        """Le prove che l'agente ha contestato, accettate o no."""
        with self._lock:
            return [dict(p) for p in self._proposte_verifica]

    def failed_verifications(self) -> List[Dict[str, Any]]:
        """Le verifiche il cui esito piu' recente e' un fallimento.

        Si giudica per comando distinto, non per sequenza: un test fallito e poi
        rieseguito con successo e' stato risolto, mentre un `npm run build`
        fallito resta fallito anche se dopo di lui un `pytest` e' passato. Erano
        due domande diverse, e solo una ha ricevuto risposta.
        """
        with self._lock:
            ultimo_per_comando: Dict[str, Dict[str, Any]] = {}
            for c in self._commands:
                if self.counts_as_verification(c["command"]) and not c.get("comando_malformato"):
                    ultimo_per_comando[c["command"]] = c
            return [c for c in ultimo_per_comando.values() if not c["ok"]]

    def last_verification(self) -> Optional[Dict[str, Any]]:
        """The most recent command that plausibly proves the code works."""
        with self._lock:
            for c in reversed(self._commands):
                if self.counts_as_verification(c["command"]) and not c.get("comando_malformato"):
                    return c
            return None

    def snapshot(self) -> Dict[str, Any]:
        """Machine-readable state, for the Developer Studio monitoring panel."""
        with self._lock:
            return {
                "goal": self.goal,
                "is_exploration": self.is_exploration_task(),
                "elapsed_s": round(time.time() - self.started_at, 1),
                "files": [
                    {
                        "path": r.path,
                        "reads": r.reads,
                        "edits": r.edits,
                        "writes": r.writes,
                        "total_lines": r.total_lines,
                        "fully_read": r.fully_read,
                        "created": r.created,
                        "last_error": r.last_error,
                        # Un file scritto in questa sessione che non compila e'
                        # la causa di guasto piu' netta che esista: si sa il
                        # file, si sa l'errore, e si sa chi lo ripara. Stava
                        # solo in `serialize()`, quindi chi leggeva lo snapshot
                        # — il pannello e l'autocorrezione — non poteva vederlo.
                        "syntax_error": r.syntax_error,
                        "diff": self._diffs.get(r.path),
                    }
                    for r in sorted(self._files.values(), key=lambda x: -x.last_touch)
                ],
                "commands": list(self._commands),
                "screenshots": list(self._screenshots),
                "diffs": dict(self._diffs),
                "decisions": list(self._decisions),
                "failures": list(self._failures),
                "pipeline": list(self._pipeline),
                "intake": self._intake,
                "requirements": [r.to_dict() for r in self._requirements.values()],
                "session_memory": list(self._session_memory),
                # Nel pannello basta sapere quanti pezzi ci sono: il testo resta all'agente.
                "archivio_pezzi": len(self._archivio),
                # Una prova contestata e' la scoperta piu' preziosa che un
                # tentativo possa lasciare a quello dopo: dice che il muro non
                # era il lavoro, era il metro.
                "proposte_verifica": [dict(p) for p in self._proposte_verifica],
            }

    # -- serialization -------------------------------------------------------

    def serialize(self) -> Dict[str, Any]:
        """Lo stato completo, in forma salvabile su disco.

        Diverso da `snapshot()`, che e' pensato per il pannello e omette cio'
        che al pannello non serve: le finestre di lettura, i simboli estratti,
        l'errore di sintassi corrente. Rimetterlo in piedi da `snapshot()`
        significherebbe far ricominciare l'agente da un ledger che ha
        dimenticato meta' di cio' che sapeva, cioe' fargli rileggere tutto.
        """
        with self._lock:
            return {
                "version": 1,
                "goal": self.goal,
                "workspace_root": self.workspace_root,
                "started_at": self.started_at,
                "goal_paths": list(self.goal_paths),
                "files": [
                    {
                        "path": r.path,
                        "total_lines": r.total_lines,
                        "lines_seen": [list(s) for s in r.lines_seen],
                        "reads": r.reads,
                        "edits": r.edits,
                        "writes": r.writes,
                        "created": r.created,
                        "last_error": r.last_error,
                        "syntax_error": r.syntax_error,
                        "symbols": list(r.symbols),
                        "last_touch": r.last_touch,
                    }
                    for r in self._files.values()
                ],
                "commands": list(self._commands),
                "decisions": list(self._decisions),
                "failures": list(self._failures),
                "pipeline": list(self._pipeline),
                "intake": self._intake,
                "requirements": [r.to_dict() for r in self._requirements.values()],
                "session_memory": list(self._session_memory),
                "screenshots": list(self._screenshots),
                "diffs": dict(self._diffs),
                "searches": list(self._searches),
                "listings": sorted(self._listings),
                "elencati": {k: list(v) for k, v in self._elencati.items()},
                "consecutive_dup_commands": self._consecutive_dup_commands,
                "archivio": [dict(v) for v in self._archivio],
                "archivio_n": self._archivio_n,
                "righe_notevoli": [dict(r) for r in self._righe_notevoli],
            }

    @classmethod
    def restore(cls, state: Dict[str, Any]) -> "DevSessionLedger":
        """Il ledger descritto da `serialize()`.

        Tollerante per costruzione: uno stato salvato da una versione
        precedente deve produrre un ledger parziale, non un'eccezione. Un
        campo mancante costa all'agente una rilettura; un errore qui gli
        costa l'intera sessione.
        """
        state = state or {}
        ledger = cls(
            goal=str(state.get("goal") or ""),
            workspace_root=state.get("workspace_root") or None,
        )
        ledger.started_at = float(state.get("started_at") or time.time())
        if state.get("goal_paths"):
            ledger.goal_paths = [str(p) for p in state["goal_paths"]]

        for raw in state.get("files") or []:
            try:
                percorso = str(raw.get("path") or "")
                if not percorso:
                    continue
                rec = FileRecord(path=percorso)
                rec.total_lines = raw.get("total_lines")
                rec.lines_seen = [
                    (int(a), int(b)) for a, b in (raw.get("lines_seen") or [])
                ]
                rec.reads = int(raw.get("reads") or 0)
                rec.edits = int(raw.get("edits") or 0)
                rec.writes = int(raw.get("writes") or 0)
                rec.created = bool(raw.get("created"))
                rec.last_error = raw.get("last_error")
                rec.syntax_error = raw.get("syntax_error")
                rec.symbols = [str(s) for s in (raw.get("symbols") or [])]
                rec.last_touch = float(raw.get("last_touch") or time.time())
                ledger._files[percorso] = rec
            except (TypeError, ValueError) as exc:
                log.debug("[Ledger] record di file scartato al ripristino: %s", exc)

        ledger._commands = list(state.get("commands") or [])
        ledger._decisions = list(state.get("decisions") or [])
        ledger._failures = list(state.get("failures") or [])
        ledger._pipeline = list(state.get("pipeline") or [])
        ledger._intake = str(state.get("intake") or "")
        for grezzo in state.get("requirements") or []:
            try:
                rid = str(grezzo.get("id") or "").strip()
                if not rid:
                    continue
                ledger._requirements[rid] = Requirement(
                    id=rid,
                    text=str(grezzo.get("text") or ""),
                    met=bool(grezzo.get("met")),
                    evidence=str(grezzo.get("evidence") or ""),
                )
            except (AttributeError, TypeError) as exc:
                log.debug("[Ledger] criterio scartato al ripristino: %s", exc)
        ledger._screenshots = list(state.get("screenshots") or [])
        ledger._diffs = dict(state.get("diffs") or {})
        ledger._session_memory = list(state.get("session_memory") or [])
        ledger._archivio = [dict(v) for v in (state.get("archivio") or []) if isinstance(v, dict)]
        ledger._archivio_n = int(state.get("archivio_n") or len(ledger._archivio))
        ledger._righe_notevoli = [dict(r) for r in (state.get("righe_notevoli") or [])
                                  if isinstance(r, dict)]
        ledger._searches = list(state.get("searches") or [])
        ledger._listings = set(state.get("listings") or [])
        ledger._elencati = {str(k): [str(n) for n in v] for k, v in
                            (state.get("elencati") or {}).items() if isinstance(v, list)}
        ledger._consecutive_dup_commands = int(
            state.get("consecutive_dup_commands") or 0
        )
        return ledger

    # -- prompt rendering ----------------------------------------------------


    def _cambio_di_ambiente(self) -> str:
        """Se i comandi hanno cambiato casa a meta' del lavoro, dirlo.

        La sandbox si accende e si spegne mentre un run e' in corso, e
        `carica_config()` rilegge il file a ogni comando: il cambio entra in
        vigore subito. Dal vivo e' successo questo — un agente aveva costruito
        un `.venv` di Windows, avviato il server con `Start-Process` e
        interrogato con `Invoke-WebRequest`, tutto con esito zero. Poi la
        sandbox si e' accesa, e da un comando all'altro:

            .\\.venv\\Scripts\\python.exe -c ...   -> 127
            Invoke-WebRequest -Uri ...          -> 127
            pip install fastapi uvicorn         -> 1

        Dentro un contenitore Linux quel `.venv` non esiste, PowerShell non
        esiste, e il processo avviato prima e' rimasto sull'host. Nessuno
        gliel'ha detto: dal suo punto di vista comandi che funzionavano cinque
        minuti prima hanno smesso, e l'unica spiegazione disponibile era «ho
        sbagliato qualcosa io».

        Non si impedisce il cambio — chi accende la sandbox lo vuole — ma va
        annunciato, perche' cio' che l'agente ha costruito fino a quel momento
        e' appena diventato irraggiungibile.
        """
        luoghi = [str(c.get("dove") or "") for c in self._commands if c.get("dove")]
        if len(set(luoghi)) < 2:
            return ""
        prima, adesso = luoghi[0], luoghi[-1]
        if prima == adesso:
            return ""
        return (
            f"\n**I comandi hanno cambiato casa:** all'inizio giravano "
            f"«{prima}», adesso girano «{adesso}». Cio' che avevi costruito nel "
            "posto di prima — ambienti virtuali, dipendenze installate, "
            "processi avviati — **li' non c'e'**, e i comandi propri di quel "
            "sistema non esistono. Non e' un tuo errore e rifare identico non "
            "aiuta: ricostruisci qui cio' che ti serve, e se non puoi, dillo."
        )

    def _avviso_sulla_radice(self) -> str:
        """Dire all'agente dove sta lavorando, quando il dove e' delicato.

        Un compito che diceva «crea un programma **staccato da sigma**» e'
        stato eseguito con la radice su SigmaStudioAI, e l'agente ha scritto
        `backend/`, `frontend/` e `landing/` dentro il sorgente del programma
        che lo stava eseguendo. Non aveva sbagliato a ragionare: nessuno gli
        aveva detto dove si trovava, e una cartella vale l'altra finche' non
        si sa che quella e' casa propria.

        Non e' un divieto. Lavorare su SigmaStudioAI e' normale — questo
        harness nasce cosi'. E' un avviso, e serve solo nel caso delicato:
        quando la radice e' un'altra, non costa niente.
        """
        if not self.workspace_root:
            return ""
        try:
            from pathlib import Path

            from core import paths

            qui = Path(str(self.workspace_root)).resolve()
            casa = Path(paths.project_root()).resolve()
        except (OSError, RuntimeError, ValueError, ImportError):
            return ""
        if qui != casa:
            return ""
        return (
            "\n**Dove sei:** questa e' la cartella di SigmaStudioAI, il programma che ti sta eseguendo. Modificarlo e' legittimo se l'obiettivo parla di *lui*. Se invece l'obiettivo e' un applicativo nuovo e separato, qui non ci va: la sua casa e' l'indirizzo di sviluppo (`data/progetti/`), e crearlo qui dentro significa mescolarlo al sorgente di SigmaStudioAI e ai suoi commit. In quel caso dillo e fermati, invece di scrivere."
        )
    def render_state_block(self, turn: int = 0, max_turns: int = 0) -> str:
        """Lo stato intero: la parte stabile e poi quella volatile.

        Il ciclo le usa SEPARATE ? la stabile in testa al prompt, una volta
        per run, la volatile in coda all ultimo messaggio, a ogni turno ? ma
        chi le vuole leggere tutte insieme, e i test che le interrogano,
        passano di qui.
        """
        return "\n\n".join(p for p in (self.render_stable_block(),
                                       self.render_volatile_block(turn, max_turns)) if p)

    def _percorsi_veri(self) -> str:
        """La mappa delle cartelle che ESISTONO, contro i nomi che non esistono.

        I comandi che falliscono piu' spesso nei run registrati (28 su 826, al
        24 settembre 2026) sono `npm --prefix frontend install` e `run build`:
        l'agente nomina cartelle che questo progetto non ha — `frontend/`,
        `backend/`, `projects/` — e ogni comando fallito costa un turno. Il posto
        per dirlo e' la parte stabile dello stato, che si paga una volta per run.
        """
        from pathlib import Path

        radice = Path(self.workspace_root or ".")
        voci = (
            ("core/", "il kernel Python: harness, chat, engine, mcp"),
            ("sigma_studio/", "la SPA React (non `frontend/`)"),
            ("sigma_studio/src/", "componenti, moduli e stili"),
            ("tests/", "la suite di prova (pytest)"),
            ("tools/", "gli strumenti da riga di comando"),
        )
        esistenti = [f"- `{p}` — {d}" for p, d in voci if (radice / p).exists()]
        if not esistenti:
            return ""
        return ("**Le cartelle di questo progetto — usa questi nomi:**\n"
                + "\n".join(esistenti)
                + "\n(`frontend/`, `backend/` e `projects/` in questo albero non "
                  "esistono: un comando che li nomina fallisce e costa un turno.)")

    def render_stable_block(self) -> str:
        """La parte dello stato che NON cambia fra un turno e l'altro.

        Obiettivo, percorsi citati, cosa l'agente ha capito e le cartelle vere:
        senza queste il turno non decide niente, e siccome sono identiche byte
        per byte a ogni turno possono stare **in testa** al prompt. E' tutto il
        punto: la cache del prefisso copre anche loro, quindi si pagano una volta
        per run invece che a ogni turno.

        I criteri di accettazione NON stanno qui: il loro `[OK]`/`[DA FARE]`
        cambia quando un criterio viene soddisfatto, e un blocco in testa che
        cambia invaliderebbe tutto cio' che viene dopo — cioe' la cronologia.
        """
        with self._lock:
            parts: List[str] = []
            avviso = self._avviso_sulla_radice()
            if avviso:
                parts.append(avviso.strip())
            if self.goal:
                parts.append(f"**Obiettivo:** {self.goal}")
                if self.is_exploration_task():
                    parts.append(
                        "*(Modalità Analisi/Audit attiva: consulta i file con "
                        "read_file o search_code prima di sintetizzare la risposta)*")
            if self.goal_paths:
                parts.append("**Percorsi citati nell'obiettivo — usa ESATTAMENTE "
                             "questi, non inventarne altri:**")
                parts.extend(f"- `{p}`" for p in self.goal_paths)
            if self._intake:
                parts.append(f"**Cosa hai capito che va fatto:** {self._intake}")
            percorsi = self._percorsi_veri()
            if percorsi:
                parts.append(percorsi)
            return "\n\n".join(p for p in parts if p)

    def render_volatile_block(self, turn: int = 0, max_turns: int = 0) -> str:
        """La parte che cambia a ogni turno: va in coda, mai in testa.

        Contatori, criteri con il loro stato, file toccati e letti, ultimi
        comandi, decisioni, memoria ed errori. Sta in coda all'ultimo messaggio
        perche' cosi' tutto cio' che lo precede e' identico byte per byte al
        turno scorso, e la cache del prefisso copre l'intera cronologia.

        `turn` e `max_turns`, quando arrivano, dicono anche quanto resta: un
        modello che non sa di essere al ventesimo turno su trenta non puo
        decidere di spezzare il lavoro.
        """
        with self._lock:
            parts: List[str] = ["## STATO DEL LAVORO (aggiornato automaticamente, non ripetere azioni gia svolte)"]

            if turn and max_turns:
                meta = max(1, int(max_turns)) // 2
                scritte = [r for r in self._files.values() if r.edits or r.writes]
                riga_turni = "\n**Turni:** %d di %d" % (int(turn), int(max_turns))
                if not scritte:
                    riga_turni += (
                        " - nessuna scrittura in questa sessione: la meta era il "
                        "turno %d" % meta
                    )
                    if int(turn) > meta:
                        riga_turni += (
                            ", ed e passata. Se il lavoro e piu grande di quanto"
                            " sembrava, spezzalo invece di arrivare in fondo a mani"
                            " vuote."
                        )
                parts.append(riga_turni)

            if self._requirements:
                parts.append(
                    "\n**Criteri di accettazione — il lavoro non e finito finche "
                    "non sono TUTTI soddisfatti:**"
                )
                for r in self._requirements.values():
                    segno = "[OK]" if r.met else "[DA FARE]"
                    riga = f"- {segno} #{r.id} {r.text}"
                    if r.met and r.evidence:
                        riga += f"\n      prova: {r.evidence}"
                    parts.append(riga)

            if self._pipeline:
                parts.append("\n**Pipeline:**")
                for t in self._pipeline:
                    status = str(t.get("status", "pending"))
                    tag = {"done": "[FATTO]", "in_progress": "[IN CORSO]"}.get(status, "[IN ATTESA]")
                    parts.append(f"- {tag} #{t.get('id', '?')} {t.get('title', '')}")

            read_only = [r for r in self._files.values() if r.reads and not (r.edits or r.writes)]
            changed = [r for r in self._files.values() if r.edits or r.writes]

            if changed:
                parts.append("\n**File GIA modificati da te in questa sessione:**")
                for r in sorted(changed, key=lambda x: -x.last_touch):
                    what = []
                    if r.created:
                        what.append("creato")
                    if r.edits:
                        what.append(f"{r.edits} edit")
                    if r.writes and not r.created:
                        what.append(f"{r.writes} riscrittur{'a' if r.writes == 1 else 'e'}")
                    line = f"- `{r.path}` — {', '.join(what)}"
                    if r.total_lines:
                        line += f" ({r.total_lines} righe)"
                    if r.syntax_error:
                        line += f"  !! NON COMPILA: {r.syntax_error}"
                    elif r.last_error:
                        line += f"  !! ultimo errore: {r.last_error}"
                    parts.append(line)

            with_api = [r for r in self._files.values() if r.symbols]
            if with_api:
                parts.append(
                    "\n**API dei file gia letti — usa ESATTAMENTE questi nomi, "
                    "non inventarne altri:**"
                )
                for r in sorted(with_api, key=lambda x: -x.last_touch)[:8]:
                    parts.append(f"- `{r.path}`: {api_in_breve(r.symbols)}")

            if read_only:
                parts.append("\n**File gia letti (non rileggerli senza motivo):**")
                for r in sorted(read_only, key=lambda x: -x.last_touch)[:6]:
                    parts.append(f"- `{r.path}` — {r.coverage_note()}")

            # Collaudo del 3/12: «leggi tutti i moduli di magazzino/», list_dir ne mostra
            # sette, sigma ne apre cinque e passa ai test. Due turni dopo voleva correggere
            # proprio uno dei due saltati. Solo le cartelle dove ha gia' aperto qualcosa:
            # quelle elencate e basta non sono un lavoro iniziato.
            mai_letti = []
            for nomi in self._elencati.values():
                aperti = [n for n in nomi if n in self._files and self._files[n].reads]
                if aperti:
                    mai_letti.extend(n for n in nomi
                                     if n not in aperti and n not in mai_letti)
            if mai_letti:
                parts.append("\n**File elencati e mai aperti:** " + ", ".join(
                    f"`{n}`" for n in mai_letti[:MAX_ELENCATI]))

            if self._commands:
                parts.append("\n**Comandi eseguiti:**")
                # Le ultime quattro: un comando di dieci turni fa non dice piu'
                # niente su cosa fare adesso, e occupa posto in ogni turno.
                for c in self._commands[-2:]:
                    mark = "OK " if c["ok"] else "FALLITO"
                    line = f"- [{mark}] `{c['command']}`"
                    if not c["ok"] and c.get("error"):
                        line += f"\n      -> {c['error']}"
                    parts.append(line)

                # Lo stesso comando con esiti diversi. Sta qui, dentro il run,
                # e non solo nella lezione per il tentativo dopo: accorgersene
                # adesso vale un run intero. E' anche il ragionamento che un
                # umano fa per primo — stesso comando, risposte diverse, allora
                # non e' il codice — e che nessuno qui faceva, mentre i fatti
                # per farlo erano gia' tutti scritti tre righe piu' su.
                from core.harness.lezioni import incoerenze

                note = incoerenze(self._commands)
                if note:
                    parts.append("\n**Attenzione — lo stesso comando ha dato "
                                 "esiti diversi:**")
                    parts.extend(f"- {n}" for n in note[:3])

                cambio = self._cambio_di_ambiente()
                if cambio:
                    parts.append(cambio)

            if self._decisions:
                parts.append("\n**Decisioni prese:**")
                # Le decisioni vecchie sono memoria, e la memoria ha la sua
                # sezione piu' sotto. Qui restano le ultime, che sono quelle
                # che vincolano il passo successivo.
                parts.extend(f"- {d}" for d in self._decisions[-3:])

            if self._righe_notevoli:
                parts.append("\n**Righe notevoli uscite dal contesto (valori esatti: "
                             "copiali da qui, il resto con richiama_contesto):**")
                parts.extend(f"- [{r['id']}] {r['riga']}" for r in self._righe_notevoli)

            if self._session_memory:
                parts.append("\n**Memoria della sessione (decisioni e motivazioni storiche):**")
                for m in self._session_memory[-3:]:
                    tr = f"[{m['turn_range']}] " if m.get("turn_range") else ""
                    parts.append(f"- {tr}{m.get('summary', '')}")

            if self._failures:
                parts.append("\n**Errori recenti da non ripetere:**")
                parts.extend(f"- {f}" for f in self._failures[-2:])

            testo = "\n".join(parts)
            if len(testo) > MAX_STATE_CHARS:
                avanzo = len(testo) - MAX_STATE_CHARS
                # Si taglia la coda, non la testa: in cima stanno l'obiettivo e
                # i criteri di accettazione, che sono le due cose senza cui il
                # turno non puo' decidere niente.
                testo = testo[:MAX_STATE_CHARS] + (
                    "\n[...stato abbreviato: %d caratteri di storia in meno."
                    " Se ti serve un dettaglio che non vedi, chiedilo con un tool.]" % avanzo)
            return testo


# ---------------------------------------------------------------------------
# Verification gate
# ---------------------------------------------------------------------------

# Commands that count as having actually verified something, as opposed to
# having merely looked at the code again.
VERIFICATION_HINTS = (
    "pytest", "unittest", "npm test", "npm run test", "yarn test", "vitest",
    "jest", "ruff", "flake8", "mypy", "pylint", "eslint", "lint:undef", "tsc",
    "npm run build", "npm run lint", "py_compile", "-m compileall",
    "import ", "node -e", "test-path",
    # I controlli scritti per il progetto. Ci sono lavori la cui prova non e'
    # una suite di test: che ogni chiave di traduzione esista in ogni lingua,
    # per dirne uno, non lo dimostra pytest. Senza questi il cancello di
    # completamento non avrebbe niente da esigere, e l'agente dichiarerebbe
    # finito un lavoro che nessuno ha misurato. Che il controllo abbia davvero
    # esaminato qualcosa lo verifica `verification.parse_verification`.
    "check_", "check.py", "--check", "run check", "verifica",
)


#: Segni che il comando *scrive* invece di controllare. Un comando che modifica
#: il workspace non ne e' una verifica, per quanti indizi contenga.
MUTATION_HINTS = (
    "write_text", "writelines", ".write(", ">>", " > ",
    "set-content", "out-file", "add-content", "new-item", "copy-item",
    "shutil.", "os.remove", "os.rename", "mkdir", "touch ",
)

#: `open(` ed `echo` scrivono solo in certi modi. Prima bastava la parola: al collaudo
#: del 2/12 `python -m py_compile x.py && echo OK` non valeva come verifica, e sigma ha
#: girato a vuoto fra i rifiuti del cancello. Leggere un file con open() non scrive.
#: Un `python -c` morto prima di eseguire: l'errore e' nella stringa del comando, non nel codice.
_COMANDO_MALFORMATO = re.compile(r'File "<string>", line \d+[\s\S]*SyntaxError')
#: `python x.py`, `python3 -u dir/x.py`, `py x.py`: il file eseguito, senza opzioni.
#: File di dati e testo: si dimostrano con un'asserzione sul contenuto.
_ESTENSIONI_DATI = (".txt", ".md", ".csv", ".json", ".jsonl", ".yaml", ".yml", ".tsv")
_ESECUZIONE_SCRIPT = re.compile(r"(?:^|[\s;&|(])(?:python[0-9.]*|py)(?:\s+-[a-z]+)*\s+([^\s;&|]+\.py)\b")
_SCRITTURE_INDIRETTE = re.compile(
    r"open\([^)]*,\s*(?:mode\s*=\s*)?['\"][^'\"]*[wax+]"   # open(f, 'w'), open(f, mode="a")
    r"|echo\b[^|&;]*>",                                    # echo ... > file
)


#: Comandi che guardano un file invece di eseguire il software. Cercare una
#: parola in un sorgente dice che quella parola c'e', e nient'altro.
#:
#: Il caso vero: gli agenti si sono scritti da soli una voce «aggiungi
#: l'accesso demo» con questa prova —
#:
#:     cd frontend && npm run build && grep -q 'demo' src/App.jsx
#:
#: La build e' una prova vera, quindi quella catena regge. Ma da sola
#: `grep -q 'demo'` sarebbe passata anche su una funzione `inviaDemo` che
#: nessun bottone chiama: codice morto, cancello verde. Questo elenco serve a
#: riconoscere le prove che non provano.
_SGUARDI = (
    "grep", "findstr", "select-string", "sls ", "rg ", "ag ",
    "test -f", "test -d", "test -e", "test-path", "ls ", "dir ",
    "cat ", "type ", "head ", "tail ", "wc ", "echo ", "printf ",
    "stat ", "file ", "get-content", "get-childitem", "measure-object",
)


def prova_debole(comando: str) -> str:
    """Perche' questo comando non dimostra che il software funziona, o "".

    Si giudica la catena intera: `npm run build && grep -q x file` va bene,
    perche' un pezzo esegue davvero. `grep -q x file` da solo no. Il criterio
    e' «qualcosa e' stato messo in moto», non «il comando e' complicato».
    """
    testo = str(comando or "").strip()
    if not testo:
        return "nessun comando"
    try:
        from core.harness.terminal import spezza_la_catena

        pezzi = [p for _, p in spezza_la_catena(testo)]
    except Exception:
        pezzi = [testo]
    # I pezzi vanno divisi anche sulle pipe e sui `;`: `grep x f | wc -l` resta
    # uno sguardo, e `npm test; grep x f` invece esegue.
    minuti: List[str] = []
    for pezzo in pezzi:
        for sotto in pezzo.replace("|", ";").split(";"):
            if sotto.strip():
                minuti.append(sotto.strip().lower())
    if not minuti:
        return "nessun comando"

    for sotto in minuti:
        # Un `cd` non guarda e non esegue: non conta ne' a favore ne' contro.
        if sotto.startswith("cd ") or sotto == "cd":
            continue
        if not any(sotto.startswith(s.strip()) or f" {s.strip()}" in f" {sotto}"
                   for s in _SGUARDI):
            return ""   # almeno un pezzo mette in moto qualcosa
    return (
        "guarda un file invece di eseguire il software: dice che una stringa "
        "c'e', non che funziona. Passerebbe anche su codice mai chiamato."
    )


def looks_like_verification(command: str) -> bool:
    """Whether a shell command plausibly proves the code works.

    Un comando che scrive non conta, anche quando contiene la parola giusta.
    L'agente usa `python -c "import pathlib; ...write_text(...)"` per creare
    file quando la tool call gli e' stata troncata, e quel comando contiene
    `import `: se fallisce viene registrato come verifica fallita, e da quel
    momento il cancello di completamento resta chiuso per sempre — su un run
    reale ha bruciato dieci turni a inseguire una verifica che non era mai
    stata una verifica.
    """
    c = (command or "").lower()
    if any(segno in c for segno in MUTATION_HINTS) or _SCRITTURE_INDIRETTE.search(c):
        return False
    return any(hint in c for hint in VERIFICATION_HINTS)


#: Frasi con cui un agente chiude senza aver concluso: rimanda la palla all'utente.
_RINVII = re.compile(
    r"attendo (?:le tue |tue |ulteriori |nuove )?istruzioni|in attesa di (?:tue |ulteriori |nuove )?istruzioni"
    r"|fammi sapere (?:cosa|come)|dimmi (?:tu )?(?:cosa|come) (?:vuoi|procedere|fare)"
    r"|cosa (?:vuoi|desideri) che (?:io )?faccia|come (?:vuoi|desideri) (?:che )?procedere"
    r"|awaiting (?:your |further )?instructions|let me know (?:what|how)",
    re.IGNORECASE)
#: Oltre questa lunghezza un riassunto riporta comunque dei risultati, anche se chiude con una domanda.
_CHIUSURA_BREVE = 400


def chiusura_vuota(summary: str) -> Optional[str]:
    """Il motivo per rifiutare una chiusura che non chiude niente, o None.

    Collaudo Mx0: dopo aver letto un file sbagliato l'agente ha chiamato
    `complete_goal` con «ho letto il file, attendo istruzioni». Il compito era
    un lavoro con i tool del Video Studio, che non toccano file: il ledger lo
    trattava da esplorazione, bastava aver letto qualcosa, e la chiusura e'
    passata come VERIFICATA. Una chiusura breve che rimanda all'utente non e'
    un risultato; una lunga che riporta il lavoro fatto e poi chiede, si'.
    """
    testo = str(summary or "").strip()
    if not testo:
        return "il summary e' vuoto: scrivi cosa hai fatto e con quale risultato."
    if len(testo) < _CHIUSURA_BREVE and _RINVII.search(testo):
        return ("il summary rimanda all'utente invece di riportare un risultato. Riprendi l'obiettivo "
                "originale dal punto in cui eri e portalo avanti; chiudi solo con il lavoro fatto. Se "
                "davvero serve una decisione dell'utente, spiega quale e perche', con le opzioni.")
    return None


def check_completion_allowed(ledger: DevSessionLedger) -> Dict[str, Any]:
    """Decides whether `complete_goal` may be honoured yet.

    Dual-Mode Aware:
    1. Exploration/Audit tasks (no file mutations): allowed if read_file or search_code evidence exists.
    2. Coding tasks (file mutations): strictly requires unmet requirements resolved,
       no broken syntax, and a green verification command.
    3. Coding tasks with no files touched: rejected.
    """
    # Modalita' esplorazione/audit/conversazione: se l'obiettivo e' consultare, analizzare o spiegare
    if ledger.is_exploration_task() and not ledger.has_modifications():
        if not ledger.has_reads() and not ledger.has_searches() and not ledger.has_listings():
            return {
                "allowed": False,
                "reason": (
                    "Un report o analisi non ancorato a file reali non e' completabile. "
                    "Leggi almeno un file con `read_file` prima di richiamare complete_goal."
                ),
            }
        if not ledger.unmet_requirements():
            return {
                "allowed": True,
                "mode": "exploration",
                "evidence": {
                    "read_files": ledger.read_files,
                    "scanned_count": len(ledger._files),
                },
            }

    # Le mancanze si raccolgono tutte e si dicono in un messaggio solo. Collaudo
    # del 2/12: dopo una consegna giusta sigma ha speso fino a otto turni per
    # chiudere, perche' il cancello rivelava un ostacolo per volta (criteri,
    # poi task aperti, poi verifica) e ogni turno costava decine di secondi
    # con 50-90k token di contesto.
    motivi: List[str] = []
    dettagli: Dict[str, Any] = {}

    # I criteri di accettazione vengono prima di tutto il resto: sono la sola
    # cosa che sappia distinguere «ho fatto qualcosa e i test passano» da «ho
    # fatto cio' che era stato chiesto». Senza di essi il cancello lasciava
    # passare il primo task di cinque, purche' qualcosa fosse verde.
    mancanti = ledger.unmet_requirements()
    if mancanti:
        elenco = "; ".join(f"#{r.id} {r.text}" for r in mancanti[:4])
        resto = f" (e altri {len(mancanti) - 4})" if len(mancanti) > 4 else ""
        motivi.append(
            f"Criteri di accettazione non ancora soddisfatti: {elenco}{resto}. "
            "Completali, poi richiama complete_goal dichiarando per OGNUNO "
            'la prova, nella forma {"criteria": [{"id": "1", "evidence": '
            '"file o comando che lo dimostra"}]}.'
        )
        dettagli["unmet"] = [r.to_dict() for r in mancanti]

    # Un piano dichiarato e poi lasciato a meta' e' la stessa promessa non
    # mantenuta, in un'altra forma. Ma quando i criteri sono tutti provati il
    # contratto e' rispettato: i task ancora aperti sono passi del piano che il
    # lavoro ha gia' coperto, e pretendere un turno per segnarli costa e basta.
    aperti = ledger.open_tasks()
    if aperti and ledger.has_spec() and not mancanti:
        ledger.chiudi_task_coperti()
        aperti = ledger.open_tasks()
    if aperti:
        elenco = "; ".join(f"#{t.get('id', '?')} {t.get('title', '')}" for t in aperti[:4])
        motivi.append(
            f"Nel piano ci sono ancora task non chiusi: {elenco}. "
            "Eseguili, oppure aggiorna la pipeline segnandoli 'skipped' "
            "e spiegando perche' non servono."
        )
        dettagli["open_tasks"] = aperti[:8]

    # Un file che non compila rende irrilevante ogni altra prova: qualunque
    # cosa sia passata, e' passata senza toccarlo.
    rotti = ledger.broken_files()
    if rotti:
        elenco = "; ".join(f"`{f['path']}` ({f['error']})" for f in rotti[:3])
        motivi.append(
            f"Ci sono file con errori di sintassi: {elenco}. "
            "Correggili con edit_file prima di completare: un file che non "
            "compila non e' consegnabile, qualunque test sia passato."
        )

    if ledger.has_modifications():
        esito = _esito_verifica(ledger)
    elif ledger.is_exploration_task():
        # Esplorazione con criteri ancora aperti: l'unica mancanza sono loro.
        esito = {"allowed": True, "mode": "exploration",
                 "evidence": {"read_files": ledger.read_files,
                              "scanned_count": len(ledger._files)}}
    else:
        esito = {
            "allowed": False,
            "reason": (
                "Nessun file risulta creato o modificato in questa sessione. "
                "Non puoi dichiarare completato un obiettivo di sviluppo senza "
                "aver scritto codice reale con write_file o edit_file."
            ),
        }
    if not esito["allowed"] and not rotti:
        motivi.append(esito["reason"])

    if not motivi:
        return esito
    if len(motivi) == 1:
        motivo = motivi[0]
    else:
        motivo = (
            f"Prima di chiudere mancano {len(motivi)} cose: sistemale tutte, poi "
            "richiama complete_goal una volta sola. "
            + " ".join(f"{n}) {m}" for n, m in enumerate(motivi, start=1))
        )
    return {"allowed": False, "reason": motivo, **dettagli}


def _esito_verifica(ledger: DevSessionLedger) -> Dict[str, Any]:
    """Il verdetto del cancello sulle verifiche, per una sessione che ha modificato file."""
    # Ammorbidire il cancello per modifiche non-python (CSS, MD, JSON, HTML, asset)
    # Se le uniche modifiche sono di quel tipo, accettiamo lint/build/sintassi come prova.
    only_non_py = all(
        not p.lower().endswith('.py')
        for p in ledger.modified_files
    ) if ledger.modified_files else False
    
    verification = ledger.last_verification()
    if verification is None:
        return {
            "allowed": False,
            "reason": (
                "Hai modificato dei file ma non hai ancora VERIFICATO nulla. "
                "Esegui con `terminal` almeno un test, un lint o un import del "
                "codice che hai scritto (es. `python -m pytest`, `python -m "
                "py_compile <file>`, `npm run build`) e ottieni exit code 0, "
                "poi richiama complete_goal."
            ),
        }
    fallite = ledger.failed_verifications()
    if fallite:
        elenco = "; ".join(f"`{c['command']}`" for c in fallite[:3])
        return {
            "allowed": False,
            "reason": (
                f"Ci sono verifiche ancora fallite: {elenco}. "
                "Una verifica diversa passata dopo non le sostituisce: "
                "rispondevano a domande diverse. Correggi e rilancia "
                "OGNUNA di esse con esito positivo."
            ),
        }

    if not verification["ok"]:
        # Se le modifiche sono solo su file non-python (CSS, MD, JSON, HTML) e la verifica fallita
        # non e' un test pytest, possiamo ammorbidire il blocco se c'e' una prova sintattica o di build.
        if only_non_py and "pytest" not in verification["command"]:
            return {
                "allowed": True,
                "mode": "coding_non_py_soft",
                "evidence": {
                    "modified_files": ledger.modified_files,
                    "verified_by": f"{verification['command']} (soft-pass per asset non-python)",
                },
            }
        return {
            "allowed": False,
            "reason": (
                f"L'ultima verifica eseguita e fallita: `{verification['command']}`. "
                "Il codice non e in uno stato consegnabile: correggilo e rilancia "
                "la verifica con esito positivo."
            ),
        }

    v_summary = (verification.get("verification") or {}).get("summary")
    v_label = f"{verification['command']} ({v_summary})" if v_summary else verification["command"]
    return {
        "allowed": True,
        "mode": "coding",
        "evidence": {
            "modified_files": ledger.modified_files,
            "verified_by": v_label,
        },
    }
