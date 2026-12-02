# ==============================================================================
# core/chat/history.py — Fitting a conversation into the window it has
#
# The old rule was `history_messages[-10:]`. Ten messages can be two hundred
# tokens or forty thousand, and the difference decides whether the model has
# room left to answer at all. Worse, nothing told the model that anything had
# been cut, so it would confidently contradict a decision made twelve turns ago
# as though it had never happened.
#
# Counting is done with the resident model's own tokenizer where there is one,
# and with a language-aware estimate where there is not -- a cloud provider, or
# a host with no local runtime. The estimate is deliberately pessimistic: an
# overestimate drops one message too many, an underestimate overflows the
# window and loses the whole turn.
# ==============================================================================
from typing import Any, Callable, Dict, List, Optional, Tuple

from core.logger import get_logger

log = get_logger(__name__)

# Italian runs to roughly three characters per token on the multilingual
# vocabularies these models use -- markedly denser than English. Dividing by
# four, the usual English rule of thumb, understates an Italian prompt by about
# a quarter, which is exactly the direction that overflows a context window.
_CHARS_PER_TOKEN_FALLBACK = 3.0

# Per-message overhead for the chat template's role markers and separators.
_MESSAGE_FRAMING_TOKENS = 4

# Never trim below this: an assistant that cannot see the exchange immediately
# before the current question is not saving context, it is losing the thread.
_MIN_KEPT_MESSAGES = 2


def estimate_tokens(text: str, tokenizer: Any = None) -> int:
    """Token count for a piece of text, exact where possible."""
    if not text:
        return 0
    if tokenizer is not None:
        try:
            return len(tokenizer.encode(text, add_special_tokens=False))
        except Exception:
            try:                                   # llama.cpp handles bytes
                return len(tokenizer.tokenize(text.encode("utf-8")))
            except Exception:
                pass
    return int(len(text) / _CHARS_PER_TOKEN_FALLBACK) + 1


def resident_tokenizer() -> Any:
    """
    The tokenizer of whatever model is loaded, or None.

    Tolerant by construction: this runs on hosts with no engine package at all,
    and a missing tokenizer must cost accuracy, not the request.
    """
    try:
        from core.engine import sigma_engine
    except Exception:
        return None

    tokenizer = getattr(sigma_engine, "tokenizer_instance", None)
    if tokenizer is not None:
        return tokenizer

    backend = getattr(sigma_engine, "active_backend_instance", None)
    llm = getattr(backend, "_llm", None) if backend is not None else None
    return llm                                     # exposes .tokenize(bytes)


#: Ampiezza di un blocco di taglio, in frazione del budget. Si toglie un blocco intero alla volta:
#: dopo un taglio la finestra ha di nuovo questo margine, e per tutti quei turni l'inizio del
#: prompt resta identico e llama-server ne riusa la cache invece di rileggerlo da capo.
_BLOCCO_TAGLIO = 0.4


def punto_di_taglio(costi: List[int], budget_tokens: int) -> int:
    """Indice del primo messaggio tenuto: tutto cio' che lo precede resta fuori.

    Due regole. La coda tenuta e' sempre contigua: saltare un messaggio lungo e
    tenerne uno piu' vecchio mostrava al modello una conversazione con un buco in
    mezzo. E i punti di taglio dipendono solo dai token accumulati dall'inizio della
    conversazione, che non cambiano piu' una volta scritti: il taglio resta fermo da
    un turno all'altro e scatta di un blocco intero solo quando la finestra si riempie.
    Togliere ogni volta il minimo spostava l'inizio del prompt a ogni turno, e con la
    finestra piena ogni risposta rileggeva l'intera storia.
    """
    n = len(costi)
    if n == 0 or sum(costi) <= budget_tokens:
        return 0
    # Il pavimento vince sul budget: una finestra che non regge l'ultimo scambio e'
    # un problema di collocazione, e mandare niente lo nasconderebbe.
    massimo = max(n - _MIN_KEPT_MESSAGES, 0)
    blocco = max(int(budget_tokens * _BLOCCO_TAGLIO), 1)
    coda = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        coda[i] = coda[i + 1] + costi[i]
    accumulato, gradino = 0, 1
    for i in range(1, massimo + 1):
        accumulato += costi[i - 1]
        if accumulato < gradino * blocco:
            continue
        gradino = accumulato // blocco + 1
        if coda[i] <= budget_tokens:
            return i
    # Nessun confine di blocco basta (messaggi enormi): il taglio minimo, sempre contiguo.
    for i in range(1, massimo + 1):
        if coda[i] <= budget_tokens:
            return i
    return massimo


def trim_history(
    messages: List[Dict[str, str]],
    budget_tokens: int,
    tokenizer: Any = None,
    count: Optional[Callable[[str], int]] = None,
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    """
    The newest slice of a conversation that fits in `budget_tokens`.

    Walks backwards from the most recent turn, because recency is what a reply
    depends on, and stops when the next message would not fit. Returns the kept
    messages in their original order, plus a report of what was left out so the
    caller can tell the model rather than let it assume.
    """
    if not messages:
        return [], {"kept": 0, "dropped": 0, "tokens": 0, "budget": budget_tokens}

    measure = count or (lambda text: estimate_tokens(text, tokenizer))
    costi = [measure(m.get("content", "")) + _MESSAGE_FRAMING_TOKENS for m in messages]
    taglio = punto_di_taglio(costi, budget_tokens)
    kept = list(messages[taglio:])
    used = sum(costi[taglio:])
    dropped = taglio

    report = {
        "kept": len(kept),
        "dropped": dropped,
        "tokens": used,
        "budget": budget_tokens,
        "exact": tokenizer is not None,
        "cut": taglio,
    }
    if dropped:
        log.info(
            "[History] %d/%d messaggi tenuti (~%d token su %d disponibili)",
            len(kept), len(messages), used, budget_tokens,
        )
    return kept, report


def dropped_notice(report: Dict[str, Any]) -> str:
    """
    One line telling the model what it can no longer see.

    Without it the model treats a truncated history as a complete one, which is
    how it ends up contradicting something the user agreed to earlier and
    sounding careless rather than merely limited.
    """
    dropped = report.get("dropped", 0)
    if not dropped:
        return ""
    return (
        f"_[{dropped} messaggi precedenti non rientrano nella finestra di "
        f"contesto e non ti sono stati mostrati. Se la richiesta dipende da "
        f"qualcosa che non vedi, chiedilo invece di darlo per scontato.]_"
    )


# Most of the window may not be set aside for a reply that will almost never be
# that long. The deep profiles cap an answer at 32768 tokens on a window of the
# same size, so treating that cap as a reservation left the history exactly
# nothing: a single question about mathematics or code collapsed the
# conversation to the last exchange, and the assistant appeared to forget
# everything the moment the subject turned technical.
_MAX_ANSWER_RESERVE_FRACTION = 4          # at most a quarter of the window
_MIN_ANSWER_RESERVE_TOKENS = 1024


#: Quanta storia tenere attiva, in token, anche quando la finestra e' molto piu' grande.
#: A ogni token l'attenzione rilegge tutto il contesto: sigma-fr994 genera a 71 t/s con
#: 6,6k token, 60 con 27k, 46 con 54k, 35 con 83k (5070 Ti, 1/12/2026). Oltre, la chat
#: riassume e l'agente archivia (richiama_contesto); la finestra grande resta per gli
#: input grandi del turno corrente, che non sono storia.
CONTESTO_DI_LAVORO_TOKEN = 24576


def history_budget(
    context_window: int,
    fixed_tokens: int,
    reserve_for_answer: int,
) -> int:
    """
    How many tokens the history may occupy.

    The window has to hold three things: the parts that are not negotiable (the
    system prompt, the volatile context, the question), the history, and room
    for the answer. The history is the only elastic one, so it gets what is
    left.

    The reply's share is bounded, because a profile's max_tokens is a ceiling on
    how long an answer *may* run, not a prediction of how long it will. Reserving
    the ceiling means the rarest case dictates every ordinary one.
    """
    if context_window <= 0:
        return 8192                                # unknown window: stay modest

    reserve = min(
        reserve_for_answer,
        max(context_window // _MAX_ANSWER_RESERVE_FRACTION,
            _MIN_ANSWER_RESERVE_TOKENS),
    )
    return min(max(context_window - fixed_tokens - reserve, 0), CONTESTO_DI_LAVORO_TOKEN)
