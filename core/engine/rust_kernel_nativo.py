# ==============================================================================
# core/engine/rust_kernel_nativo.py — Il kernel Rust come processo locale
#
# Il kernel `sigma_engine_rust` e' un componente opzionale: senza il binario lo
# Studio funziona come prima, con llama-server attraverso il backend Python.
# Quando il binario c'e', lo Studio puo' avviarlo come processo figlio, senza
# Docker. L'avvio automatico e' spento di default: con il kernel acceso il
# registro dei backend lo preferisce a llama-server (punteggio 125 contro 110),
# e un cambio di percorso cosi' va acceso a ragion veduta, dopo aver misurato.
# ==============================================================================
from __future__ import annotations

import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from core import paths
from core.logger import get_logger

log = get_logger(__name__)

#: Nome del binario prodotto da `cargo build --release`.
NOME_BINARIO = "sigma_engine_rust"

#: Variabile che indica un binario preciso, prima di ogni ricerca.
VAR_BINARIO = "SIGMA_RUST_KERNEL_BIN"

#: Variabile che accende l'avvio automatico all'avvio dello Studio.
VAR_AUTOAVVIO = "SIGMA_RUST_KERNEL_AUTOSTART"

#: e_machine dell'intestazione ELF per le architetture su cui gira lo Studio.
_ELF_MACCHINE = {"x86_64": 0x3E, "amd64": 0x3E, "aarch64": 0xB7, "arm64": 0xB7}

_lock = threading.Lock()
_processo: Optional[subprocess.Popen] = None
_log_handle: Optional[Any] = None


def _nome_file() -> str:
    return NOME_BINARIO + (".exe" if sys.platform.startswith("win") else "")


def _cartella_progetto() -> Path:
    return paths.project_root() / "projects" / NOME_BINARIO


def candidati() -> List[Path]:
    """Dove cercare il binario, in ordine di preferenza.

    store/engine_runtime viene prima di target/: e' il posto dei runtime
    installati, mentre target/ cambia a ogni `cargo build` di chi sviluppa il
    kernel. Il target aarch64 esplicito copre la compilazione incrociata per
    il Raspberry Pi, che non finisce in target/release.
    """
    nome = _nome_file()
    store = paths.store_dir() / "engine_runtime"
    progetto = _cartella_progetto() / "target"
    lista: List[Path] = []
    esplicito = os.environ.get(VAR_BINARIO, "").strip()
    if esplicito:
        lista.append(Path(esplicito).expanduser())
    lista += [
        store / NOME_BINARIO / nome,
        store / nome,
        progetto / "release" / nome,
    ]
    if platform.machine().lower() in ("aarch64", "arm64"):
        lista.append(progetto / "aarch64-unknown-linux-gnu" / "release" / nome)
    return lista


def _architettura_compatibile(percorso: Path) -> bool:
    """Un ELF compilato per un'altra architettura non parte: meglio saperlo prima.

    Il caso e' concreto: target/release puo' contenere il binario Linux x86-64
    copiato fuori dal contenitore, che sul Raspberry Pi fallirebbe con un
    errore di formato poco leggibile.
    """
    if sys.platform.startswith("win"):
        return percorso.suffix.lower() == ".exe"
    try:
        with percorso.open("rb") as fh:
            testa = fh.read(20)
    except OSError as exc:
        log.debug("[KernelRust] %s non leggibile: %s", percorso, exc)
        return False
    if testa[:4] != b"\x7fELF":
        # Non ELF (per esempio Mach-O): lo decide il sistema all'avvio.
        return True
    attesa = _ELF_MACCHINE.get(platform.machine().lower())
    if attesa is None or len(testa) < 20:
        return True
    ordine = "little" if testa[5] == 1 else "big"
    return int.from_bytes(testa[18:20], ordine) == attesa


def trova_binario() -> Optional[Path]:
    """Il primo binario del kernel eseguibile su questa macchina, o None."""
    for percorso in candidati():
        try:
            if percorso.is_file() and _architettura_compatibile(percorso):
                return percorso
        except OSError as exc:
            log.debug("[KernelRust] candidato %s scartato: %s", percorso, exc)
    return None


def _porta_locale() -> Optional[int]:
    """La porta su cui lo Studio cerca il kernel, se l'indirizzo e' locale.

    Un indirizzo remoto vuol dire che il kernel lo gestisce qualcun altro:
    avviarne una copia qui non lo renderebbe raggiungibile a quell'indirizzo.
    """
    from core.engine.backends.sigmarust_backend import _DEFAULT_RUST_URL
    url = urlparse(_DEFAULT_RUST_URL)
    if url.hostname not in ("127.0.0.1", "localhost", "::1"):
        return None
    return url.port or 8090


def _ambiente(porta: int) -> Dict[str, str]:
    env = dict(os.environ)
    env["PORT"] = str(porta)
    # Solo loopback: fuori dal contenitore il kernel non va esposto in rete.
    env.setdefault("SIGMA_BIND_ADDR", "127.0.0.1")
    # Stesso file che legge sigmarust_backend._token_kernel.
    env.setdefault("SIGMA_ENGINE_TOKEN_FILE", str(paths.var_dir() / "engine_token"))
    lavoro = paths.var_dir() / "engine_workspace"
    lavoro.mkdir(parents=True, exist_ok=True)
    env.setdefault("SIGMA_WORKSPACE_ROOT", str(lavoro))
    env.setdefault("RUST_LOG", "info")
    # Il log va su file: senza colori ANSI resta leggibile.
    env.setdefault("NO_COLOR", "1")
    return env


def _coda_log(percorso: Path, righe: int = 8) -> str:
    try:
        testo = percorso.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(testo.strip().splitlines()[-righe:])


def stato() -> Dict[str, Any]:
    """Quello che serve a un pannello o a un log: binario, processo, salute."""
    from core.engine.backends.sigmarust_backend import _is_rust_kernel_online
    binario = trova_binario()
    proc = _processo
    return {
        "binario": str(binario) if binario else None,
        "avviato_dallo_studio": bool(proc and proc.poll() is None),
        "pid": proc.pid if proc and proc.poll() is None else None,
        "online": _is_rust_kernel_online(),
        "autoavvio": autoavvio_richiesto(),
    }


def avvia(attesa_s: float = 15.0) -> Dict[str, Any]:
    """Avvia il kernel come processo locale, se non risponde gia'.

    Non solleva: senza binario, o se il processo esce subito, restituisce un
    esito con il motivo e lo Studio prosegue con llama-server.
    """
    global _processo, _log_handle
    from core.engine.backends.sigmarust_backend import _is_rust_kernel_online

    with _lock:
        if _is_rust_kernel_online():
            # Un kernel gia' acceso (in Docker o lanciato a mano) va lasciato com'e'.
            return {"ok": True, "esito": "gia_attivo"}
        if _processo is not None and _processo.poll() is None:
            return {"ok": False, "esito": "in_avvio", "pid": _processo.pid}

        binario = trova_binario()
        if binario is None:
            return {
                "ok": False,
                "esito": "binario_assente",
                "motivo": (
                    "Binario del kernel Rust non trovato in "
                    + ", ".join(str(p) for p in candidati())
                    + ". Compilalo con `cargo build --release` in projects/sigma_engine_rust "
                    "o copialo in store/engine_runtime/sigma_engine_rust/."
                ),
            }
        porta = _porta_locale()
        if porta is None:
            return {"ok": False, "esito": "indirizzo_remoto",
                    "motivo": "SIGMA_RUST_ENGINE_URL non punta a questa macchina."}

        cartella_log = paths.var_dir() / "logs"
        cartella_log.mkdir(parents=True, exist_ok=True)
        percorso_log = cartella_log / "sigma_engine_rust.log"
        flags = 0
        if sys.platform.startswith("win"):
            flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        try:
            _log_handle = percorso_log.open("ab")
            _processo = subprocess.Popen(
                [str(binario)],
                cwd=str(paths.project_root()),
                env=_ambiente(porta),
                stdin=subprocess.DEVNULL,
                stdout=_log_handle,
                stderr=subprocess.STDOUT,
                creationflags=flags,
            )
        except OSError as exc:
            _chiudi_log()
            log.warning("[KernelRust] avvio di %s fallito: %s", binario, exc)
            return {"ok": False, "esito": "avvio_fallito", "motivo": str(exc)}

        log.info("[KernelRust] avviato %s (pid %s) sulla porta %s", binario, _processo.pid, porta)
        scadenza = time.monotonic() + attesa_s
        while time.monotonic() < scadenza:
            codice = _processo.poll()
            if codice is not None:
                coda = _coda_log(percorso_log)
                log.warning("[KernelRust] uscito subito con codice %s:\n%s", codice, coda)
                _processo = None
                _chiudi_log()
                return {"ok": False, "esito": "uscito", "codice": codice, "log": coda}
            if _is_rust_kernel_online(timeout_s=0.3):
                return {"ok": True, "esito": "avviato", "pid": _processo.pid,
                        "binario": str(binario)}
            time.sleep(0.25)
        # Ancora vivo ma muto: lo lasciamo andare, lo Studio continua senza.
        log.warning("[KernelRust] nessuna risposta da /health entro %.0f s", attesa_s)
        return {"ok": False, "esito": "nessuna_risposta", "pid": _processo.pid}


def _chiudi_log() -> None:
    global _log_handle
    if _log_handle is not None:
        try:
            _log_handle.close()
        except OSError as exc:
            log.debug("[KernelRust] chiusura log: %s", exc)
        _log_handle = None


def ferma(attesa_s: float = 5.0) -> bool:
    """Ferma il kernel solo se l'ha avviato lo Studio; True se c'era da fermarlo."""
    global _processo
    with _lock:
        proc = _processo
        _processo = None
        if proc is None or proc.poll() is not None:
            _chiudi_log()
            return False
        proc.terminate()
        try:
            proc.wait(timeout=attesa_s)
        except subprocess.TimeoutExpired:
            log.warning("[KernelRust] non si e' fermato in %.0f s: lo termino", attesa_s)
            proc.kill()
            try:
                proc.wait(timeout=attesa_s)
            except subprocess.TimeoutExpired:
                log.error("[KernelRust] pid %s ancora vivo dopo kill", proc.pid)
        _chiudi_log()
        log.info("[KernelRust] fermato (pid %s)", proc.pid)
        return True


def autoavvio_richiesto() -> bool:
    return os.environ.get(VAR_AUTOAVVIO, "").strip().lower() in ("1", "true", "si", "yes", "on")


def avvia_se_richiesto() -> Optional[Dict[str, Any]]:
    """Per l'avvio dello Studio: parte solo con SIGMA_RUST_KERNEL_AUTOSTART=1."""
    if not autoavvio_richiesto():
        return None
    esito = avvia()
    if not esito.get("ok"):
        log.info("[KernelRust] non attivo (%s): lo Studio usa llama-server. %s",
                 esito.get("esito"), esito.get("motivo", ""))
    return esito
