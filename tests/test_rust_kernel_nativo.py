"""Il kernel Rust come processo locale: opzionale, mai necessario.

Senza binario lo Studio deve comportarsi come prima; con il binario parte solo
su richiesta, perche' la sua presenza cambia il backend scelto per i GGUF.
"""
import platform
import struct
import sys
from pathlib import Path

import pytest

from core.engine import rust_kernel_nativo as kn


@pytest.fixture
def radice(tmp_path, monkeypatch):
    from core import paths
    monkeypatch.setattr(paths, "project_root", lambda: tmp_path)
    monkeypatch.setattr(paths, "store_dir", lambda: tmp_path / "store")
    monkeypatch.setattr(paths, "var_dir", lambda: tmp_path / "var")
    monkeypatch.delenv(kn.VAR_BINARIO, raising=False)
    monkeypatch.delenv(kn.VAR_AUTOAVVIO, raising=False)
    return tmp_path


def _nome():
    return "sigma_engine_rust" + (".exe" if sys.platform.startswith("win") else "")


def test_senza_binario_nessun_avvio(radice, monkeypatch):
    from core.engine.backends import sigmarust_backend
    monkeypatch.setattr(sigmarust_backend, "_is_rust_kernel_online", lambda *a, **kw: False)
    assert kn.trova_binario() is None
    esito = kn.avvia(attesa_s=0.1)
    assert esito["ok"] is False and esito["esito"] == "binario_assente"
    assert "cargo build --release" in esito["motivo"]


def test_autoavvio_spento_di_default(radice, monkeypatch):
    monkeypatch.setattr(kn, "avvia", lambda *a, **kw: pytest.fail("avviato senza richiesta"))
    assert kn.avvia_se_richiesto() is None


def test_store_viene_prima_di_target(radice):
    store = radice / "store" / "engine_runtime" / "sigma_engine_rust" / _nome()
    target = radice / "projects" / "sigma_engine_rust" / "target" / "release" / _nome()
    for p in (store, target):
        p.parent.mkdir(parents=True)
        p.write_bytes(b"MZ" if sys.platform.startswith("win") else b"#!/bin/sh\n")
    assert kn.trova_binario() == store


@pytest.mark.skipif(sys.platform.startswith("win"), reason="controllo ELF solo fuori da Windows")
def test_elf_di_altra_architettura_scartato(radice, monkeypatch):
    p = radice / "store" / "engine_runtime" / _nome()
    p.parent.mkdir(parents=True)
    testa = b"\x7fELF" + bytes([2, 1]) + bytes(12) + struct.pack("<H", 0x3E)
    p.write_bytes(testa + bytes(64))
    monkeypatch.setattr(platform, "machine", lambda: "aarch64")
    assert kn.trova_binario() is None
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    assert kn.trova_binario() == p


def test_kernel_gia_acceso_non_viene_duplicato(radice, monkeypatch):
    from core.engine.backends import sigmarust_backend
    monkeypatch.setattr(sigmarust_backend, "_is_rust_kernel_online", lambda *a, **kw: True)
    monkeypatch.setattr(kn.subprocess, "Popen", lambda *a, **kw: pytest.fail("secondo kernel"))
    assert kn.avvia()["esito"] == "gia_attivo"


def test_messaggio_di_disponibilita_senza_docker(radice, monkeypatch):
    from core.engine.backends import sigmarust_backend
    monkeypatch.setattr(sigmarust_backend, "_is_rust_kernel_online", lambda *a, **kw: False)
    ok, motivo = sigmarust_backend.SigmaRustBackend.availability()
    assert not ok
    assert "docker" not in motivo.lower()
    assert "llama-server" in motivo


def test_ferma_non_tocca_processi_altrui(radice):
    assert kn.ferma() is False
