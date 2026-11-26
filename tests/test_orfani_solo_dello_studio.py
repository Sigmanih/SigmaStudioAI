"""La pulizia dei processi orfani non tocca processi altrui, e mai dai test.

Il 26/11/2026 ogni corsa di pytest terminava all'uscita tutti i llama-server,
llama-quantize e pytest della macchina: raccogliere i test importa
sigma_server.py, che imposta SIGMA_SERVER_RUNNING, e l'atexit della pulizia lo
prendeva per il server vero. Sono morti benchmark e quantizzazioni di un'altra
sessione, con il genitore vivo e l'eseguibile fuori dallo Studio.

Qui psutil e' sempre simulato: nessuna prova termina processi reali.
"""
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from core.system import system_cleanup as sc


class _ProcFinto:
    def __init__(self, pid, name, exe, cmdline=None):
        self.info = {"pid": pid, "name": name, "exe": exe,
                     "cmdline": cmdline or [exe or name], "memory_info": None, "ppid": 1}


class TestRilevamento(unittest.TestCase):

    def _rileva(self, processi, genitori_vivi):
        with patch("psutil.process_iter", return_value=processi), \
             patch.object(sc, "_get_protected_pids", return_value=set()), \
             patch.object(sc, "_genitore_vivo", side_effect=lambda p: p.info["pid"] in genitori_vivi):
            return {i["pid"] for i in sc.detect_orphan_processes(0)["items"]}

    def test_llama_con_genitore_vivo_non_e_orfano(self):
        from core import paths
        exe = str(paths.store_dir() / "engine_runtime" / "b11600" / "llama-quantize.exe")
        self.assertEqual(self._rileva([_ProcFinto(10, "llama-quantize.exe", exe)], {10}), set())

    def test_llama_fuori_dallo_studio_non_e_orfano(self):
        fuori = str(Path(os.sep) / "altrove" / "llama-server.exe")
        self.assertEqual(self._rileva([_ProcFinto(11, "llama-server.exe", fuori)], set()), set())

    def test_llama_dello_studio_senza_genitore_e_orfano(self):
        from core import paths
        exe = str(paths.store_dir() / "engine_runtime" / "b11600" / "llama-server.exe")
        self.assertEqual(self._rileva([_ProcFinto(12, "llama-server.exe", exe)], set()), {12})

    def test_pytest_con_genitore_vivo_non_e_orfano(self):
        proc = _ProcFinto(13, "python.exe", "python.exe", ["python", "-m", "pytest", "-m", "base"])
        self.assertEqual(self._rileva([proc], {13}), set())


class TestNessunaTerminazioneDaiTest(unittest.TestCase):

    def test_sotto_pytest_non_termina_niente(self):
        moduli = dict(sys.modules)
        moduli.setdefault("pytest", types.ModuleType("pytest"))
        with patch.dict(sys.modules, moduli), \
             patch("psutil.Process", side_effect=AssertionError("processo reale toccato")):
            esito = sc.terminate_orphan_processes(0, [{"pid": 4242, "category": "llama_engine"}])
        self.assertEqual(esito["count"], 0)

    def test_importare_sigma_server_non_fa_di_questo_processo_il_server(self):
        with patch.dict(os.environ, {"SIGMA_SERVER_RUNNING": "1"}):
            self.assertFalse(sc._e_il_server())


if __name__ == "__main__":
    unittest.main()
