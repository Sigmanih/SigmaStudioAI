# ==============================================================================
# tests/test_radix_cache_integration.py — Test Integrazione Radix Prefix Cache
# ==============================================================================
import unittest
from unittest.mock import MagicMock, patch

from core.engine.backends.sigmarust_backend import SigmaRustBackend


class TestRadixCacheIntegration(unittest.TestCase):
    """Il tokenizer del kernel Rust: niente id inventati quando il kernel e' spento.

    La chat non consulta piu' la cache radix del kernel (era solo telemetria
    sul percorso critico): resta da provare il client.
    """

    def test_sigmarust_backend_tokenize_offline_non_inventa_id(self):
        backend = SigmaRustBackend(endpoint_url="http://127.0.0.1:1")
        with patch("core.engine.backends.sigmarust_backend.urllib.request.urlopen",side_effect=OSError("offline")):
            with self.assertRaisesRegex(RuntimeError,"Tokenizer"):
                backend.tokenize("Sigma Studio Kernel Rust")

    def test_sigmarust_backend_empty_tokenize(self):
        backend = SigmaRustBackend()
        self.assertEqual(backend.tokenize(""), [])
        self.assertEqual(backend.tokenize(None), [])
