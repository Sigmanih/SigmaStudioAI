"""Contesto automatico: con 0 il pianificatore sceglie la finestra piu' grande che la scheda regge.

Sigma e' ibrido: 16 layer di attenzione piena su 64, quindi la cache cresce poco per token
e i 32k fissi lasciavano gigabyte di VRAM inutilizzati sulla 5070 Ti.
"""
import pytest

from core.engine import gguf_planner as gp
from core.engine.model_inspector import ModelFacts

pytestmark = pytest.mark.motore

_GIB = 2**30


def _sigma(max_pos=262144):
    tipi = (["linear_attention"] * 3 + ["full_attention"]) * 16 + ["full_attention"]
    return ModelFacts(path="x", name="sigma", weight_format="gguf", model_type="qwen35",
                      num_hidden_layers=65, hidden_size=5120, num_attention_heads=24, num_key_value_heads=4,
                      head_dim=256, vocab_size=248320, layer_types=tipi, has_mtp=True,
                      max_position_embeddings=max_pos,
                      total_bytes=int(11.72 * _GIB), host_only_bytes=int(0.81 * _GIB))


def _gpu(libera):
    return {"accelerators": [{"type": "NVIDIA_CUDA", "total_vram_gb": 16.3, "free_vram_gb": libera}],
            "ram": {"total_gb": 93.7, "available_gb": 60.0}}


def test_con_la_scheda_libera_sale_oltre_i_32k_tenendo_tutti_i_pesi():
    piano = gp._plan_settings(_sigma(), _gpu(15.1), 0)
    assert piano["n_ctx"] > gp.CONTESTO_BASE
    assert piano["n_gpu_layers"] == -1
    assert piano["kv_quant"] == "q8_0"


def test_non_supera_il_contesto_di_addestramento():
    piano = gp._plan_settings(_sigma(max_pos=40960), _gpu(15.9), 0)
    assert piano["n_ctx"] <= 40960


def test_con_poca_vram_si_comporta_come_prima():
    """Nessun gradino sopra i 32k ci sta: decide la trattativa di sempre, partendo da 32k."""
    assert gp._plan_settings(_sigma(), _gpu(14.0), 0) == gp._plan_settings(_sigma(), _gpu(14.0), 32768)


def test_una_richiesta_esplicita_resta_quella():
    assert gp._plan_settings(_sigma(), _gpu(15.1), 32768)["n_ctx"] == 32768


def test_sigma_max_context_vince_sull_automatico(monkeypatch):
    monkeypatch.setenv("SIGMA_MAX_CONTEXT", "16384")
    assert gp._plan_settings(_sigma(), _gpu(15.1), 0)["n_ctx"] <= 16384


def test_senza_gpu_resta_il_tetto_della_cpu():
    """Sul Raspberry Pi il prefill di finestre lunghe costerebbe minuti."""
    cpu = {"accelerators": [], "cpu": {"cores_physical": 4}, "ram": {"total_gb": 8, "available_gb": 6}}
    assert gp._plan_settings(_sigma(), cpu, 0)["n_ctx"] <= gp._CPU_CONTEXT_CEILING


def test_il_motore_conserva_lo_zero_come_automatico():
    from core.engine.unified_runtime import UniversalSigmaEngine
    motore = UniversalSigmaEngine.__new__(UniversalSigmaEngine)
    assert motore.request_context(0) == 0
    assert motore.request_context(1000) == 4096
    assert motore.request_context(65536) == 65536


def test_il_pianificatore_safetensors_tratta_lo_zero_come_32k():
    from core.engine.memory_planner import MemoryPlanner
    piano = MemoryPlanner.build_plan(_sigma(), _gpu(15.1), context_tokens=0)
    assert piano.requested_context_tokens == 32768
