"""Su una scheda sola il margine sui pesi e' piu' stretto: sigma con la testa MTP deve tenere i 32k."""
import pytest

from core.engine import gguf_planner as gp
from core.engine.model_inspector import ModelFacts

pytestmark = pytest.mark.motore

_GIB = 2**30


def _sigma_mtp():
    # Le misure del file reale: 65 blocchi (64 + MTP), 11,72 GiB di cui 0,81 di embedding in RAM.
    tipi = (["linear_attention"] * 3 + ["full_attention"]) * 16 + ["full_attention"]
    return ModelFacts(path="x", name="sigma", weight_format="gguf", model_type="qwen35",
                      num_hidden_layers=65, hidden_size=5120, num_attention_heads=24, num_key_value_heads=4,
                      head_dim=256, vocab_size=248320, layer_types=tipi, has_mtp=True,
                      total_bytes=int(11.72 * _GIB), host_only_bytes=int(0.81 * _GIB))


def _macchina(*schede):
    return {"accelerators": [{"type": "NVIDIA_CUDA", "total_vram_gb": 16.3, "free_vram_gb": v} for v in schede],
            "ram": {"total_gb": 93.7, "available_gb": 60.0}}


def test_il_fattore_singolo_e_piu_stretto_di_quello_diviso():
    assert gp._GGUF_OVERHEAD_FACTOR_SINGLE_GPU < gp._GGUF_OVERHEAD_FACTOR


def test_sigma_con_mtp_tiene_32k_q8_su_una_5070_ti():
    piano = gp._plan_settings(_sigma_mtp(), _macchina(14.68), 32768)
    assert piano["n_ctx"] == 32768
    assert piano["kv_quant"] == "q8_0"
    assert piano["n_gpu_layers"] == -1


def test_layers_that_fit_usa_il_fattore_ricevuto():
    # 10 GB di pesi su 12 utilizzabili: con 1,20 non entrano, con 1,15 si'.
    assert gp._layers_that_fit(10.0, 40, 12.0, 0.4) != -1
    assert gp._layers_that_fit(10.0, 40, 12.0, 0.4, overhead=1.15) == -1
