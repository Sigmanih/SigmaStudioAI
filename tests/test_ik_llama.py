"""I GGUF con i tipi di ik_llama: riconosciuti dall'intestazione, avviati col suo server e i suoi flag.

Nessun server parte: si prova il riconoscimento su un GGUF minimo scritto qui e la
traduzione del comando, che e' dove l'avvio fallirebbe.
"""
import struct

import pytest

from core.engine.backends.llamaserver_backend import comando_per_ik
from core.engine.model_inspector import TIPI_GGML_UPSTREAM, ModelFacts, ModelInspector

pytestmark = pytest.mark.motore


def _gguf(percorso, tipi):
    """Un GGUF con soli tensori 1D dei tipi dati e nessun dato: basta all'intestazione."""
    def stringa(s):
        b = s.encode()
        return struct.pack("<Q", len(b)) + b
    corpo = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tipi)) + struct.pack("<Q", 0)
    for i, t in enumerate(tipi):
        corpo += stringa(f"blk.{i}.w") + struct.pack("<I", 1) + struct.pack("<Q", 256) \
            + struct.pack("<I", t) + struct.pack("<Q", i * 256)
    percorso.write_bytes(corpo + b"\0" * 64)
    return percorso


@pytest.mark.parametrize("tipi, atteso", [([12, 14], ""), ([12, 154], "ik_llama"), ([TIPI_GGML_UPSTREAM], "ik_llama")])
def test_il_runtime_si_riconosce_dai_tipi_dei_tensori(tmp_path, tipi, atteso):
    facts = ModelFacts(path=str(tmp_path), name="prova")
    ModelInspector._read_gguf_tensor_sizes(facts, [str(_gguf(tmp_path / "m.gguf", tipi))])
    assert facts.runtime_richiesto == atteso


def test_il_comando_si_traduce_per_ik():
    comando = ["srv", "-m", "x.gguf", "--jinja", "-np", "2", "-cb", "--cache-reuse", "256",
               "-fa", "on", "-ctk", "q8_0", "--load-mode", "mlock", "--reasoning-budget", "4096",
               "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]
    tradotto = comando_per_ik(comando)
    assert "--cache-reuse" not in tradotto and "--load-mode" not in tradotto
    assert tradotto[tradotto.index("-np") + 1] == "1"
    assert tradotto[-2:] == ["--spec-type", "mtp:n_max=3"]
    assert "--no-mmap" in tradotto and "--mlock" in tradotto
    assert tradotto[tradotto.index("--reasoning-budget") + 1] == "4096"


def test_le_altre_bozze_si_tolgono_invece_di_far_rifiutare_l_avvio():
    tradotto = comando_per_ik(["srv", "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "8",
                               "--spec-ngram-simple-size-n", "1", "-c", "4096"])
    assert tradotto == ["srv", "-c", "4096"]


def _facts_ibridi(**campi):
    base = dict(path="x", name="prova", num_hidden_layers=64, head_dim=256, num_key_value_heads=4,
                layer_types=["full_attention" if i % 4 == 3 else "linear_attention" for i in range(64)])
    base.update(campi)
    return ModelFacts(**base)


def test_l_mtp_di_ik_raddoppia_la_cache_stimata():
    llama = ModelInspector.estimate_kv_cache_gb(_facts_ibridi(has_mtp=True), 32768)
    ik = ModelInspector.estimate_kv_cache_gb(_facts_ibridi(has_mtp=True, runtime_richiesto="ik_llama"), 32768)
    senza = ModelInspector.estimate_kv_cache_gb(_facts_ibridi(runtime_richiesto="ik_llama"), 32768)
    assert ik == pytest.approx(2 * llama, rel=0.01) and senza == llama


def test_con_ik_i_pesi_non_pagano_il_margine_del_15_per_cento():
    from core.engine import gguf_planner as G
    gib = 2**30
    hw = {"accelerators": [{"type": "NVIDIA_CUDA", "device_id": 0, "name": "gpu",
                            "total_vram_gb": 16.0, "free_vram_gb": 14.7}],
          "cpu": {"cores_physical": 12, "cores_logical": 24}, "system": {},
          "ram": {"total_gb": 64, "available_gb": 48}}
    # 13 GiB di pesi: col 15% non ci stanno in 14,1 GiB utili, con il buffer fisso di ik si'.
    llama = _facts_ibridi(total_bytes=13 * gib)
    ik = _facts_ibridi(total_bytes=13 * gib, runtime_richiesto="ik_llama")
    assert G._plan_settings(llama, hw, 8192)["n_gpu_layers"] != -1
    assert G._plan_settings(ik, hw, 8192)["n_gpu_layers"] == -1


def test_il_prefill_del_ragionamento_diventa_enable_thinking():
    from core.engine.backends.llamaserver_backend import LlamaServerBackend
    from core.engine.sampling import SamplingParams
    corpo = LlamaServerBackend._corpo_richiesta(
        "", "", [{"role": "system", "content": "s"}, {"role": "user", "content": "ciao"},
                 {"role": "assistant", "content": "<think>\n"}], SamplingParams())
    assert [m["role"] for m in corpo["messages"]] == ["system", "user"]
    assert corpo["chat_template_kwargs"]["enable_thinking"] is True
