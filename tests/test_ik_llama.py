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


def test_con_ik_i_valori_della_cache_scendono_a_4_bit_con_hadamard():
    # K q8 / V q4 ruotata: stessa perplessita' di f16 a 32k, un quarto di cache in meno.
    q8 = comando_per_ik(["srv", "-ctk", "q8_0", "-ctv", "q8_0", "-c", "8192"])
    assert q8 == ["srv", "-ctk", "q8_0", "-ctv", "q4_0", "-vhad", "-c", "8192"]
    q4 = comando_per_ik(["srv", "-ctk", "q4_0", "-ctv", "q4_0"])
    assert q4 == ["srv", "-ctk", "q4_0", "-ctv", "q4_0", "-vhad", "-khad"]


def test_con_ik_il_contesto_automatico_conta_la_cache_ridotta():
    from core.engine import gguf_planner as G
    llama = _facts_ibridi(has_mtp=True)
    ik = _facts_ibridi(has_mtp=True, runtime_richiesto="ik_llama")
    assert G._frazione_q8(llama) == 0.5
    assert G._frazione_q8(ik) == pytest.approx(52 / 128)


def test_le_altre_bozze_si_tolgono_invece_di_far_rifiutare_l_avvio():
    tradotto = comando_per_ik(["srv", "--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "8",
                               "--spec-ngram-simple-size-n", "1", "-c", "4096"])
    assert tradotto == ["srv", "-c", "4096"]


def _facts_ibridi(**campi):
    base = dict(path="x", name="prova", num_hidden_layers=64, head_dim=256, num_key_value_heads=4,
                layer_types=["full_attention" if i % 4 == 3 else "linear_attention" for i in range(64)])
    base.update(campi)
    return ModelFacts(**base)


def test_l_mtp_di_ik_conta_come_un_layer_di_attenzione_in_piu():
    llama = ModelInspector.estimate_kv_cache_gb(_facts_ibridi(has_mtp=True), 32768)
    ik = ModelInspector.estimate_kv_cache_gb(_facts_ibridi(has_mtp=True, runtime_richiesto="ik_llama"), 32768)
    senza = ModelInspector.estimate_kv_cache_gb(_facts_ibridi(runtime_richiesto="ik_llama"), 32768)
    # 16 layer di attenzione su 64: lo strato MTP e' il diciassettesimo.
    assert ik == pytest.approx(llama * 17 / 16, rel=0.01) and senza == llama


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


def _gguf_nominato(percorso, nomi, passo=256):
    """Un GGUF con tensori dei nomi dati, ognuno lungo `passo` byte: basta a contarne il peso."""
    def stringa(s):
        b = s.encode()
        return struct.pack("<Q", len(b)) + b
    corpo = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(nomi)) + struct.pack("<Q", 0)
    for i, nome in enumerate(nomi):
        corpo += stringa(nome) + struct.pack("<I", 1) + struct.pack("<Q", 256) \
            + struct.pack("<I", 8) + struct.pack("<Q", i * passo)
    corpo += b"\0" * (-len(corpo) % 32)
    percorso.write_bytes(corpo + b"\0" * (passo * len(nomi)))
    return percorso


def test_l_ispettore_conta_le_ffn_dense_di_ogni_layer(tmp_path):
    nomi = ["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight",
            "blk.0.attn_q.weight", "blk.1.ffn_down.weight", "blk.1.ffn_down_exps.weight"]
    facts = ModelFacts(path=str(tmp_path), name="prova")
    ModelInspector._read_gguf_tensor_sizes(facts, [str(_gguf_nominato(tmp_path / "m.gguf", nomi))])
    # Gli esperti hanno il loro conto: le FFN dense sono solo gate, up e down del layer.
    assert facts.ffn_bytes_per_layer == [3 * 256, 256]


def _scheda(libera):
    return {"accelerators": [{"type": "NVIDIA_CUDA", "device_id": 0, "name": "gpu",
                              "total_vram_gb": 8.0, "free_vram_gb": libera}],
            "cpu": {"cores_physical": 12, "cores_logical": 24}, "system": {},
            "ram": {"total_gb": 64, "available_gb": 48}}


def _sigma_compresso(**campi):
    # Come sigma-fr994: 9,5 GiB sulla scheda, di cui 6 di FFN, quelle dei primi layer piu' leggere.
    mib = 2**20
    base = dict(total_bytes=int(9.5 * 2**30), runtime_richiesto="ik_llama", has_mtp=True,
                ffn_bytes_per_layer=[68 * mib] * 32 + [118 * mib] * 32)
    base.update(campi)
    return _facts_ibridi(**base)


def test_su_una_scheda_piccola_vanno_in_ram_le_ffn_dei_primi_layer():
    from core.engine import gguf_planner as G
    piano = G._plan_settings(_sigma_compresso(), _scheda(7.6), 0)
    quanti = piano["ffn_layers_on_host"]
    assert piano["n_gpu_layers"] == -1 and 0 < quanti < 64
    assert piano["override_tensor"] == (
        r"blk\.(" + "|".join(str(i) for i in range(quanti)) + r")\.ffn_(gate|up|down)\.weight=CPU")
    # La cache resta sulla scheda: non serve stringere la finestra per far posto ai layer.
    assert piano["n_ctx"] == 32768 and piano["kv_quant"] == "q8_0"
    assert piano["forecast"]["placement"] == "ffn_on_host"
    assert piano["n_threads"] > 6


def test_senza_il_conto_delle_ffn_si_tolgono_layer_interi():
    from core.engine import gguf_planner as G
    piano = G._plan_settings(_sigma_compresso(ffn_bytes_per_layer=[]), _scheda(7.6), 0)
    assert piano["n_gpu_layers"] not in (-1, 0) and "override_tensor" not in piano


def test_se_il_modello_entra_le_ffn_restano_sulla_scheda():
    from core.engine import gguf_planner as G
    piano = G._plan_settings(_sigma_compresso(), _scheda(14.7), 0)
    assert piano["n_gpu_layers"] == -1 and "override_tensor" not in piano


def test_la_cache_dei_prompt_in_ram_segue_la_ram_libera():
    from core.engine import gguf_planner as G
    ik = _sigma_compresso()
    grande = dict(_scheda(14.7), ram={"total_gb": 94, "available_gb": 80})
    piccola = dict(_scheda(14.7), ram={"total_gb": 8, "available_gb": 1.5})
    assert G._plan_settings(ik, grande, 0)["cache_ram_mib"] == 20480
    assert G._plan_settings(ik, piccola, 0)["cache_ram_mib"] == 0
    # llama.cpp non la dichiara: nessun flag.
    llama = _sigma_compresso(runtime_richiesto="")
    assert "cache_ram_mib" not in G._plan_settings(llama, grande, 0)


def test_lo_stadio_suffix_precede_l_mtp():
    tradotto = comando_per_ik(["srv", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"], 12)
    tipi = [tradotto[i + 1] for i, a in enumerate(tradotto) if a == "--spec-type"]
    assert tipi[0].startswith("suffix:n_max=12,") and tipi[1] == "mtp:n_max=3"
    senza_mtp = comando_per_ik(["srv", "-c", "8192"], 12)
    assert "--spec-type" not in senza_mtp
