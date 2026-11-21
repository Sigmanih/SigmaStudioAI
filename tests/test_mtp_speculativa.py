"""La testa MTP di un GGUF diventa decodifica speculativa draft-mtp, e i ripieghi la spengono."""
import pytest

np = pytest.importorskip("numpy")
gguf = pytest.importorskip("gguf")

from core.engine.backends import llamaserver_backend as LS
from core.engine.model_inspector import ModelInspector

pytestmark = pytest.mark.motore


def _modello(cartella, nextn):
    cartella.mkdir()
    writer = gguf.GGUFWriter(str(cartella / "m.gguf"), "qwen35")
    writer.add_block_count(2 if nextn else 1)
    writer.add_embedding_length(64)
    if nextn:
        writer.add_uint32("qwen35.nextn_predict_layers", nextn)
    writer.add_tensor("token_embd.weight", np.zeros((512, 64), dtype=np.float32))
    writer.add_tensor("blk.0.ffn_up.weight", np.zeros((128, 64), dtype=np.float32))
    writer.write_header_to_file(); writer.write_kv_data_to_file(); writer.write_tensors_to_file(); writer.close()
    return ModelInspector.inspect(str(cartella), use_cache=False)


class TestRilevamento:
    def test_nextn_nei_metadati_accende_has_mtp(self, tmp_path):
        assert _modello(tmp_path / "con", 1).has_mtp is True

    def test_senza_nextn_niente_mtp(self, tmp_path):
        assert _modello(tmp_path / "senza", 0).has_mtp is False


class TestArgomenti:
    def test_mtp_produce_draft_mtp_con_tre_token(self):
        args = LS.plan_to_args({"mtp_draft_tokens": LS._MTP_DRAFT_TOKENS})
        assert args[args.index("--spec-type") + 1] == "draft-mtp"
        assert args[args.index("--spec-draft-n-max") + 1] == "3"

    def test_mtp_vince_sul_prompt_lookup(self):
        # Due --spec-type farebbero rifiutare l'avvio a llama-server.
        args = LS.plan_to_args({"mtp_draft_tokens": 3, "prompt_lookup_tokens": 4})
        assert args.count("--spec-type") == 1
        assert args[args.index("--spec-type") + 1] == "draft-mtp"

    def test_zero_non_aggiunge_speculazione(self):
        assert "--spec-type" not in LS.plan_to_args({"mtp_draft_tokens": 0})


class TestRipieghi:
    def test_gli_scalini_cuda_spengono_l_mtp(self):
        scalini = LS._scalini_cuda({"n_gpu_layers": -1, "mtp_draft_tokens": 3})
        assert scalini and all(s.get("mtp_draft_tokens") == 0 for s, _ in scalini)


class TestCollocazione:
    def test_la_collocazione_dice_quale_speculazione_e_attiva(self):
        backend = LS.LlamaServerBackend()
        backend._settings = {"n_gpu_layers": -1, "mtp_draft_tokens": 3}
        assert backend.describe_placement()["speculation"] == "mtp"
        backend._settings = {"n_gpu_layers": -1}
        assert backend.describe_placement()["speculation"] is None
