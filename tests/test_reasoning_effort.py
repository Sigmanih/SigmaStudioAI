"""Il livello di ragionamento si chiede solo ai template che lo dichiarano, e solo quando il modello ragiona."""
import pytest

from core.engine.backends import llamaserver_backend as LS
from core.engine.model_inspector import ModelFacts, ModelInspector
from core.engine.sampling import SamplingParams

pytestmark = pytest.mark.motore

# Il frammento reale del template di Qwen3.8: un livello fuori elenco solleva un'eccezione.
_QWEN38 = (
    "{%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') %}\n"
    "    {%- if resolved_reasoning_effort not in ('xhigh', 'medium', 'low') %}\n"
    "        {{- raise_exception('Unexpected reasoning effort') }}\n"
)


class TestRilevamento:
    def test_legge_i_livelli_dal_template(self):
        assert ModelInspector._reasoning_efforts(_QWEN38) == ["xhigh", "medium", "low"]

    def test_template_senza_la_variabile_non_ha_livelli(self):
        assert ModelInspector._reasoning_efforts("{{ messages }}") == []
        assert ModelInspector._reasoning_efforts(None) == []


def _backend(livelli):
    backend = LS.LlamaServerBackend()
    backend._facts = ModelFacts(path="x", name="sigma", reasoning_efforts=livelli)
    return backend


class TestScelta:
    def test_low_se_il_template_lo_accetta(self, monkeypatch):
        monkeypatch.delenv("SIGMA_REASONING_EFFORT", raising=False)
        assert _backend(["xhigh", "medium", "low"]).reasoning_effort() == "low"

    def test_nulla_se_il_template_non_lo_elenca(self, monkeypatch):
        monkeypatch.delenv("SIGMA_REASONING_EFFORT", raising=False)
        assert _backend([]).reasoning_effort() is None

    def test_la_variabile_d_ambiente_sceglie_o_spegne(self, monkeypatch):
        monkeypatch.setenv("SIGMA_REASONING_EFFORT", "xhigh")
        assert _backend(["xhigh", "low"]).reasoning_effort() == "xhigh"
        monkeypatch.setenv("SIGMA_REASONING_EFFORT", "off")
        assert _backend(["xhigh", "low"]).reasoning_effort() is None


class TestTetto:
    def test_tetto_predefinito_per_i_modelli_con_livelli(self, monkeypatch):
        monkeypatch.delenv("SIGMA_REASONING_BUDGET", raising=False)
        piano = LS._tetto_ragionamento(ModelFacts(path="x", name="sigma", reasoning_efforts=["low"]))
        args = LS.plan_to_args(piano)
        assert args[args.index("--reasoning-budget") + 1] == str(LS._REASONING_BUDGET)
        assert args[args.index("--reasoning-budget-message") + 1] == LS._REASONING_BUDGET_MESSAGE

    def test_nessun_tetto_senza_livelli(self, monkeypatch):
        monkeypatch.delenv("SIGMA_REASONING_BUDGET", raising=False)
        assert LS._tetto_ragionamento(ModelFacts(path="x", name="altro")) == {}

    def test_la_variabile_cambia_o_toglie_il_tetto(self, monkeypatch):
        facts = ModelFacts(path="x", name="sigma", reasoning_efforts=["low"])
        monkeypatch.setenv("SIGMA_REASONING_BUDGET", "2048")
        assert LS._tetto_ragionamento(facts)["reasoning_budget"] == 2048
        monkeypatch.setenv("SIGMA_REASONING_BUDGET", "-1")
        assert LS._tetto_ragionamento(facts) == {}
        assert "--reasoning-budget" not in LS.plan_to_args({})


class TestCorpo:
    def test_il_livello_arriva_al_template(self):
        corpo = LS.LlamaServerBackend._corpo_richiesta("ciao", "", None, SamplingParams(), True,
                                                       reasoning_effort="low")
        assert corpo["chat_template_kwargs"] == {"enable_thinking": True, "reasoning_effort": "low"}

    def test_senza_ragionamento_il_livello_non_si_manda(self):
        corpo = LS.LlamaServerBackend._corpo_richiesta("ciao", "", None, SamplingParams(), False,
                                                       reasoning_effort="low")
        assert "reasoning_effort" not in corpo["chat_template_kwargs"]
