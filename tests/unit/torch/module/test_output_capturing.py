# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Tests for modules whose submodules add to the outputs transformers collects."""

import pytest
import torch

from tests.toy_backends import BuildFailsBackend, SleepBackend
from tests.toy_models.clip import Calls, text_model
from torch_tweak.torch import NoCorrectBackendError, OnlineTunedModule, config, load, save
from torch_tweak.torch.backend import TorchEagerBackend
from torch_tweak.torch.module.tunable_module import ModuleState, TunableModule
from torch_tweak.torch.tune_strategy import OneBackendStrategy

IDS = torch.tensor([[0, 5, 6, 1]])
OTHER_IDS = torch.tensor([[0, 8, 3, 1]])


def _sleep_strategy() -> OneBackendStrategy:
    return OneBackendStrategy(SleepBackend()).enable_find_max_batch_size(False)


@pytest.mark.parametrize("selection", [True, [0], [-2], [0, -1]])
@torch.no_grad()
def test_tuned_encoder_returns_the_requested_states_once(selection, monkeypatch):
    monkeypatch.setattr(config, "enable_hf_integrations", False)
    model = text_model()
    expected = model(OTHER_IDS, output_hidden_states=selection)
    model.encoder = TunableModule(model.encoder, "encoder")
    model(IDS, output_hidden_states=selection)

    model.encoder.tune(strategy=_sleep_strategy())
    actual = model(OTHER_IDS, output_hidden_states=selection)

    torch.testing.assert_close(actual.hidden_states, expected.hidden_states, rtol=0, atol=0)


@torch.no_grad()
def test_unrecorded_request_does_not_reuse_a_graph_without_states(monkeypatch):
    monkeypatch.setattr(config, "strict_mode", False)
    model = text_model()
    model.encoder = TunableModule(model.encoder, "encoder")
    model(IDS)
    model.encoder.tune(strategy=_sleep_strategy())

    with pytest.raises(RuntimeError, match="No backend recorded for this transformers output request"):
        model(IDS, output_hidden_states=True)


class _WrongIntermediateState(SleepBackend):
    def _infer(self, *args, **kwargs):
        output, (middle,) = super()._infer(*args, **kwargs)
        return output, (middle + 10,)


@torch.no_grad()
def test_correct_final_output_does_not_hide_a_wrong_intermediate_state():
    model = text_model()
    model.encoder = TunableModule(model.encoder, "encoder")
    model(IDS, output_hidden_states=True)
    strategy = OneBackendStrategy(_WrongIntermediateState()).enable_find_max_batch_size(False)

    with pytest.raises(NoCorrectBackendError, match="Backend failed") as failure:
        model.encoder.tune(strategy=strategy)

    assert "CorrectnessMismatchError" in str(failure.value.__cause__)


@torch.no_grad()
def test_inconsistent_capture_warns_in_dry_run_and_refuses_to_tune(caplog):
    model = text_model()
    model.encoder = TunableModule(model.encoder, "encoder")
    model(IDS, output_hidden_states=True)
    model.encoder.layers = model.encoder.layers[:1]
    model(OTHER_IDS, output_hidden_states=True)

    model.encoder.tune(strategy=_sleep_strategy(), dry_run=True)

    assert "different outputs across recorded calls" in caplog.text
    with pytest.raises(ValueError, match="different outputs across recorded calls"):
        model.encoder.tune(strategy=_sleep_strategy())


@torch.no_grad()
def test_checkpoint_keeps_separate_layer_selections_without_strict_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "strict_mode", False)
    model = text_model()
    expected = model(OTHER_IDS, output_hidden_states=[-2])
    model.encoder = TunableModule(model.encoder, "encoder")
    model(IDS)
    model(IDS, output_hidden_states=[0, -1])
    model(IDS, output_hidden_states=[-2])
    model.encoder.tune(strategy=OneBackendStrategy(TorchEagerBackend()).enable_find_max_batch_size(False))

    save(model, tmp_path / "clip.tt")
    restored = load(text_model(), tmp_path / "clip.tt")
    actual = restored(OTHER_IDS, output_hidden_states=[-2])

    torch.testing.assert_close(actual.hidden_states, expected.hidden_states, rtol=0, atol=0)


def test_encoder_called_without_hidden_states_is_tuned():
    model = text_model()
    model.encoder = TunableModule(model.encoder, "encoder")
    with torch.no_grad():
        model(IDS)

    model.encoder.tune(device=torch.device("cpu"), strategy=_sleep_strategy())

    assert model.encoder.state == ModuleState.TUNED


def test_text_model_that_returns_its_hidden_states_is_tuned():
    module = TunableModule(text_model(), "text-model")
    with torch.no_grad():
        module(IDS, output_hidden_states=True)

    module.tune(device=torch.device("cpu"), strategy=_sleep_strategy())

    assert module.state == ModuleState.TUNED


@torch.no_grad()
def test_online_tuning_and_inference_append_to_the_outer_collector_only_once():
    model = text_model()
    expected = model(OTHER_IDS, output_hidden_states=True, output_attentions=True)
    online = OnlineTunedModule(model.encoder, "encoder", strategy=_sleep_strategy())
    model.encoder = Calls(online)

    first = model(IDS, output_hidden_states=True, output_attentions=True)
    actual = model(OTHER_IDS, output_hidden_states=True, output_attentions=True)

    assert len(online.backends) == 1
    assert len(first.hidden_states) == 3
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@torch.no_grad()
def test_online_variants_are_keyed_by_the_parent_request_without_changing_encoder_arguments():
    model = text_model()
    expected = model(OTHER_IDS, output_hidden_states=True)
    online = OnlineTunedModule(model.encoder, "encoder", strategy=_sleep_strategy())
    model.encoder = Calls(online)
    model(IDS)
    model.config.output_hidden_states = True
    model(IDS)

    actual = model(OTHER_IDS)

    assert len(online.backends) == 2
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states, rtol=0, atol=0)


class _SingleOutputBackend(SleepBackend):
    def _build(self, module, graph_spec, data, cache_dir):
        if len(graph_spec.output_spec.tensor_specs) > 1:
            raise ValueError("Only a single tensor is supported")
        return super()._build(module, graph_spec, data, cache_dir)


@torch.no_grad()
def test_failed_capture_does_not_disable_the_plain_graph_for_identical_encoder_inputs():
    model = text_model()
    model.config.output_hidden_states = True
    model(IDS)
    strategy = OneBackendStrategy(_SingleOutputBackend()).enable_find_max_batch_size(False)
    online = OnlineTunedModule(model.encoder, "encoder", strategy=strategy)
    model.encoder = Calls(online)
    model(IDS)
    assert online.backends == {}

    model.config.output_hidden_states = False
    model(IDS)

    assert len(online.backends) == 1


@pytest.mark.parametrize("selection", [True, [-1]])
@torch.no_grad()
def test_second_block_respects_positions_already_collected_by_the_first(selection):
    model = text_model()
    expected = model(OTHER_IDS, output_hidden_states=selection)
    block = TunableModule(Calls(model.encoder.layers[1]), "block")
    model.encoder.layers[1] = block
    model(IDS, output_hidden_states=selection)

    block.tune(strategy=_sleep_strategy())
    actual = model(OTHER_IDS, output_hidden_states=selection)

    torch.testing.assert_close(actual.hidden_states, expected.hidden_states, rtol=0, atol=0)


@torch.no_grad()
def test_failed_online_export_still_collects_states_on_later_calls():
    model = text_model()
    expected = model(OTHER_IDS, output_hidden_states=True)
    strategy = OneBackendStrategy(BuildFailsBackend(ValueError)).enable_find_max_batch_size(False)
    online = OnlineTunedModule(model.encoder, "encoder", strategy=strategy)
    model.encoder = Calls(online)
    model(IDS, output_hidden_states=True)

    actual = model(OTHER_IDS, output_hidden_states=True)

    assert online.backends == {}
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states, rtol=0, atol=0)
