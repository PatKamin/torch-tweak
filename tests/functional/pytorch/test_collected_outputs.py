# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Compiled graphs must supply intermediate tensors even though no Python layer runs."""

import pytest
import torch

import torch_tweak.torch as tt
from tests.toy_models.clip import Calls, text_model
from torch_tweak.torch.backend import OpenVINOBackend, OpenVINOBackendConfig, TorchInductorBackend


@pytest.mark.functional
@pytest.mark.parametrize(
    ("backend", "selection"),
    [(OpenVINOBackend, True), (OpenVINOBackend, [0, -1]), (OpenVINOBackend, [-2]), (TorchInductorBackend, True)],
)
@torch.no_grad()
def test_checkpoint_preserves_states_and_attentions(tmp_path, backend, selection):
    model = text_model()
    ids = torch.tensor([[0, 8, 3, 1]])
    expected = model(ids, output_hidden_states=selection, output_attentions=True)
    model.encoder = tt.TunableModule(model.encoder, "encoder")
    model(torch.tensor([[0, 5, 6, 1]]), output_hidden_states=selection, output_attentions=True)
    strategy = tt.OneBackendStrategy(backend()).enable_find_max_batch_size(False)
    model.encoder.tune(strategy=strategy)

    tt.save(model, tmp_path / "clip.tt")
    restored = tt.load(text_model(), tmp_path / "clip.tt")
    actual = restored(ids, output_hidden_states=selection, output_attentions=True)

    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.functional
@torch.no_grad()
def test_online_openvino_reuses_the_graph_for_the_right_request_after_reset():
    model = text_model()
    ids = torch.tensor([[0, 8, 3, 1]])
    expected = model(ids, output_hidden_states=True)
    backend = OpenVINOBackend(OpenVINOBackendConfig(offload_module=False, reuse_ir=True))
    strategy = tt.OneBackendStrategy(backend).enable_find_max_batch_size(False)
    online = tt.OnlineTunedModule(model.encoder, "encoder", strategy=strategy)
    model.encoder = Calls(online)
    sample = torch.tensor([[0, 5, 6, 1]])
    model(sample)
    model.config.output_hidden_states = True
    model(sample)
    online.reset()

    model(sample)
    actual = model(ids)

    assert len(online.backends) == 1
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
