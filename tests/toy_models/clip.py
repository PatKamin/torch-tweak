# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Small CLIP encoder with real transformers output hooks and no downloaded weights."""

import torch
from transformers import CLIPTextConfig, CLIPTextModel


def text_model() -> CLIPTextModel:
    torch.manual_seed(0)
    config = CLIPTextConfig(
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        max_position_embeddings=4,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=1,
        attn_implementation="eager",
    )
    return CLIPTextModel(config).eval()


class Calls(torch.nn.Module):
    def __init__(self, target):
        super().__init__()
        self.target = target

    def forward(self, *args, **kwargs):
        return self.target(*args, **kwargs)
