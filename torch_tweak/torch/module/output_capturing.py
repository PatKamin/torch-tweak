# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Expose the tensors collected by transformers hooks as ordinary graph outputs."""

import sys
from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple

import torch

from torch_tweak.torch.module.locator import Locator


class UnsupportedCapture(ValueError):
    """The collector cannot be reproduced by a graph with fixed outputs."""


def _collector():
    capturing = sys.modules.get("transformers.utils.output_capturing")
    if capturing is None:
        return None
    active = getattr(capturing, "_active_collector", None)
    if active is None:
        raise UnsupportedCapture("Cannot inspect the transformers output collector in this version of transformers.")
    return active


def active_capture() -> "OutputCapture | None":
    """Snapshot the request, not the tensors already collected by earlier layers."""
    active = _collector()
    if active is None:
        return None
    collector = active.get()
    if not collector:
        return None
    if not isinstance(collector, dict):
        raise UnsupportedCapture("Unknown transformers output collector.")
    lengths = tuple((key, len(value)) for key, value in collector.items() if isinstance(value, list))
    layers = collector.get("_hidden_states_layers")
    if len(lengths) + int(layers is not None) != len(collector):
        raise UnsupportedCapture("Unknown transformers output collector entries.")
    return OutputCapture(lengths, None if layers is None else tuple(sorted(layers)))


@dataclass(frozen=True)
class OutputCapture:
    """The request selects the graph. Its layout is learned only after the recording call.

    A slot is an input or output locator, an index into the extra graph outputs, or None
    for a skipped layer. Exporting an input again as an output can rename its OpenVINO port.
    """

    lengths: tuple[tuple[str, int], ...]
    layers: tuple[int, ...] | None
    layout: tuple[tuple[str, tuple[Locator | int | None, ...]], ...] = field(default=(), compare=False)

    def recorded(self, args: tuple, kwargs: dict, output: Any) -> "RecordedOutput":
        """Describe only the entries this call appended, including repeated tensors."""
        collector = _collector().get()
        added = [(key, collector[key][start:]) for key, start in self.lengths if len(collector[key]) > start]
        if not added:
            return RecordedOutput(self, output)
        refs = {id(t): loc for loc, t in Locator.find_leaves((args, kwargs, output), only_tensors=True)}
        layout = []
        extras = []
        for key, values in added:
            slots = []
            for value in values:
                if value is None:
                    slots.append(None)
                    continue
                if not isinstance(value, torch.Tensor):
                    raise UnsupportedCapture(f"Cannot export a non-tensor collected in {key}.")
                if id(value) not in refs:
                    refs[id(value)] = len(extras)
                    extras.append(value)
                slots.append(refs[id(value)])
            layout.append((key, tuple(slots)))
        return RecordedOutput(replace(self, layout=tuple(layout)), (output, tuple(extras)))

    def pack(self, output: Any, collector: dict) -> tuple[Any, tuple[torch.Tensor, ...]]:
        """Return each new tensor once, in its first occurrence order."""
        starts = dict(self.lengths)
        extras = []
        for key, slots in self.layout:
            values = collector[key][starts[key] :]
            if len(values) != len(slots):
                raise UnsupportedCapture(f"The number of collected {key} changed during tuning.")
            for slot, value in zip(slots, values, strict=True):
                if isinstance(slot, int) and slot == len(extras):
                    extras.append(value)
        return output, tuple(extras)

    def replay(self, args: tuple, kwargs: dict, result: Any) -> Any:
        """Append to the caller's lists once, after inference, never during profiling."""
        output, extras = result
        collector = _collector().get()
        for key, slots in self.layout:
            for slot in slots:
                if isinstance(slot, Locator):
                    value = slot.get_value((args, kwargs, output))
                else:
                    value = None if slot is None else extras[slot]
                collector[key].append(value)
        return output

    def to_dict(self) -> dict:
        """Store the request and replay layout without activation tensors."""
        return {
            "lengths": self.lengths,
            "layers": self.layers,
            "layout": tuple(
                (key, tuple(slot.to_dict() if isinstance(slot, Locator) else slot for slot in slots))
                for key, slots in self.layout
            ),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "OutputCapture":
        """Restore the replay layout for an already tuned graph."""
        layout = tuple(
            (key, tuple(Locator.from_dict(slot) if isinstance(slot, dict) else slot for slot in slots))
            for key, slots in data["layout"]
        )
        return cls(data["lengths"], data["layers"], layout)


class RecordedOutput(NamedTuple):
    """Input graph selection and the output the backend must produce."""

    capture: OutputCapture | None
    graph_output: Any


class _WithCollectedOutputs(torch.nn.Module):
    def __init__(self, module: torch.nn.Module, capture: OutputCapture):
        super().__init__()
        self.module = module
        self.training = module.training
        self.capture = capture

    def forward(self, *args, **kwargs):
        # The hooks use list positions to select layers and to decide whether to add the initial state.
        local = {key: [None] * start for key, start in self.capture.lengths}
        if self.capture.layers is not None:
            local["_hidden_states_layers"] = set(self.capture.layers)
        active = _collector()
        token = active.set(local)
        try:
            output = self.module(*args, **kwargs)
        finally:
            active.reset(token)
        return self.capture.pack(output, local)


def module_for_capture(module: torch.nn.Module, capture: OutputCapture | None) -> torch.nn.Module:
    """Keep the module unchanged when no submodule contributed outputs."""
    return _WithCollectedOutputs(module, capture) if capture and capture.layout else module


def record_capture(capture: OutputCapture | None, args: tuple, kwargs: dict, output: Any) -> RecordedOutput:
    """Build the graph output from the real forward without running the module again."""
    if capture is None:
        return RecordedOutput(None, output)
    return capture.recorded(args, kwargs, output)
