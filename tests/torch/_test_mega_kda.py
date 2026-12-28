# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Check packed document boundaries and gradients on one NPU."""

import os
from unittest.mock import patch

import torch
import torch_npu

from tests.torch.mega_kda.cases import inputs_for, make_model


def test_mega_kda_packed_training() -> None:
    """Compare equivalent offsets and isolate the suffix across a chunk boundary."""
    device = torch.device("npu", 0)
    torch_npu.npu.set_device(device)
    model = make_model(4, device, lower_bound=None)
    cut = 65
    data = inputs_for((1, 192), 4, device, 427)

    def _evaluate(first: int, **kwargs: object) -> tuple[torch.Tensor, ...]:
        prefix = inputs_for((1, cut), 4, device, first)
        inputs = tuple(torch.cat((a, b[:, cut:]), dim=1).requires_grad_() for a, b in zip(prefix, data))
        output = model(*inputs, **kwargs)
        assert output.shape == inputs[0].shape and output.dtype == torch.bfloat16
        gradients = torch.autograd.grad(output[:, cut:].float().sum(), (*inputs, *model.parameters()))
        assert len(gradients) == 12
        values = tuple(value.detach().cpu() for value in (output, *gradients))
        assert all(value.isfinite().all() for value in values)
        assert values[0][:, cut:].count_nonzero()
        assert all(not grad[:, :cut].count_nonzero() for grad in values[1:7])
        return values

    try:
        with patch.dict(os.environ, HYPER_MEGA_KDA_ALIGN_VARLEN="0"):
            reference = _evaluate(17, cu_seqlens_cpu=(0, cut, 192))
            repeated = _evaluate(17, cu_seqlens=torch.tensor([0, cut, cut, 192], dtype=torch.int32))
            changed = _evaluate(29, cu_seqlens_cpu=(0, cut, 192))
            for index, (expected, actual, modified) in enumerate(zip(reference, repeated, changed)):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                if index < 7:
                    torch.testing.assert_close(modified[:, cut:], expected[:, cut:], rtol=0, atol=0)
    finally:
        model.release_resources()
