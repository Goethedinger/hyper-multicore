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
"""Check masked Engram outputs and all floating gradients on one NPU."""
import torch
import torch_npu  # noqa: F401  pylint: disable=unused-import

from hyper_multicore.torch.mega_engram import mega_engram


def _reference(embeddings, projection, hidden, weight, mask):
    """Evaluate the full projection and masked gate using independent PyTorch ops."""
    width = hidden.size(-1)
    keys, value = (embeddings @ projection.t()).split((4 * width, width), dim=-1)
    keys = keys.view_as(hidden)
    x = hidden.float()
    scale = torch.rsqrt(x.square().mean(-1) + 1.0e-5) * torch.rsqrt(keys.square().mean(-1) + 1.0e-5)
    dot = (x * weight * keys).sum(-1) * scale * width**-0.5
    root = dot.abs().clamp_min(1.0e-6).sqrt()
    gate = torch.where(dot < 0, -root, root).sigmoid()
    update = (x + gate.unsqueeze(-1) * value.unsqueeze(-2)).bfloat16()
    return torch.where(mask[..., None, None], update, hidden)


def _compare(actual, expected):
    # Relative L2 is measured over the entire tensor, including masked tokens.
    result = actual.float().cpu()
    target = expected.float().cpu()
    error = torch.linalg.vector_norm(result - target)
    assert error <= 0.003 * torch.linalg.vector_norm(target), (error, target.shape)


def test_mega_engram_parity() -> None:
    """Cover the last short tile, masked identity, near-zero rows and a width crossing 4096."""
    generator = torch.Generator().manual_seed(880)

    def _sample(*shape):
        return torch.randn(shape, generator=generator).to("npu")

    for tokens, width, inner, chunk in ((1024, 512, 384, 288), (10, 8192, 32, 8)):

        embeddings = _sample(1, tokens, inner)
        projection = _sample(5 * width, inner) * inner**-0.5
        hidden = _sample(1, tokens, 4, width).bfloat16()
        weight = _sample(4, width)
        weight[0].zero_()
        mask = (torch.arange(tokens, device="npu") % 8 != 0).view(1, tokens)
        inputs = tuple(t.requires_grad_() for t in (embeddings, projection, hidden, weight))
        dy = _sample(*hidden.shape).bfloat16()
        expected = _reference(*inputs, mask)
        actual = mega_engram(*inputs, mask, chunk_tokens=chunk)
        grads = torch.autograd.grad(actual, inputs, dy)
        reference = torch.autograd.grad(expected, inputs, dy)
        _compare(actual, expected)
        for result, target in zip(grads, reference):
            _compare(result, target)
        assert torch.equal(actual[~mask], hidden[~mask])
        assert torch.equal(grads[2][~mask], dy[~mask])
        assert not grads[0][~mask].any().item()
