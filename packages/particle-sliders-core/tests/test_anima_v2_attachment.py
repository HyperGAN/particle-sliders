from types import SimpleNamespace

import pytest
import torch
from torch import nn

from particle_sliders.anima_v2_attachment import Cycle28AttentionAdapter, PairedFieldRows, ProjectionSlice


def test_fused_qkv_and_attention_output_only():
    torch.manual_seed(2)
    model = nn.ModuleList([nn.Linear(8, 32), nn.Linear(16, 8)]).requires_grad_(False)
    x, y = torch.randn(2, 3, 8), torch.randn(2, 3, 16)
    base, out = model[0](x), model[1](y)
    sites = [ProjectionSlice(name, model[0], output_start=i*8, output_stop=(i+1)*8)
             for i, name in enumerate("qkv")]
    adapter = Cycle28AttentionAdapter(model, [*sites, ProjectionSlice("o", model[1], input_stop=8)])
    assert torch.equal(base, model[0](x))
    assert len(list(adapter.parameters())) == 1 + sum(len(list(b.parameters())) for b in adapter.branches)
    with torch.no_grad():
        for branch in adapter.branches:
            branch.up.weight.normal_()
    assert torch.equal(base[..., 24:], model[0](x)[..., 24:])
    assert not torch.equal(base[..., :24], model[0](x)[..., :24])
    delta = model[1](y) - out
    y2 = y.clone()
    y2[..., 8:] += 1.
    with adapter.scaled(0):
        assert torch.equal(base, model[0](x))
        base2 = model[1](y2)
    torch.testing.assert_close(model[1](y2) - base2, delta)
    model[0](x).sum().backward()
    assert adapter.particles.grad is not None and model[0].weight.grad is None
    adapter.close()
    assert torch.equal(base, model[0](x))


def test_overlap_fails_before_any_hook():
    host = nn.Linear(4, 4).requires_grad_(False)
    with pytest.raises(ValueError, match="Overlapping"):
        Cycle28AttentionAdapter(host, [ProjectionSlice("q",host), ProjectionSlice("k",host)])
    assert not host._forward_hooks


def test_lazy_fields_preserve_native_order_and_repeated_ids():
    class Rows:
        response_shape = (1, 3, 5)
        def __len__(self): return 3
        def identity(self): return "byte-bound-cache"
        def __getitem__(self, i):
            value = torch.arange(15.).reshape(self.response_shape) + i * 20
            return SimpleNamespace(target=value, neutral=-value)
    rows = PairedFieldRows(Rows(),channel_axis=-1)
    condition = rows.conditions(torch.tensor([2,0,2]))
    assert condition.shape == (3,30)
    torch.testing.assert_close(condition[0,:15], rows[2].target.flatten())
    torch.testing.assert_close(condition[1,15:], rows[0].neutral.flatten())
    assert rows.identity()["source"] == "byte-bound-cache"
