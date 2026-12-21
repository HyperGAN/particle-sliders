"""Joint2 checks every gradient and weight at the stock optimizer boundaries."""
import pytest
import torch
from torch import nn

from particle_sliders.engine import ConditionalParticleGAN
from particle_sliders.joint2_game import Joint2Game, _all_finite, _finite_blocks


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_block_boundaries_nonfinite_and_finite_extremes(device):
    limit = 1 << 20
    values = [torch.empty(size, device=device).fill_(torch.finfo(torch.float32).max)
              for size in (0, 1, limit - 1, 2, limit + 1, 3)]
    values.append(torch.tensor(-torch.finfo(torch.float32).max, device=device))
    copies = [v.clone() for v in values]
    assert _finite_blocks([]) and _finite_blocks(values)
    assert _all_finite(iter(values))
    for t in values:
        if not t.numel():
            continue
        for pos, bad in ((0, float("nan")), (t.numel() - 1, float("-inf")),
                         (t.numel() // 2, float("inf"))):
            flat = t.view(-1)
            before = flat[pos].clone()
            flat[pos] = bad
            assert not _finite_blocks(values)
            flat[pos] = before
    for actual, expected in zip(values, copies, strict=True):
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("field", ["gradients", "parameters"])
def test_checks_match_stock_and_leave_leaves_untouched(device, field):
    params = nn.ParameterList([nn.Parameter(torch.ones(8, 4, device=device)) for _ in range(67)])
    for p in params[1:]:
        p.grad = torch.full_like(p, -1.)
    values = [p.grad if field == "gradients" else p.detach() for p in params[1:]]
    for phase in ("finite", "nan", "inf", "-inf"):
        values[-1][-1, -1] = 0. if phase == "finite" else float(phase)
        copies = [v.clone() for v in values]
        versions = [v._version for v in values]
        errors = []
        for cls in (ConditionalParticleGAN, Joint2Game):
            check = getattr(cls, f"_require_finite_{field}")
            if phase == "finite":
                check(params)
            else:
                with pytest.raises(FloatingPointError, match=f"nonfinite {field}") as exc:
                    check(params)
                errors.append(str(exc.value))
        if errors:
            assert errors[0] == errors[1]
        assert params[0].grad is None
        assert versions == [v._version for v in values]
        torch.testing.assert_close(values, copies, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("device", DEVICES)
def test_fallback_and_absent_gradients(device):
    assert _all_finite([])
    p = nn.Parameter(torch.zeros(1, device=device))
    Joint2Game._require_finite_gradients(nn.ParameterList([p]))
    tensors = [p, torch.ones(3, 4, device=device).T,
               torch.tensor(1.e60, dtype=torch.float64, device=device)]
    assert _all_finite(tensors)
    tensors[1][2, 1] = float("nan")
    assert not _all_finite(tensors)


def test_validation_packs_bounded_groups_and_reads_one_boolean(monkeypatch):
    # Exercise the GPU algorithm even in the CPU-only test suite.
    values = [torch.ones(1 << 14) for _ in range(150)] + [torch.ones((1 << 20) + 1)]
    packs, reads = [], []
    cat, as_bool = torch.cat, torch.Tensor.__bool__

    def record_pack(block):
        packed = cat(block)
        packs.append(packed.numel())
        return packed

    def record_read(tensor):
        reads.append((tensor.dtype, tensor.numel()))
        return as_bool(tensor)

    with monkeypatch.context() as hooks:
        hooks.setattr(torch, "cat", record_pack)
        hooks.setattr(torch.Tensor, "__bool__", record_read)
        result = _finite_blocks(values)
    assert result
    assert max(packs) <= 1 << 20
    assert sum(packs) == sum(t.numel() for t in values[:-1])
    assert reads == [(torch.bool, 1)]


@pytest.mark.parametrize("phase", ["critic", "generator"])
@pytest.mark.parametrize("field", ["gradients", "parameters"])
def test_bad_live_update_fails_closed(monkeypatch, phase, field):
    from particle_sliders import joint2_game
    from test_joint2 import fixture

    game, _ = fixture()
    module = game.critic if phase == "critic" else game.network
    optimizer = game.opt_d if phase == "critic" else game.opt_g
    step = optimizer.step
    stepped = []

    def record_step(*args, **kwargs):
        stepped.append(True)
        return step(*args, **kwargs)

    def inject_and_check(tensors):
        # Inject just inside the real engine boundary and run the batched
        # predicate on CPU, including the optimizer's actual gradient layout.
        values = list(tensors)
        leaves = {id(p.grad if field == "gradients" else p) for p in module.parameters()}
        if values and id(values[-1]) in leaves:
            with torch.no_grad():
                values[-1].fill_(float("nan"))
        return _finite_blocks(values)

    monkeypatch.setattr(optimizer, "step", record_step)
    monkeypatch.setattr(joint2_game, "_all_finite", inject_and_check)
    with pytest.raises(FloatingPointError, match=f"nonfinite {field}"):
        game.step()
    assert bool(stepped) == (field == "parameters")
    assert game.completed_steps == 0
    with pytest.raises(RuntimeError, match="failed update"):
        game.state_dict()
    with pytest.raises(RuntimeError, match="failed update"):
        game.step()


@pytest.mark.parametrize("device", DEVICES)
def test_dispatch_only_packs_same_device_contiguous_cuda_fp32(device, monkeypatch):
    from particle_sliders import joint2_game

    calls = []

    def record(values):
        calls.append(len(values))
        return _finite_blocks(values)

    monkeypatch.setattr(joint2_game, "_finite_blocks", record)
    matrix = torch.ones(3, 4, device=device)
    # Exercise each fallback independently. A finite double would overflow
    # if accidentally narrowed to FP32 before the check.
    for other in (matrix.clone().T, matrix.half(), torch.tensor(1.e60, device=device, dtype=torch.float64),
                  torch.ones(1, device="cpu")):
        assert _all_finite([matrix, other])
        other.fill_(float("nan"))
        assert not _all_finite([matrix, other])
    assert not calls
    p = nn.Parameter(matrix)
    module = nn.ParameterList([p, nn.Parameter(matrix.clone())])
    p.grad = torch.zeros_like(p)
    Joint2Game._require_finite_gradients(module)
    Joint2Game._require_finite_parameters(module)
    assert calls == ([1, 2] if device == "cuda" else [])
