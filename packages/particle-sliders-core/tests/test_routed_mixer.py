from types import SimpleNamespace

import pytest
import torch
from torch import nn

from particle_sliders.routed_mixer import Mixer


def adapter(names, gain):
    def branch(x, particles):
        return x * particles

    return SimpleNamespace(names=names, particles=gain, branches=[branch] * len(names))


@pytest.mark.parametrize('failure', ['unknown target', 'hook registration'])
def test_first_attachment_failure_can_be_retried(failure, monkeypatch):
    host = nn.Sequential(nn.Identity(), nn.Identity())
    existing = host[0].register_forward_hook(lambda module, args, output: output)
    mixer = Mixer(host)
    names = ['0', 'missing' if failure == 'unknown target' else '1']
    failed = adapter(names, 1.)
    with monkeypatch.context() as patch:
        if failure == 'hook registration':
            def fail(hook):
                raise RuntimeError('hook registration failed')
            patch.setattr(host[1], 'register_forward_hook', fail)
        with pytest.raises((KeyError, RuntimeError)):
            mixer.add('a', failed)

    assert list(host[0]._forward_hooks) == [existing.id]
    assert not host[1]._forward_hooks
    assert not mixer.adapters and not mixer.handles and not mixer.strengths
    mixer.add('a', adapter(['0', '1'], 1.))
    x = torch.tensor([2.])
    assert torch.equal(host(x), x)
    with mixer.scales({'a': .5}):
        assert torch.equal(host(x), x * 1.5 ** 2)
    mixer.close()
    assert list(host[0]._forward_hooks) == [existing.id]
    existing.remove()


def test_close_inside_scale_scopes_cannot_restore_a_previous_mix():
    host = nn.Sequential(nn.Identity())
    mixer = Mixer(host)
    x = torch.tensor([2.])
    mixer.add('a', adapter(['0'], 1.))
    mixer.add('b', adapter(['0'], 2.))
    mixer.strengths.update(a=.5, b=-1.)
    assert torch.equal(host(x), x * (1 + .5 - 2))
    assert len(host[0]._forward_hooks) == 1
    with mixer.scales({'a': 1.}):
        with mixer.scales({'b': .5}):
            mixer.close()
            assert not mixer.adapters and not mixer.handles and not mixer.strengths
            mixer.add('a', adapter(['0'], 1.))
    assert mixer.strengths == {'a': 0.} and torch.equal(host(x), x)
    mixer.close()
    mixer.close()
    assert not host[0]._forward_hooks
