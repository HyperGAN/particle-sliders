"""Joint2 shared-net r16 on native audio AR projections with paired, absolute final-hidden teachers.

Same audio wiring as ``anima_v2_audio``; the generator is the shared-net
rank-16 adapter and the critic is the joint2 antisymmetric mean comparator.
Archived cycle28 audio RAWs keep loading through ``anima_v2_audio``.
"""
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
from zipfile import is_zipfile

import torch
from torch import nn
from hypergan import backend as training_backend

from . import joint2 as profile
from .engine import _validate_module
from .joint2_game import Joint2Game
from .response import ResponseCapabilities


SOURCE = profile.PG_SOURCE_PROFILE
DOMAIN = 'continuous'
FORMAT = 'particle-sliders/audio-joint2-raw-v1'
PROTOCOL = 'paired-absolute-native-ar-hidden-joint2'


def check_engine():
    if training_backend.version() != profile.PG_VERSION:
        raise ValueError(f'The joint2 audio cohort requires ParticleGAN {profile.PG_VERSION}')


def capabilities(width, options):
    return ResponseCapabilities('routed_particle_gan', 'audio_ar_hidden', 'native_final_ar_hidden',
        'continuous_vector', (1, 32 if options.get('dummy') else width), profile.PG_VERSION, SOURCE, DOMAIN,
        base_precisions=('float32',) if options.get('dummy') else ('bfloat16',))


def configuration(options):
    # Raw generator reconstruction uses only its training seed (CPU fixtures),
    # native shape and frozen asset identity; never resolve or invalidate teachers.
    dummy = options.get('dummy', False)
    return dict(formulation=profile.PROFILE, dummy=dummy, **({'seed': options.get('seed', 7)} if dummy else {}))


def validate(options):
    check_engine()
    fixed = dict(formulation=profile.PROFILE, pg_source_profile=SOURCE, penalty_input_domain=DOMAIN,
                 preset=profile.PRESET, ema_decay=None)
    if any(options.get(key, value) != value for key, value in fixed.items()):
        raise ValueError('Contradictory joint2 audio recipe')
    if type(options.get('dummy', False)) is not bool:
        raise ValueError('dummy must be boolean')
    for key, value in (('lr', .00075), ('d_lr_mult', 12.), ('prior_lr_mult', 40.)):
        if options.get(key, value) != value:
            raise ValueError(f'{key} contradicts the joint2 audio recipe')


class AudioSlider(nn.Module):
    """Own a single cloud, the one shared net and every native Q/K/V/O branch; leave base weights frozen."""
    def __init__(self, targets):
        super().__init__()
        if not targets or len({id(m) for m in targets.values()}) != len(targets):
            raise ValueError('Expected unique native audio projections')
        self.scale = 0.
        self.targets = list(targets)
        device = next(iter(targets.values())).weight.device
        self.particles = profile.shared_particles(device=device)
        self.net = profile.shared_net(device=device)
        self.adapters = nn.ModuleDict()
        self._previous = []
        try:
            for name, module in targets.items():
                if not isinstance(module, nn.Linear) or module.weight.requires_grad:
                    raise ValueError(f'Expected frozen native linear: {name}')
                prior = vars(module).get('forward')
                layer = profile.SharedNetProjection(name, module, self.particles, self.net)
                self._previous.append((module, layer, prior))
                self.adapters[name.replace('.', '-')] = layer
        except BaseException:
            self.close()
            raise

    @property
    def names(self):
        return tuple(name for name, _ in self.named_parameters())

    @contextmanager
    def scaled(self, strength):
        if not math.isfinite(strength):
            raise ValueError('Expected finite audio strength')
        previous = [layer.multiplier for layer in self.adapters.values()]
        previous_scale, self.scale = self.scale, float(strength)
        try:
            for layer in self.adapters.values():
                layer.multiplier = float(strength)
            yield self
        finally:
            self.scale = previous_scale
            for layer, value in zip(self.adapters.values(), previous):
                layer.multiplier = value

    def close(self):
        for module, layer, prior in reversed(self._previous):
            if getattr(module.forward, '__self__', None) is not layer:
                raise RuntimeError('A newer audio projection is still attached')
            if prior is None:
                del module.forward
            else:
                module.forward = prior
        self._previous.clear()


class PairedBank:
    def __init__(self, rows):
        self.rows = tuple(rows)
        self.response_shape = tuple(self.rows[0].target.shape)
        self._conditions = profile.pair_condition(
            torch.cat([row.target for row in self.rows]), torch.cat([row.neutral for row in self.rows]))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]

    def conditions(self, indices):
        return self._conditions.index_select(0, indices.to(self._conditions.device))

    def identity(self):
        return dict(protocol=PROTOCOL, rows=self.rows, conditions=self._conditions)


def bind_game(native, rows, options, inference, close):
    from .lifecycle import Binding
    validate(options)
    bank = PairedBank(rows)
    critic = profile.JointComparatorCritic(bank.response_shape[1]).to(native.particles.device)
    seed = options.get('seed', 7)
    receipt = profile.initialize_fresh(native.slider, critic, seed=seed, cohort_id=inference.name,
        source_identity=dict(model=native.model_identity, particlegan=training_backend.version()),
        particles=native.particles)
    game = Joint2Game(native, bank, critic, particles=native.particles,
        response_domain='continuous_vector', pg_source_profile=SOURCE, penalty_input_domain=DOMAIN,
        response_scale=profile.RESPONSE_SCALE, preset=profile.PRESET, sigma=profile.SIGMA,
        batch_size=options.get('batch', 2), seed=seed, total_steps=options.get('steps', 4),
        recipe_overrides=dict(lr=.00075, d_lr_mult=12., prior_lr_mult=40.))
    spec = inference.specification(native, model_identity=native.model_identity,
        protocol=PROTOCOL, configuration=configuration(options))
    game.initialization_receipt = receipt
    return Binding(game, close, inference=spec)


def write_slider(run, path, model):
    """Studio publishes a real safetensors RAW separate from its restartable FULL."""
    from safetensors.torch import save_file
    native = run.game.backend
    if not run.game.completed_steps or run.game.completed_steps != run.game.recipe.total_steps:
        raise ValueError('Export requires a completed audio fit')
    record = dict(format=FORMAT, model=model, formulation=profile.geometry(),
        base=native.model_identity, targets=native.slider.targets, completed_steps=run.game.completed_steps,
        init_receipt_sha256=hashlib.sha256(json.dumps(run.game.initialization_receipt,
            sort_keys=True, allow_nan=False).encode()).hexdigest(),
        pg_version=training_backend.version(), pg_sources_sha256=run.game.signature['pg_sources_sha256'])
    state = {k: v.detach().float().contiguous().cpu() for k,v in native.slider.state_dict().items()}
    save_file(state, str(path), metadata={'audio_slider': json.dumps(record, sort_keys=True)})


def read_record(path):
    """None selects the product's historical safetensors or FULL/RAW reader."""
    from safetensors import safe_open
    with Path(path).open('rb') as stream:
        # A 19,280-byte safetensors header also starts with the bytes PK.
        if stream.read(2) == b'PK' and is_zipfile(stream):
            return None
    with safe_open(str(path), framework='pt', device='cpu') as source:
        raw = (source.metadata() or {}).get('audio_slider')
    if raw is None:
        return None
    record = json.loads(raw)
    if (record.get('format') != FORMAT or record.get('pg_version') not in profile.PG_RAW_VERSIONS
            or record.get('formulation') != profile.geometry(pg_version=record['pg_version'])):
        raise ValueError('Unsupported audio RAW')
    return record


@contextmanager
def load_slider(path, targets, model, base):
    from safetensors.torch import load_file
    record = read_record(path)
    if not record or (record['model'], record['base'], record['targets']) != (model, base, list(targets)):
        raise ValueError('Audio RAW and the requested native model differ')
    flags = {p: p.requires_grad for module in targets.values() for p in module.parameters()}
    slider = None
    try:
        for p in flags:
            p.requires_grad_(False)
        slider = AudioSlider(targets)
        state = load_file(str(path), device='cpu')
        _validate_module(slider, state)
        slider.load_state_dict(state)
        yield slider
    finally:
        if slider is not None:
            slider.close()
        for p, flag in flags.items():
            p.requires_grad_(flag)


def factories(name, width, build, prepare_rows):
    from .inference import InferenceBackend, InferenceBinding, native_identity
    from .response import ResponseBackend

    def describe(options):
        return capabilities(width, options)

    def prepare(options):
        native, close = build(options)
        try:
            return bind_game(native, prepare_rows(native, options), options, inference, close)
        except BaseException:
            close()
            raise

    def validate_inference(options, spec):
        if set(options) - {'device','cache_dir','revision','model_dir','manifest','manifest_sha256'}:
            raise ValueError('Native-only audio inference accepts only local asset locations and device')
        if spec.configuration != configuration(spec.configuration):
            raise ValueError('Invalid audio RAW configuration')

    def prepare_inference(options, spec):
        native, close = build({**options, **spec.configuration})
        try:
            identity = native_identity(native, model_identity=native.model_identity, protocol=PROTOCOL)
            def response(*, strength=1., seed=0, ids):
                if (not ids or not isinstance(ids, (tuple, list)) or
                    any(type(token) is not int or not 0 <= token < native.model.config.vocab_size for token in ids)
                    or len(ids) > native.model.config.max_position_embeddings):
                    raise ValueError('Invalid native token sequence')
                return native._response(ids, scale=strength).detach()
            binding = InferenceBinding(native.network, identity, close, response=response)
            binding.audio_native = native
            return binding
        except BaseException:
            close()
            raise

    inference = InferenceBackend(name, describe({}), prepare_inference, validate_inference, configure_capabilities=describe)
    training = ResponseBackend(name, describe({}), prepare, validate, configure_capabilities=describe)
    return training, inference


def attach_response(network, adapter_type, host, identity, *, checkpoint_modules=()):
    try:
        adapter = adapter_type(host, network, model_identity=identity, pg_source_profile=SOURCE,
                               penalty_input_domain=DOMAIN)
        # Expose the actual shared-net modules and capture the same strength for
        # checkpoint replay, including the scale-zero teacher observations.
        adapter.network = network
        from .backends import checkpoint_with_adapter_scale
        for module in checkpoint_modules:
            adapter._checkpointing.append(checkpoint_with_adapter_scale(module, network))
    except BaseException:
        if 'adapter' in locals():
            adapter.close_checkpointing()
        network.close()
        raise
    def close():
        adapter.close_checkpointing()
        network.close()
    return adapter, close


@contextmanager
def studio_rack(leaves, open_one):
    from contextlib import ExitStack
    with ExitStack() as stack:
        networks = [(stack.enter_context(open_one(path)), weight) for path, weight in leaves]
        @contextmanager
        def scaled(strength):
            with ExitStack() as scales:
                for network, weight in networks:
                    scales.enter_context(network.scaled(strength * weight))
                yield
        yield scaled
