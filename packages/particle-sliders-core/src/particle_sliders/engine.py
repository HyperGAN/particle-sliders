"""Conditional native-response GAN using released ParticleGAN components.

HyperGAN supplies the backend operations used by this shared engine. The game
runs against the installed numerical backend and records that release's identity (version,
source profile and source hash) as checkpoint provenance in the game
signature; it does not refuse an installed release for differing from the
reference release named by ``engine_release.json``.

Backends own frozen conditioning and differentiable response generation. This
module owns the adversarial game, optimizer lifecycle, sampling and checkpoint
contract. It does not implement ParticleGAN's loss or regularizer mathematics.
"""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, fields, is_dataclass
import hashlib
from importlib.metadata import version
import inspect
import json
import math
from pathlib import Path
import platform

import torch
from torch import nn
from hypergan import backend as training_backend
from hypergan.backend import recipe as get_recipe, schedule as scale_learning_rates

from ._release import (
    DEFAULT_PRESET, PG_SOURCE_COMMIT, PG_SOURCE_PROFILE, PG_SOURCES_SHA256,
    PG_VERSION, PG_WHEEL_SHA256,
)
from .optimizer_policy import configure_dense_profile, optimizer_diagnostics
from .restoration import _RESTORATION_FAILED, _restore_all, native_cleanup, _rng_devices
from .weight_policy import require_no_weight_ema

# The penalty input domain is the only profile-adjacent value still validated:
# it selects the critic-penalty branch, so it is an API-shape concern, not a
# release identity. Source profiles are accepted as declared and recorded.
_PENALTY_INPUT_DOMAINS = ('auto', 'continuous')
BOUNDARY_MODES = ('strict', 'upstream_settlement')
_STRICT_PRESETS = (DEFAULT_PRESET, 'bispf_optimized', 'bispf', 'empf')
UPSTREAM_LOCKED_OVERRIDE_KEYS = frozenset({
    'ema',
    'ema_decay',
    'regularizer',
    'l2_alpha',
    'weight_decay',
    'loss',
    'loss_type',
    'adversarial_loss',
    'critic_formulation',
    'b_cap',
    'grad_penalty',
    'gradient_penalty',
    'penalty',
    'penalty_type',
    'r1_gamma',
    'r2_gamma',
    'optimizer',
    'optimizer_class',
    'optimizer_cls',
    'optimizer_family',
})
_UPSTREAM_LOCKED_OVERRIDE_PREFIXES = (
    'regularizer.',
    'particlegan.regularizer.',
    'loss.',
    'adversarial_loss.',
    'penalty.',
    'grad_penalty.',
    'gradient_penalty.',
    'b_cap.',
    'optimizer.',
)


def is_upstream_locked_override(key):
    """Return True if ``key`` targets an UPSTREAM_LOCKED formulation field."""
    if not isinstance(key, str):
        return False
    lowered = key.strip().lower()
    if lowered in UPSTREAM_LOCKED_OVERRIDE_KEYS:
        return True
    if lowered.startswith(_UPSTREAM_LOCKED_OVERRIDE_PREFIXES):
        return True
    return lowered.endswith(('.ema_decay', '.b_cap', '.l2_alpha', '.adversarial_loss',
                             '.optimizer_class', '.optimizer_family'))


def _released_sources(profile=PG_SOURCE_PROFILE):
    """Hash the installed ParticleGAN sources as provenance.

    ``profile`` is accepted for call-site compatibility; the returned hash
    always describes the ParticleGAN sources actually installed, whatever
    release they belong to. It never refuses an installed release.
    """
    return training_backend.sources_sha256()


def validate_engine_domain(response_shape, *, response_domain,
                           pg_source_profile=PG_SOURCE_PROFILE, penalty_input_domain='auto'):
    """Pre-forward host gate for native shape + declared penalty domain.

    This never installs a package, applies a patch or reshapes a response.
    Callers declare native geometry and pass a source profile that is recorded
    as provenance in the game signature. The installed ParticleGAN release
    accepts explicit continuous vectors of any width; automatic dispatch
    retains its shape gates.
    """
    if penalty_input_domain not in _PENALTY_INPUT_DOMAINS:
        raise ValueError('penalty_input_domain must be one of ' + repr(_PENALTY_INPUT_DOMAINS))
    sources = _released_sources(pg_source_profile)
    shape = tuple(response_shape)
    if not shape or shape[0] != 1 or any(type(v) is not int or v < 1 for v in shape):
        raise ValueError('response requires positive native dimensions and leading singleton batch')
    if response_domain == 'continuous_field':
        if len(shape) not in (4, 5) or penalty_input_domain != 'auto':
            raise ValueError('continuous_field requires genuine native 4D/5D shape on release auto profile')
        resolved = 'image'
    elif response_domain == 'continuous_packed':
        if len(shape) != 3 or penalty_input_domain != 'auto':
            raise ValueError('continuous_packed requires genuine native rank3 shape on release auto profile')
        # PG0.20.1 itself selects its rank>=3/image penalty branch. Preserve
        # that official law without recasting token axes as spatial geometry.
        resolved = 'image'
    elif response_domain == 'continuous_vector':
        if len(shape) != 2 or (shape[1] >= 170 and penalty_input_domain != 'continuous'):
            raise ValueError('released ParticleGAN auto dispatch cannot admit flat continuous vectors with width >=170')
        resolved = 'continuous'
    else:
        raise ValueError('unsupported response_domain; categorical fallback is forbidden')
    return dict(pg_source_profile=pg_source_profile, penalty_input_domain=penalty_input_domain,
                pg_sources_sha256=sources, resolved_penalty_domain=resolved)


def engine_options(options):
    """Validate explicit product configuration and return the engine constructor keys.

    A product may state ``pg_version``, ``pg_source_profile`` and
    ``penalty_input_domain``. The version and source profile are accepted as
    declared and recorded as provenance; only the penalty input domain is
    validated, because it selects the critic-penalty branch.
    """
    profile = options.get('pg_source_profile', PG_SOURCE_PROFILE)
    domain = options.get('penalty_input_domain', 'auto')
    if domain not in _PENALTY_INPUT_DOMAINS:
        raise ValueError('penalty_input_domain must be one of ' + repr(_PENALTY_INPUT_DOMAINS))
    return dict(pg_source_profile=profile, penalty_input_domain=domain)

def _implementation_sources(backend, critic, provider=None):
    objects = [backend, backend.network, critic]
    if provider is not None:
        objects.append(provider)
    seen = set()
    # Include wrapped native product adapters and their routed submodules.
    # Module traversal reads classes only; no pretrained parameter copies.
    for _ in range(3):
        for owner in tuple(objects):
            if id(owner) in seen:
                continue
            seen.add(id(owner))
            for name in ('backend', 'runtime', 'model', 'transformer', 'slider', 'adapter'):
                obj = getattr(owner, name, None)
                if obj is not None and not isinstance(obj, (str, bytes, int, float, bool, complex)):
                    objects.append(obj)
            if isinstance(owner, nn.Module):
                objects.extend(owner.modules())
    result = {'hypergan.backend': hashlib.sha256(Path(training_backend.__file__).read_bytes()).hexdigest(),
              'particle_sliders.engine': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'particle_sliders.restoration': hashlib.sha256(
                  Path(__file__).with_name('restoration.py').read_bytes()).hexdigest()}
    for obj in objects:
        cls = type(obj)
        try:
            source = inspect.getsourcefile(cls)
        except TypeError as exc:
            raise ValueError('implementation class must have inspectable source') from exc
        if source is None:
            raise ValueError('implementation class must have inspectable source')
        result[cls.__module__] = hashlib.sha256(Path(source).read_bytes()).hexdigest()
    return result


def _architectures(backend, critic):
    result, visited = {}, set()
    pending = [('backend', backend), ('critic', critic)]
    for _ in range(4):
        following = []
        for name, owner in pending:
            if id(owner) in visited:
                continue
            visited.add(id(owner))
            if isinstance(owner, nn.Module):
                result[name] = dict(
                    tree=[(n, type(m).__module__ + '.' + type(m).__qualname__, m.extra_repr(), m.training,
                           {key: getattr(m, key) for key in ('backend', 'attention_backend', 'gradient_checkpointing')
                            if isinstance(getattr(m, key, None), (str, int, float, bool))})
                          for n, m in owner.named_modules()],
                    parameters={n: (list(p.shape), str(p.dtype), p.requires_grad)
                                for n, p in owner.named_parameters()},
                    buffers={n: (list(p.shape), str(p.dtype)) for n, p in owner.named_buffers()})
                config = getattr(owner, 'config', None)
                if config is not None and hasattr(config, 'to_dict'):
                    result[name]['config'] = _identity(config.to_dict())
            for attr in ('network', 'backend', 'runtime', 'model', 'transformer', 'slider', 'adapter'):
                value = getattr(owner, attr, None)
                if value is not None and not isinstance(value, (str, bytes, int, float, bool, complex)):
                    following.append((name + '.' + attr, value))
        pending = following
    return result


def _identity(value):
    """Stable frozen-row identity, including conditioning and native geometry."""
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
        return dict(shape=list(tensor.shape), dtype=str(tensor.dtype),
                    sha256=hashlib.sha256(tensor.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())
    if is_dataclass(value):
        return {f.name: _identity(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        if any(not isinstance(k, str) for k in value):
            if any(not isinstance(k, (str, int, float, bool)) for k in value):
                raise TypeError('conditioning dictionaries require scalar keys')
            # Native Transformers configs include integer id2label keys. Keep
            # key types explicit so integer 0 cannot alias the string "0".
            return {'__typed_mapping__': [[type(k).__name__, k, _identity(v)]
                    for k, v in sorted(value.items(), key=lambda item: (type(item[0]).__name__, str(item[0])))]}
        return {k: _identity(v) for k, v in sorted(value.items())}
    if isinstance(value, (tuple, list)):
        return [_identity(v) for v in value]
    if isinstance(value, str):
        return str(value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    raise TypeError('unsupported frozen conditioning identity: ' + type(value).__name__)


def _hash(value):
    return hashlib.sha256(json.dumps(_identity(value), sort_keys=True, allow_nan=False).encode()).hexdigest()


def _validate_module(module, state):
    expected = module.state_dict()
    if state.keys() != expected.keys():
        raise ValueError('checkpoint module keys differ')
    for name, tensor in state.items():
        target = expected[name]
        if not isinstance(target, torch.Tensor):
            if tensor != target:
                raise ValueError('checkpoint module extra state differs: ' + name)
            _finite_tree(tensor)
            continue
        if not isinstance(tensor, torch.Tensor) or tensor.shape != target.shape or tensor.dtype != target.dtype:
            raise ValueError('checkpoint tensor schema differs: ' + name)
        if not torch.isfinite(tensor).all():
            raise ValueError('checkpoint has nonfinite tensor: ' + name)


def _finite_tree(value):
    if isinstance(value, torch.Tensor):
        if not torch.isfinite(value).all():
            raise ValueError('checkpoint contains nonfinite optimizer or regularizer state')
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError('checkpoint contains nonfinite optimizer or regularizer state')
    elif isinstance(value, dict):
        for v in value.values():
            _finite_tree(v)
    elif isinstance(value, (tuple, list)):
        for v in value:
            _finite_tree(v)


def _optimizer_history_schema(packet):
    """Record absent histories separately from present, possibly empty slots."""
    result = {}
    for group in packet['param_groups']:
        for key in group['params']:
            if key not in packet['state']:
                result[key] = None
                continue
            slots = packet['state'][key]
            if any(not isinstance(name, str) for name in slots):
                raise ValueError('invalid checkpoint optimizer history fields')
            result[key] = sorted(slots)
    return result


def _validate_optimizer(optimizer, packet, *, require_history=False, completed_steps=None, generator=False):
    """Bind loaded update laws to the recipe before public optimizer restore.

    Native Adam restores group settings without validating them. The recipe
    owns every setting except the scheduled learning rate; reject changed
    settings even when Adam would accept them or fail only on the next step.
    """
    if (not isinstance(packet, dict) or not isinstance(packet.get('param_groups'), list)
            or not isinstance(packet.get('state'), dict)
            or len(packet['param_groups']) != len(optimizer.param_groups)):
        raise ValueError('checkpoint optimizer groups differ')
    identifiers = set()
    for saved, live in zip(packet['param_groups'], optimizer.param_groups):
        if not isinstance(saved, dict) or saved.keys() != live.keys():
            raise ValueError('checkpoint optimizer group fields differ')
        if not isinstance(saved['params'], list) or len(saved['params']) != len(live['params']):
            raise ValueError('checkpoint optimizer parameter count differs')
        for name in live.keys() - {'params', 'lr'}:
            if saved[name] != live[name]:
                raise ValueError('checkpoint optimizer setting differs: ' + name)
        rate = saved['lr']
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0:
            raise ValueError('invalid checkpoint optimizer learning rate')
        for key, parameter in zip(saved['params'], live['params']):
            if type(key) is not int or key in identifiers:
                raise ValueError('invalid checkpoint optimizer parameter IDs')
            identifiers.add(key)
            slots = packet['state'].get(key, {})
            if not isinstance(slots, dict):
                raise ValueError('invalid checkpoint optimizer history')
            if require_history and not slots:
                raise ValueError('started generator optimizer requires every parameter history')
            for name in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq', 'momentum_buffer'):
                if name in slots and (not isinstance(slots[name], torch.Tensor)
                                      or slots[name].shape != parameter.shape
                                      or slots[name].dtype != parameter.dtype):
                    raise ValueError('checkpoint optimizer tensor schema differs')
                if name in ('exp_avg_sq', 'max_exp_avg_sq') and name in slots and (slots[name] < 0).any():
                    raise ValueError('checkpoint optimizer second moment is negative')
            if 'step' in slots:
                count = slots['step']
                if isinstance(count, torch.Tensor):
                    if count.ndim != 0:
                        raise ValueError('invalid checkpoint optimizer step count')
                    count = count.item()
                if (isinstance(count, bool) or not isinstance(count, (int, float))
                        or (isinstance(count, float) and (not math.isfinite(count) or not count.is_integer()))
                        or count < 0):
                    raise ValueError('invalid checkpoint optimizer step count')
                if isinstance(optimizer, torch.optim.Adam) and completed_steps is not None:
                    if ((generator and count != completed_steps)
                            or (not generator and not 1 <= count <= completed_steps)):
                        raise ValueError('checkpoint Adam step count differs from completed updates')
            if slots and isinstance(optimizer, torch.optim.Adam):
                required = {'step', 'exp_avg', 'exp_avg_sq'}
                if live['amsgrad']:
                    required.add('max_exp_avg_sq')
                if slots.keys() != required:
                    raise ValueError('checkpoint Adam history fields differ')
    if not packet['state'].keys() <= identifiers:
        raise ValueError('unknown checkpoint optimizer parameter history')


class ConditionalParticleGAN:
    """Caller-owned conditional game; ``step`` performs one D and one G update.

    ``backend.generated(prepared)`` must keep the row's sign active through
    checkpoint recomputation, and return its native response shape. ``critic``
    accepts (response, condition) and returns raw [batch] or [batch,1] logits.
    The reference law is fixed Gaussian noise; fake coordinates add the paired
    response residual. No squared-error/reconstruction loss is optimized.
    """

    def __init__(self, backend, prepared_rows, critic, *, conditions=None, particles=None,
                 prior=None, target_mode='residual',
                 response_domain='continuous_field', response_scale=1.0,
                 preset=DEFAULT_PRESET, batch_size=2, seed=7, total_steps=100,
                 sigma=1.0, recipe_overrides=None, sampling='balanced',
                 optimizer_dense_profile=None,
                 pg_source_profile=PG_SOURCE_PROFILE, penalty_input_domain='auto',
                 boundary_mode='strict', ema_decay=None):
        if boundary_mode not in BOUNDARY_MODES:
            raise ValueError(f'boundary_mode must be one of {BOUNDARY_MODES!r}, got {boundary_mode!r}')
        require_no_weight_ema(ema_decay)
        if penalty_input_domain not in _PENALTY_INPUT_DOMAINS:
            raise ValueError('penalty_input_domain must be one of ' + repr(_PENALTY_INPUT_DOMAINS))
        if not isinstance(preset, str) or not preset.strip():
            raise ValueError('preset must be a nonempty preset name')
        if boundary_mode == 'strict' and preset not in _STRICT_PRESETS:
            raise ValueError(
                f'strict boundary_mode requires {DEFAULT_PRESET} or an explicit BISPF or EMPF preset, '
                f'got {preset!r}; pass boundary_mode="upstream_settlement" for non-pinned upstream presets'
            )
        recipe_owned = preset in (DEFAULT_PRESET, 'empf') or (
            boundary_mode == 'upstream_settlement' and preset.startswith('unified_')
        )
        if recipe_owned and optimizer_dense_profile is None:
            optimizer_dense_profile = 'recipe'
        if recipe_owned and optimizer_dense_profile != 'recipe':
            raise ValueError(f'{preset} requires the stock recipe optimizer profile')
        if optimizer_dense_profile is None:
            optimizer_dense_profile = 'auto'
        self.boundary_mode = boundary_mode
        self.evidence_use = 'upstream_settlement' if boundary_mode == 'upstream_settlement' else 'production'
        if type(batch_size) is not int or not 2 <= batch_size <= 512:
            raise ValueError('batch_size must be an integer in [2,512]')
        if type(total_steps) is not int or total_steps < 1:
            raise ValueError('total_steps must be a positive integer')
        if type(seed) is not int or not 0 <= seed < 2**63 - 100:
            raise ValueError('invalid seed')
        if target_mode not in ('residual', 'direct'):
            raise ValueError("target_mode must be 'residual' or 'direct'")
        if not math.isfinite(response_scale) or response_scale <= 0:
            raise ValueError('sigma and response_scale must be finite and positive')
        if not math.isfinite(sigma) or (sigma <= 0 if target_mode == 'residual' else sigma < 0):
            raise ValueError(
                'sigma and response_scale must be finite and positive'
                if target_mode == 'residual'
                else 'sigma must be finite and nonnegative for direct target_mode'
            )
        if sampling not in ('balanced', 'replacement'):
            raise ValueError('sampling must be balanced or replacement')
        self.target_mode = target_mode
        self.backend, self.network, self.critic = backend, backend.network, critic
        trainables = [p for p in self.network.parameters() if p.requires_grad]
        d_parameters = [p for p in critic.parameters() if p.requires_grad]
        if not trainables or not d_parameters:
            raise ValueError('generator and critic require trainable parameters')
        self.device = trainables[0].device
        if any(p.device != self.device or p.dtype != torch.float32 for p in trainables + d_parameters):
            raise ValueError('all trainables must share float32 dtype and device')
        if set(map(id, trainables)) & set(map(id, critic.parameters())):
            raise ValueError('generator and critic parameter ownership overlaps')
        if any(p.requires_grad is False for p in self.network.parameters()):
            raise ValueError('backend.network must contain adapter trainables only')
        if getattr(critic, 'score_bound', 0) != 0:
            raise ValueError('critic must produce unbounded raw logits')
        self.provider = prepared_rows if callable(getattr(prepared_rows, 'identity', None)) else None
        self.rows = prepared_rows if self.provider is not None else tuple(deepcopy(tuple(prepared_rows)))
        if len(self.rows) < 2:
            raise ValueError('at least two frozen response rows required')
        shape = tuple(self.provider.response_shape) if self.provider is not None else tuple(self.rows[0].target.shape)
        self.response_shape = shape
        domain = validate_engine_domain(shape, response_domain=response_domain,
            pg_source_profile=pg_source_profile, penalty_input_domain=penalty_input_domain)
        pg_sources_sha256 = domain['pg_sources_sha256']
        installed = training_backend.version()
        if boundary_mode == 'strict':
            if installed != PG_VERSION:
                raise ValueError(
                    f'strict boundary_mode requires pinned ParticleGAN {PG_VERSION} from engine_release.json, '
                    f'found {installed}; pass boundary_mode="upstream_settlement" for upstream release evaluation'
                )
            if pg_source_profile != PG_SOURCE_PROFILE:
                raise ValueError(
                    f'strict boundary_mode requires pinned pg_source_profile {PG_SOURCE_PROFILE!r}, '
                    f'found {pg_source_profile!r}; pass boundary_mode="upstream_settlement" for upstream release evaluation'
                )
            if pg_sources_sha256 != PG_SOURCES_SHA256:
                raise ValueError(
                    'strict boundary_mode detected ParticleGAN source drift against engine_release.json '
                    f'({pg_sources_sha256[:12]} != {PG_SOURCES_SHA256[:12]}); '
                    'pass boundary_mode="upstream_settlement" for upstream release evaluation'
                )
        self.targets = None
        if self.provider is None:
            for row in self.rows:
                self._validate_response(row)
            self.targets = torch.cat([r.target for r in self.rows]).detach().to(device=self.device, dtype=torch.float32)
        self.conditions = None
        if conditions is not None:
            self._validate_conditions(conditions, len(self.rows), allow_spatial=(target_mode == 'direct'))
            self.conditions = conditions.detach().to(device=self.device, dtype=torch.float32).clone()
        elif self.provider is None or not callable(getattr(self.provider, 'conditions', None)):
            raise ValueError('conditions tensor or lazy provider.conditions(indices) is required')
        self.response_domain, self.response_scale = response_domain, float(response_scale)
        self.batch_size, self.sigma = batch_size, float(sigma)
        # Preserve the authoritative PG0.20.1 research recipe's declared precision.
        # This native host executes FP32 leaves without GANTrainer autocast; bind
        # that separately below instead of rewriting the public recipe.
        options = dict(batch_size=batch_size, total_steps=total_steps)
        self.prior = None
        self._native_prior = False
        self._sampled_prior_indices = None
        self._last_sampled_prior_indices = None
        if prior is not None and particles is not None:
            raise ValueError('pass either particles or prior, not both')
        if prior is not None:
            prior_z = getattr(prior, 'z', None)
            if (not isinstance(prior, nn.Module) or not isinstance(prior_z, nn.Parameter)
                    or prior_z.ndim != 2 or min(prior_z.shape) < 1 or not prior_z.requires_grad
                    or not any(p is prior_z for p in trainables)):
                raise ValueError('prior must be a native prior module whose z Parameter is owned by backend.network')
            self.prior = prior
            self._native_prior = True
            options.update(num_particles=len(prior_z), z_dim=prior_z.shape[1])
        elif particles is not None:
            if (not isinstance(particles, nn.Parameter) or particles.ndim != 2
                    or min(particles.shape) < 1 or not particles.requires_grad
                    or not any(p is particles for p in trainables)):
                raise ValueError('particles must be the actual routed bank owned by backend.network')
            self.prior = nn.Module()
            self.prior.register_parameter('z', particles)
            options.update(num_particles=len(particles), z_dim=particles.shape[1])
        overrides = dict(recipe_overrides or {})
        for name, value in options.items():
            if name in overrides and overrides[name] != value:
                raise ValueError('recipe override contradicts actual ' + name)
        locked_overrides = sorted(key for key in overrides if is_upstream_locked_override(key))
        if locked_overrides:
            if 'ema_decay' in overrides:
                require_no_weight_ema(overrides['ema_decay'])
            raise ValueError(
                'UPSTREAM_LOCKED formulation boundary forbids recipe overrides: ' + str(locked_overrides)
            )
        # Alternative objectives/optimizer laws require a separately reviewed arm.
        allowed = {'num_particles', 'z_dim', 'batch_size', 'total_steps', 'lr',
                   'd_lr_mult', 'prior_lr_mult', 'training_precision',
                   'prior_kind', 'sigma_rel', 'standardize', 'prior_reg'}
        if set(overrides) - allowed:
            raise ValueError('unsupported recipe overrides: ' + str(sorted(set(overrides) - allowed)))
        options.update(overrides)
        # The upstream Recipe uses numeric zero for disabled weight EMA.
        self.recipe = get_recipe(preset, ema_decay=0.0, **options)
        if recipe_owned:
            self.optimizer_policy = dict(requested='recipe', resolved=self.recipe.optimizer_dense_profile)
        else:
            self.recipe, self.optimizer_policy = configure_dense_profile(self.recipe, optimizer_dense_profile)
        self.opt_g, self.opt_d, self.loss, self.penalty, self.spread = training_backend.training_components(
            self.recipe, self.network, critic, self.prior,
            penalty_input_domain=penalty_input_domain, bind_records=recipe_owned)
        self._check_optimizer_ownership(trainables, d_parameters)
        self.base_lrs = [[g['lr'] for g in opt.param_groups] for opt in (self.opt_g, self.opt_d)]
        self.streams = {name: torch.Generator().manual_seed(seed + offset)
                        for name, offset in (('d_rows', 10), ('d_noise', 20), ('g_rows', 30), ('g_noise', 40))}
        self.sampling = sampling
        self.row_orders = {phase: torch.empty(0, dtype=torch.int64) for phase in ('d', 'g')}
        self.row_cursors = dict(d=0, g=0)
        self.exposures = {phase: torch.zeros(len(self.rows), dtype=torch.int64) for phase in ('d', 'g')}
        self.model_cpu_rng = torch.Generator().manual_seed(seed + 80).get_state()
        self.model_cuda_rng = (torch.Generator(device=self.device).manual_seed(seed + 80).get_state()
                               if self.device.type == 'cuda' else None)
        self.completed_steps = 0
        self._failed = False
        self._export_loaded = False
        self._signature = dict(pg_version=installed,
            pg_release_wheel_sha256=PG_WHEEL_SHA256 if installed == PG_VERSION else None,
            pg_source_commit=PG_SOURCE_COMMIT if installed == PG_VERSION else None,
            pg_sources_sha256=pg_sources_sha256, implementation_sources=_implementation_sources(backend, critic, self.provider),
            pg_source_profile=pg_source_profile,
            pg_patch_sha256=None, host_training_precision='float32',
            boundary_mode=self.boundary_mode, evidence_use=self.evidence_use,
            runtime=dict(python=platform.python_version(), torch=str(torch.__version__), cuda=torch.version.cuda,
                         numpy=version('numpy'), deterministic=torch.are_deterministic_algorithms_enabled(),
                         tf32_matmul=torch.backends.cuda.matmul.allow_tf32),
            architectures=_architectures(backend, critic),
            recipe=asdict(self.recipe), optimizer_policy=self.optimizer_policy,
            backend=_identity(backend.metadata()),
            rows_sha256=_hash(self.provider.identity() if self.provider is not None else self.rows),
            conditions_sha256=(_hash(self.conditions) if self.conditions is not None else 'bound-by-provider-identity'),
            row_count=len(self.rows), sampling=sampling,
            response_domain=response_domain, resolved_penalty_domain=domain['resolved_penalty_domain'],
            penalty_input_domain=penalty_input_domain, response_shape=list(shape[1:]),
            response_scale=self.response_scale, sigma=self.sigma,
            generator_arm='native_prior_gan' if self._native_prior else ('routed_particle_gan' if self.prior else 'adapter_gan'),
            objective='g_adv+public_prior;d_adv+public_penalty',
            network_schema={
                k: (list(v.shape), str(v.dtype)) if isinstance(v, torch.Tensor) else ('extra_state', _identity(v))
                for k, v in self.network.state_dict().items()
            })
        if self.target_mode != 'residual':
            self._signature['target_mode'] = self.target_mode

    def _check_optimizer_ownership(self, g_parameters, d_parameters):
        for optimizer, expected in ((self.opt_g, g_parameters), (self.opt_d, d_parameters)):
            owned = [p for group in optimizer.param_groups for p in group['params']]
            if len(owned) != len(set(map(id, owned))) or set(map(id, owned)) != set(map(id, expected)):
                raise ValueError('optimizer ownership differs from declared trainables')

    def _validate_response(self, row):
        for tensor in (row.target, row.neutral):
            if (not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != self.response_shape
                    or tensor.requires_grad or not torch.isfinite(tensor).all()):
                raise ValueError('target and neutral must be frozen finite native responses of equal shape')

    @staticmethod
    def _validate_conditions(conditions, count, *, allow_spatial=False):
        valid_ndim = (conditions.ndim >= 2) if allow_spatial else (conditions.ndim == 2)
        if (not isinstance(conditions, torch.Tensor) or conditions.requires_grad
                or not valid_ndim or conditions.shape[0] != count
                or conditions.shape[1] < 1 or conditions.numel() < count
                or not torch.isfinite(conditions).all()):
            raise ValueError('conditions must be frozen finite [rows,K>=1] numeric coordinates')

    def _sample_ids(self, phase):
        generator = self.streams[phase + '_rows']
        if self.sampling == 'replacement':
            return torch.randint(len(self.rows), (self.batch_size,), generator=generator)
        pieces, remaining = [], self.batch_size
        while remaining:
            if self.row_cursors[phase] == len(self.row_orders[phase]):
                self.row_orders[phase] = torch.randperm(len(self.rows), generator=generator)
                self.row_cursors[phase] = 0
            cursor = self.row_cursors[phase]
            count = min(remaining, len(self.rows) - cursor)
            pieces.append(self.row_orders[phase][cursor:cursor + count])
            self.row_cursors[phase] += count
            remaining -= count
        return torch.cat(pieces)

    def _batch(self, phase):
        ids = self._sample_ids(phase)
        selected = {i: self.rows[i] for i in sorted(set(ids.tolist()))}
        for row in selected.values():
            self._validate_response(row)
        targets = torch.cat([selected[i].target for i in ids.tolist()]).detach().to(device=self.device, dtype=torch.float32)
        conditions = (self.conditions[ids.to(self.device)] if self.conditions is not None
                      else self.provider.conditions(ids))
        self._validate_conditions(conditions, len(ids), allow_spatial=(self.target_mode == 'direct'))
        conditions = conditions.detach().to(device=self.device, dtype=torch.float32)
        if self.sigma == 0.0:
            noise = torch.zeros((self.batch_size, *self.response_shape[1:]), device=self.device, dtype=torch.float32)
        else:
            noise = torch.randn((self.batch_size, *self.response_shape[1:]),
                                generator=self.streams[phase + '_noise']).to(device=self.device, dtype=torch.float32) * self.sigma
        return ids, noise, conditions, targets, selected

    def _generated(self, ids, selected):
        values = {i: self.backend.generated(selected[i]) for i in sorted(set(ids.tolist()))}
        shape = self.response_shape
        if any(v.shape != shape or v.device != self.device or not torch.isfinite(v).all() for v in values.values()):
            raise ValueError('generated response must preserve finite native shape and device')
        return torch.cat([values[i].float() for i in ids.tolist()])

    def _generated_for_phase(self, phase, ids, selected):
        if not self._native_prior or not callable(getattr(self.prior, 'sample', None)):
            return self._generated(ids, selected)
        z, idx = self.prior.sample(len(ids))
        z = z.to(device=self.device, dtype=torch.float32)
        idx = idx.to(device=self.device, dtype=torch.long)
        if phase == 'g':
            self._sampled_prior_indices = idx.detach()
        using_latent = getattr(self.network, 'using_latent', None)
        shape = self.response_shape
        if callable(using_latent):
            outputs = []
            for slot, row_id in enumerate(ids.tolist()):
                with using_latent(z[slot : slot + 1]):
                    value = self.backend.generated(selected[row_id])
                if value.shape != shape or value.device != self.device or not torch.isfinite(value).all():
                    raise ValueError('generated response must preserve finite native shape and device')
                outputs.append(value.float())
            return torch.cat(outputs, dim=0)
        return self._generated(ids, selected)

    def _sampled_prior_rows(self):
        if self._sampled_prior_indices is not None:
            return self._sampled_prior_indices
        if callable(getattr(self.backend, 'consume_sampled_rows', None)):
            rows = self.backend.consume_sampled_rows()
            if rows is not None:
                return rows.to(device=self.device, dtype=torch.long)
        return torch.arange(len(self.prior.z), device=self.device)

    @contextmanager
    def _model_stream(self):
        devices = [self.device.index or 0] if self.device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices), torch.autograd.set_multithreading_enabled(False):
            torch.set_rng_state(self.model_cpu_rng)
            if devices:
                torch.cuda.set_rng_state(self.model_cuda_rng, self.device)
            try:
                yield
            finally:
                self.model_cpu_rng = torch.get_rng_state()
                if devices:
                    self.model_cuda_rng = torch.cuda.get_rng_state(self.device)

    @property
    def optimizer_diagnostics(self):
        """Actual upstream dispatch counters, not checkpointed training state."""
        return dict(policy=deepcopy(self.optimizer_policy),
            generator=optimizer_diagnostics(self.opt_g), critic=optimizer_diagnostics(self.opt_d))

    @property
    def signature(self):
        """Read-only snapshot of this engine's source/model/data contract."""
        return deepcopy(self._signature)

    def step(self):
        if self._export_loaded:
            raise RuntimeError('inference export is not a resumable training checkpoint')
        if self._failed:
            raise RuntimeError('failed update: restore a qualified checkpoint before continuing')
        if self.completed_steps >= self.recipe.total_steps:
            raise RuntimeError('execution budget exhausted')
        try:
            with self._model_stream():
                return self._step()
        except BaseException:
            self._failed = True
            raise

    def _step(self):
        # Check actual response graph on step 0 BEFORE any D/optimizer update.
        g_ids, g_noise, g_condition, g_target, g_selected = self._batch('g')
        self._sampled_prior_indices = None
        generated = self._generated_for_phase('g', g_ids, g_selected)
        if not generated.requires_grad:
            raise ValueError('detached generator response; adversarial path is inactive')
        if self.completed_steps == 0:
            parameters = [p for p in self.network.parameters() if p.requires_grad]
            connected = torch.autograd.grad(generated.sum(), parameters, retain_graph=True, allow_unused=True)
            if any(gradient is None for gradient in connected):
                raise ValueError('generator trainable or routed bank is disconnected from response')
        scale_learning_rates(self.completed_steps, self.recipe, (self.opt_g, self.opt_d), self.base_lrs, self.prior)
        d_ids, d_noise, d_condition, d_target, d_selected = self._batch('d')
        self.opt_g.zero_grad(set_to_none=True)
        self.opt_d.zero_grad(set_to_none=True)
        flags = [p.requires_grad for p in self.critic.parameters()]
        try:
            with torch.no_grad():
                d_generated = self._generated_for_phase('d', d_ids, d_selected)
                if self.target_mode == 'direct':
                    d_real = d_target + d_noise
                    d_fake = d_generated + d_noise
                else:
                    d_real = d_noise
                    d_fake = d_noise + (d_generated - d_target) / self.response_scale
            # Match the released trainer. The tangent convolution belongs to the
            # real/fake critic pair only, never the penalty or generator pass.
            record = (
                getattr(self.opt_d, 'record', None)
                if self.recipe.critic_formulation in ('unified_v20', 'unified_v21', 'unified_v22')
                else None
            )
            try:
                if record is not None and hasattr(record, 'prepare_step_etc'):
                    record.prepare_step_etc(d_real)
                d_adv = self.loss.d_loss(self.critic(d_real, d_condition), self.critic(d_fake, d_condition))
            finally:
                if record is not None and hasattr(record, 'clear_step_etc'):
                    record.clear_step_etc()
            d_pen = self.penalty(self.critic, d_real, d_fake, d_condition)
            d_total = d_adv + d_pen
            if not torch.isfinite(d_total):
                raise FloatingPointError('nonfinite critic loss')
            d_total.backward()
            self._require_finite_gradients(self.critic)
            self.opt_d.step()
            self._require_finite_parameters(self.critic)
            self.opt_d.zero_grad(set_to_none=True)
            self.critic.requires_grad_(False)
            if self.target_mode == 'direct':
                g_real = g_target + g_noise
                g_fake = generated + g_noise
            else:
                g_real = g_noise
                g_fake = g_noise + (generated - g_target) / self.response_scale
            if hasattr(self.opt_g, 'bind_origin_sample'):
                self.opt_g.bind_origin_sample(g_fake)
            g_adv = self.loss.g_loss(self.critic(g_fake, g_condition), self.critic(g_real, g_condition))
            if not g_adv.requires_grad:
                raise ValueError('detached adversarial generator scalar')
            prior_loss = self.spread(self.prior.z) if self.spread else g_adv.new_zeros(())
            g_total = g_adv + prior_loss
            if not torch.isfinite(g_total):
                raise FloatingPointError('nonfinite generator loss')
            sampled_idx = None
            if self.prior is not None and hasattr(self.opt_g, 'set_sampled_rows'):
                sampled_idx = self._sampled_prior_rows()
                self.opt_g.set_sampled_rows(self.prior.z, sampled_idx)
            self._last_sampled_prior_indices = None if sampled_idx is None else sampled_idx.detach().cpu().tolist()
            if (
                self.recipe.optimizer_family in ('unified_v19_equil', 'unified_v20_equil', 'unified_v21_equil', 'unified_v22_equil')
                and hasattr(self.opt_g, 'backward_with_protected')
            ):
                # The v20/v21/v22 equilibrium optimizer protects the adversarial gradient and
                # separately accumulates the sparse auxiliary bank gradient.
                self.opt_g.backward_with_protected(g_adv, prior_loss if self.spread else None)
            else:
                training_backend.generator_backward(g_total, self.opt_g, g_adv)
            self._require_finite_gradients(self.network)
            self.opt_g.step()
            self._require_finite_parameters(self.network)
        finally:
            for parameter, flag in zip(self.critic.parameters(), flags):
                parameter.requires_grad_(flag)
        self.completed_steps += 1
        for phase, ids in (('g', g_ids), ('d', d_ids)):
            self.exposures[phase].index_add_(0, ids, torch.ones_like(ids))
        return dict(step=self.completed_steps, g_loss=float(g_total.detach()), g_adv=float(g_adv.detach()),
            prior_regularization=float(prior_loss.detach()), d_loss=float(d_total.detach()),
            d_adv=float(d_adv.detach()), d_pen=float(d_pen.detach()),
            g_rows=g_ids.tolist(), d_rows=d_ids.tolist(),
            g_unique_rows=int(torch.count_nonzero(self.exposures['g'])),
            d_unique_rows=int(torch.count_nonzero(self.exposures['d'])),
            g_row_exposures=int(self.exposures['g'].sum()),
            d_row_exposures=int(self.exposures['d'].sum()), **self.penalty.diagnostics())

    @staticmethod
    def _require_finite_gradients(module):
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in module.parameters()):
            raise FloatingPointError('nonfinite gradients')

    @staticmethod
    def _require_finite_parameters(module):
        if any(not torch.isfinite(p).all() for p in module.parameters()):
            raise FloatingPointError('nonfinite parameters after optimizer step')

    def state_dict(self):
        if self._export_loaded:
            raise RuntimeError('inference export is not a resumable training checkpoint')
        if self._failed:
            raise RuntimeError('cannot checkpoint an incomplete failed update')
        opt_g, opt_d = self.opt_g.state_dict(), self.opt_d.state_dict()
        return deepcopy(dict(schema='conditional-engine-v1', config=self._signature,
            completed_steps=self.completed_steps, network=self.network.state_dict(),
            critic=self.critic.state_dict(), prior=self.prior.state_dict() if self.prior else None,
            opt_g=opt_g, opt_d=opt_d,
            optimizer_history_schema={phase: _optimizer_history_schema(packet)
                                      for phase, packet in (('g', opt_g), ('d', opt_d))},
            spread=self.spread.state_dict() if self.spread else None,
            streams={k: v.get_state() for k, v in self.streams.items()},
            row_orders=self.row_orders, row_cursors=self.row_cursors, exposures=self.exposures,
            model_cpu_rng=self.model_cpu_rng, model_cuda_rng=self.model_cuda_rng))

    def _validate_state_dict(self, state):
        """Validate the complete packet using owned optimizer copies only."""
        saved_config = state.get('config')
        if isinstance(saved_config, dict) and any(
                saved_config.get(key) != self._signature.get(key)
                for key in ('boundary_mode', 'evidence_use')):
            raise ValueError(
                'checkpoint boundary_mode/evidence_use mismatch '
                f'({saved_config.get("boundary_mode")!r}/{saved_config.get("evidence_use")!r} != '
                f'{self._signature.get("boundary_mode")!r}/{self._signature.get("evidence_use")!r}); '
                'upstream_settlement runs can never silently alias production cohorts'
            )
        if isinstance(saved_config, dict) and any(
                saved_config.get(key) != self._signature.get(key)
                for key in ('pg_version', 'pg_source_profile', 'pg_sources_sha256')):
            raise ValueError(
                'checkpoint PG source/cohort mismatch (PG '
                + str(saved_config.get('pg_version')) + ', profile '
                + str(saved_config.get('pg_source_profile'))
                + '); resume with the original pinned particle-sliders-core/ParticleGAN '
                'source environment. Use a fresh cohort for this release; '
                'automatic checkpoint migration is not supported')
        if state.get('schema') != 'conditional-engine-v1' or saved_config != self._signature:
            raise ValueError('checkpoint objective, recipe, domain, source or conditioning mismatch; '
                             'resume with the original pinned source/model/data cohort or start a fresh cohort; '
                             'automatic checkpoint migration is not supported')
        if type(state['completed_steps']) is not int or not 0 <= state['completed_steps'] <= self.recipe.total_steps:
            raise ValueError('invalid checkpoint step')
        _validate_module(self.network, state['network'])
        _validate_module(self.critic, state['critic'])
        if self.prior:
            _validate_module(self.prior, state['prior'])
            names = [name for name, p in self.network.named_parameters() if p is self.prior.z]
            if not names or not torch.equal(state['network'][names[0]], state['prior']['z']):
                raise ValueError('checkpoint bank alias values disagree')
        elif state['prior'] is not None or state['spread'] is not None:
            raise ValueError('unexpected particle state in adapter-only arm')
        _finite_tree((state['opt_g'], state['opt_d'], state['spread']))
        _validate_optimizer(self.opt_g, state['opt_g'], require_history=state['completed_steps'] > 0,
                            completed_steps=state['completed_steps'], generator=True)
        _validate_optimizer(self.opt_d, state['opt_d'], completed_steps=state['completed_steps'])
        history_schema = {phase: _optimizer_history_schema(state['opt_' + phase]) for phase in ('g', 'd')}
        if state.get('optimizer_history_schema') != history_schema:
            raise ValueError('checkpoint optimizer history presence or fields differ')
        if state['streams'].keys() != self.streams.keys():
            raise ValueError('checkpoint sampler streams differ')
        for rng in list(state['streams'].values()) + [state['model_cpu_rng']]:
            torch.Generator().set_state(rng.cpu())
        expected_exposures = state['completed_steps'] * self.batch_size
        for key in ('row_orders', 'row_cursors', 'exposures'):
            if set(state[key]) != {'d', 'g'}:
                raise ValueError('checkpoint sampler phases differ')
        for phase in ('d', 'g'):
            order, cursor, counts = state['row_orders'][phase], state['row_cursors'][phase], state['exposures'][phase]
            if (not isinstance(order, torch.Tensor) or order.dtype != torch.int64 or order.ndim != 1
                    or len(order) not in (0, len(self.rows)) or type(cursor) is not int
                    or not 0 <= cursor <= len(order)):
                raise ValueError('invalid checkpoint sampler order/cursor')
            if len(order) and not torch.equal(order.cpu().sort().values, torch.arange(len(self.rows))):
                raise ValueError('checkpoint sampler order is not a row permutation')
            if (not isinstance(counts, torch.Tensor) or counts.dtype != torch.int64
                    or counts.shape != (len(self.rows),) or (counts < 0).any()
                    or int(counts.sum()) != expected_exposures):
                raise ValueError('invalid checkpoint row exposures')
            if self.sampling == 'balanced':
                if not expected_exposures and (len(order) or cursor):
                    raise ValueError('unstarted sampler cannot carry an advanced row order')
                if expected_exposures and (len(order) == 0 or cursor != ((expected_exposures - 1) % len(self.rows)) + 1):
                    raise ValueError('checkpoint cursor differs from completed-step coverage')
                cycles = expected_exposures // len(self.rows)
                expected_counts = torch.full((len(self.rows),), cycles, dtype=torch.int64)
                remainder = expected_exposures % len(self.rows)
                if remainder:
                    expected_counts[order[:remainder].cpu()] += 1
                if not torch.equal(counts.cpu(), expected_counts):
                    raise ValueError('checkpoint exposures differ from balanced row order')
            elif len(order) or cursor:
                raise ValueError('replacement sampler must not carry shuffled order')
        if self.device.type == 'cuda':
            torch.Generator(device=self.device).set_state(state['model_cuda_rng'])
        elif state['model_cuda_rng'] is not None:
            raise ValueError('CUDA checkpoint cannot silently resume on CPU')
        # Public optimizer restore on isolated copies validates BEFORE live mutation.
        # Copies contain adapter/critic parameters only, never a pretrained backend.
        # BISPF restore publishes a process-local thermal channel. Shadow
        # validation must preserve it even if the shadow load raises.
        shadow_g, shadow_d, shadow_spread = deepcopy((self.opt_g, self.opt_d, self.spread))
        restore_thermal = self._thermal_cleanup() if self.recipe.effective_critic_formulation == 'bispf' else None
        try:
            shadow_g.load_state_dict(deepcopy(state['opt_g']))
            if shadow_spread:
                shadow_spread.load_state_dict(deepcopy(state['spread']))
            shadow_d.load_state_dict(deepcopy(state['opt_d']))
        finally:
            if restore_thermal is not None:
                restore_thermal()

    def _thermal_cleanup(self):
        """Snapshot this device's process-local BISPF channel."""
        return training_backend.thermal_restorer(self.device)

    def _runtime_restorers(self):
        """Rollback ephemeral PG diagnostics/channel omitted from public packets.

        These are existing official objects, not a replacement serialization law.
        The session attempts all restorers even when live optimizer rollback fails.
        """
        penalty, record = self.penalty, self.opt_d.record
        stats = deepcopy(penalty.last_stats)
        collect_stats = penalty.collect_stats
        restorers = [lambda: setattr(penalty, 'last_stats', stats),
                     lambda: setattr(penalty, 'collect_stats', collect_stats)]
        if self.recipe.effective_critic_formulation == 'bispf':
            cooler = penalty.regularizer.cooler
            cooler_state = deepcopy(cooler.state_dict())
            restorers = [self._thermal_cleanup(), *restorers,
                         lambda: cooler.load_state_dict(cooler_state)]
        absent = object()
        transient = {name: getattr(record, name, absent) for name in ('_in_penalty', '_last_d_logits')}
        transient = {name: value.detach().clone() if isinstance(value, torch.Tensor) else value
                     for name, value in transient.items()}
        def restore_attribute(name, value):
            if value is absent:
                if hasattr(record, name):
                    delattr(record, name)
            else:
                setattr(record, name, value)
        restorers.extend(lambda name=name, value=value: restore_attribute(name, value)
                         for name, value in transient.items())
        return restorers

    def load_state_dict(self, state):
        """Validate and restore atomically; a failed rollback poisons the game.

        This engine owns its weights, optimizer histories, counters and runtime
        restoration. Callers never need to manipulate its internal health flags.
        A valid full checkpoint can recover a previously poisoned game.
        """
        devices = _rng_devices(self.network, self.critic, self.prior, self.device)
        with torch.random.fork_rng(devices=devices):
            self._validate_state_dict(state)
            with self._state_transaction():
                self._apply_state_dict(state)

    @contextmanager
    def rollback_on_error(self):
        """Protect a caller admission hook without committing an update.

        Successful hooks retain their intended changes. Rejected or interrupted
        hooks restore game state, native flags and ambient RNG; failed recovery
        poisons the game and explicitly marks the original exception.
        """
        if self._failed or self._export_loaded:
            self.state_dict()  # Raise the normal training-state diagnostic.
        with self._state_transaction():
            yield

    @contextmanager
    def _state_transaction(self):
        devices = _rng_devices(self.network, self.critic, self.prior, self.device)
        with torch.random.fork_rng(devices=devices):
            # A failed update or inference-only engine has no qualified full
            # training rollback packet. A valid incoming restore may recover it;
            # a failed attempt must leave it disabled.
            previous = None if self._failed or self._export_loaded else self.state_dict()
            restore_runtime = self._runtime_restorers()
            cleanup = [native_cleanup(module) for module in
                       (self.network, self.critic, self.prior) if module is not None]
            try:
                yield
            except BaseException as primary:
                if previous is None:
                    self._failed = True
                    setattr(primary, _RESTORATION_FAILED, True)
                    primary.add_note('restore failed on a disabled game; no resumable rollback packet exists')
                    actions = []
                else:
                    # This packet was captured from the healthy live engine.
                    # Do not re-enter public validation or recurse into restore.
                    def restore_game():
                        try:
                            self._apply_state_dict(previous)
                        except BaseException as rollback:
                            primary.add_note('game rollback failed; game disabled until valid restore: '
                                             + type(rollback).__name__ + ': ' + str(rollback))
                            raise
                    actions = [restore_game]
                def poison():
                    self._failed = True
                _restore_all([*actions, *restore_runtime, *cleanup],
                             primary=primary, on_failure=poison)
                raise

    def _apply_state_dict(self, state):
        """Apply a packet already checked by _validate_state_dict in this call."""
        self.network.load_state_dict(state['network'], strict=True)
        self.critic.load_state_dict(state['critic'], strict=True)
        if self.prior:
            self.prior.load_state_dict(state['prior'], strict=True)
            self.spread.load_state_dict(deepcopy(state['spread']))
        self.opt_g.load_state_dict(deepcopy(state['opt_g']))
        self.opt_d.load_state_dict(deepcopy(state['opt_d']))
        for name, generator in self.streams.items():
            generator.set_state(state['streams'][name].cpu())
        self.row_orders = {k: v.cpu().clone() for k, v in state['row_orders'].items()}
        self.row_cursors = dict(state['row_cursors'])
        self.exposures = {k: v.cpu().clone() for k, v in state['exposures'].items()}
        self.model_cpu_rng = state['model_cpu_rng'].cpu().clone()
        self.model_cuda_rng = deepcopy(state['model_cuda_rng'])
        self.completed_steps, self._failed, self._export_loaded = state['completed_steps'], False, False

    @torch.no_grad()
    def evaluate(self, index, *, seed=0):
        """Evaluate adapter modules without changing their modes or RNG streams.

        The backend owns evaluation mode for its frozen native model. This
        context owns only ``network`` and restores even mixed adapter modes.
        """
        devices = [self.device.index or 0] if self.device.type == 'cuda' else []
        modes = [(module, module.training) for module in self.network.modules()]
        try:
            self.network.eval()
            with torch.random.fork_rng(devices=devices):
                torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())
                if devices:
                    torch.cuda.set_rng_state(torch.Generator(device=self.device).manual_seed(seed).get_state(), self.device)
                return self.backend.generated(self.rows[index]).detach().clone()
        finally:
            for module, training in modes:
                module.training = training

    def export_state_dict(self):
        """Adapter-only payload, including the actual bank through network ownership."""
        if self._failed:
            raise RuntimeError('cannot export an incomplete failed update')
        return deepcopy(dict(schema='conditional-engine-adapter-v1', config=self._signature,
                             network=self.network.state_dict(), completed_steps=self.completed_steps))

    def load_export_state_dict(self, state):
        devices = _rng_devices(self.network, self.critic, self.prior, self.device)
        with torch.random.fork_rng(devices=devices):
            if state.get('schema') != 'conditional-engine-adapter-v1' or state.get('config') != self._signature:
                raise ValueError('adapter export protocol differs')
            if type(state['completed_steps']) is not int or not 0 <= state['completed_steps'] <= self.recipe.total_steps:
                raise ValueError('invalid adapter export step')
            _validate_module(self.network, state['network'])
            with self._state_transaction():
                self.network.load_state_dict(state['network'], strict=True)
                self.completed_steps = state['completed_steps']
                self._failed = False
                self._export_loaded = True
