"""Text-side binding for routed attention adapters and stock ParticleGAN."""

from contextlib import ExitStack, contextmanager
from hashlib import sha256
from importlib.metadata import version
import math
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from particle_sliders import anima_v2 as cycle28, joint2
from particle_sliders.anima_v2 import (
    PG_RAW_VERSIONS, PG_VERSION as PAIRED_PG_VERSION, Cycle28Branch, PairedFormCritic, pair_condition,
)
from particle_sliders.joint2 import JointComparatorCritic, SharedNetBranch
from particle_sliders.routed_mixer import Branch, Mixer
from particle_sliders.weight_policy import require_no_weight_ema
from particle_sliders.backends import PreparedResponse, ResponseRow
from particle_sliders.calibration import effective_dose, read_calibration
from particle_sliders.engine import ConditionalParticleGAN, DEFAULT_PRESET, PG_VERSION
from particlegan import init as pg_init

from . import digest, weight_export
from .text_backend import TextRecipe, text_backend
from .text_device import check_resources
from .text_replies import LEGACY_REPLY_TOKENS as DEFAULT_REPLY_TOKENS
from .text_replies import TRAINING_REPLY_TOKENS, full_replies, reply_budget

MODELS = {
    "glimmer": ("muse_glimmer", "a4e59da52a7bc87ae7251dd5545c0dd437c44b68"),
    "tiny-aya": ("cohere2", "af89d219b53ed9b13b8a4645f9c8028973510324"),
}
FORMAT = "text-vibe-routed-v2"
PAIRED_FORMAT = "text-vibe-anima-2b-v2"
JOINT2_FORMAT = "text-vibe-joint2-r16-v1"
# Fresh fits use the joint2 winner. The cycle28 profile stays loadable for
# archived RAWs and their unions.
PROFILE = joint2.PROFILE
CYCLE28_PROFILE = cycle28.PROFILE
PROFILES = {PROFILE: joint2, CYCLE28_PROFILE: cycle28}
PROFILE_FORMATS = {PROFILE: JOINT2_FORMAT, CYCLE28_PROFILE: PAIRED_FORMAT}


def geometry(formulation=PROFILE, *, pg_version=PG_VERSION):
    return PROFILES[formulation].geometry(pg_version=pg_version)


LEGACY_FORMAT = "text-vibe-routed-empf-v1"
LEGACY_PG_VERSION = "0.12.0"
ROUTED_PG_VERSIONS = ("0.16.0", "0.16.2", "0.17.0", "0.18.0", "0.18.1", "0.19.0", "0.19.1", "0.20.0", PG_VERSION)
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")


# Product training budgets and starting rates for the stock batch-two game.
TEXT_RECIPES = {
    "inkling-2-mini": TextRecipe(448, 1024, 1, 0.00075, 0.009),
    "tiny-aya": TextRecipe(448, 1024, 1, 0.00075, 0.009),
    "glimmer": TextRecipe(32, 128, 7, 0.001, 0.018),
}


def text_recipe(model):
    recipe = TEXT_RECIPES.get(model)
    if recipe is not None:
        return recipe
    backend = text_backend(model)
    if backend is None:
        raise ValueError(f"No text Vibe backend is installed for {model}")
    return backend.recipe


def require_formulation(*, fresh=False):
    installed = version("particlegan")
    accepted = (PAIRED_PG_VERSION,) if fresh else PG_RAW_VERSIONS
    if installed not in accepted:
        raise RuntimeError(f"Expected ParticleGAN {' or '.join(accepted)} for this text runtime, found {installed}")
    return installed


def raw_weight_policy(meta):
    return (
        meta.get("particlegan") in (LEGACY_PG_VERSION, *ROUTED_PG_VERSIONS, *PG_RAW_VERSIONS)
        and meta.get("weights") == "raw"
        and meta.get("ema_decay", False) is None
    )


def raw_text_format(meta):
    for formulation, paired_format in PROFILE_FORMATS.items():
        if meta.get("format") == paired_format:
            return (meta.get("particlegan") in PROFILES[formulation].PG_RAW_VERSIONS
                    and meta.get("formulation") == formulation
                    and meta.get("geometry") == geometry(formulation, pg_version=meta["particlegan"]))
    if meta.get("formulation") is not None:
        return False
    if meta.get("format") == LEGACY_FORMAT:
        return meta.get("particlegan") == LEGACY_PG_VERSION
    return meta.get("format") == FORMAT and meta.get("particlegan") in ROUTED_PG_VERSIONS


def token_gain(schedule, position):
    if schedule == "constant":
        return 1.0
    if schedule not in ("early", "late"):
        raise ValueError("Unknown text strength schedule")
    early = 1.5 if position < 4 else 0.5 if position < 8 else 1.0
    return early if schedule == "early" else 2.0 - early


class TextAdapter(nn.Module):
    def __init__(self, tower, *, formulation=PROFILE, names=None):
        super().__init__()
        if formulation not in (*PROFILES, None):
            raise ValueError(f"Unsupported text adapter formulation {formulation!r}")
        self.formulation = formulation
        self.names = list(names) if names is not None else [
            f"layers.{i}.self_attn.{name}" for i in range(len(tower.layers)) for name in PROJECTIONS
        ]
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError("Expected distinct native projection targets")
        self.particles = PROFILES[formulation].shared_particles() if formulation else nn.Parameter(torch.randn(128, 4))
        if formulation == PROFILE:
            # The one shared mixing net is owned here and saved once.
            self.net = joint2.shared_net()
            branch_type = lambda inputs, outputs: SharedNetBranch(inputs, outputs, self.net)  # noqa: E731
        else:
            branch_type = Cycle28Branch if formulation == CYCLE28_PROFILE else Branch
        self.branches = nn.ModuleList()
        for name in self.names:
            module = tower.get_submodule(name)
            self.branches.append(branch_type(module.in_features, module.out_features))


class FreshWeights(nn.Module):
    """Only the new bank and DOWN matrices participate in the scoped initializer."""

    def __init__(self, adapter):
        super().__init__()
        self.bank = adapter.particles
        self.laws = {"bank": pg_init.R2Normal(0.0, 1.0)}
        for i, branch in enumerate(adapter.branches):
            name = f"down_{i}"
            self.register_parameter(name, branch.down.weight)
            bound = 1.0 / math.sqrt(branch.down.in_features)
            self.laws[name] = pg_init.Uniform(-bound, bound)


pg_init.register(FreshWeights, lambda weights: weights.laws)


class ResponseCritic(nn.Module):
    """Width-32 conditional critic on the native last-token vector."""

    def __init__(self, width):
        super().__init__()
        self.field = nn.Sequential(
            nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU()
        )
        self.context = nn.Sequential(nn.Linear(width, 32), nn.SiLU())
        self.logits = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, response, condition):
        return self.logits(
            torch.cat((self.field(response), self.context(condition)), dim=1)
        ).flatten()


class _TextMixer(Mixer):
    def __init__(self, transformer):
        super().__init__(transformer)
        self.targets = []
        self.indices = {}

    @contextmanager
    def attaching(self, key):
        """Restore this slot and any new hooks if attachment or validation fails."""
        if key in self.adapters:
            raise ValueError(f"Duplicate adapter {key}")
        handle_count = len(self.handles)
        previous_strength = {key: self.strengths[key]} if key in self.strengths else {}
        try:
            yield
        except BaseException:
            for handle in self.handles[handle_count:]:
                handle.remove()
            del self.handles[handle_count:]
            del self.targets[handle_count:]
            self.indices.pop(key, None)
            self.adapters.pop(key, None)
            self.strengths.pop(key, None)
            self.strengths.update(previous_strength)
            raise

    def add(self, key, adapter):
        with self.attaching(key):
            indices = {name: i for i, name in enumerate(adapter.names)}
            if len(indices) != len(adapter.names) or len(indices) != len(adapter.branches):
                raise ValueError("Expected one branch for each unique native projection")
            for name in indices:
                if name not in self.targets:
                    target = self.transformer.get_submodule(name)
                    self.handles.append(target.register_forward_hook(self._projection_hook(name)))
                    self.targets.append(name)
            self.indices[key] = indices
            self.adapters[key] = adapter
            self.strengths[key] = 0.

    def _projection_hook(self, name):
        def apply(module, args, output):
            delta = None
            for key in sorted(self.adapters):
                scale = self.strengths.get(key, 0.)
                i = self.indices[key].get(name)
                if scale and i is not None:
                    adapter = self.adapters[key]
                    part = adapter.branches[i](args[0], adapter.particles) * scale
                    delta = part if delta is None else delta + part
            return output if delta is None else output + delta.to(output.dtype)
        return apply

    def close(self):
        super().close()
        self.indices.clear()
        self.targets.clear()


class TextModel:
    max_tokens = TRAINING_REPLY_TOKENS
    keep_gpu_during_prompt_writing = False

    def __init__(self, model, tokenizer, tower, identity):
        self.model = model.eval().requires_grad_(False)
        self.tokenizer, self.tower, self.identity = tokenizer, tower, identity
        self.device = next(tower.parameters()).device
        self.mixer = _TextMixer(tower)
        self.profiles = {}
        # Searched serving alpha per loaded adapter; reply strengths are relative to it.
        self.alphas = {}

    @classmethod
    def load(cls, name, snapshot):
        require_formulation()
        torch.backends.cuda.matmul.allow_tf32 = False
        snapshot = Path(snapshot).resolve(strict=True)
        if name == "inkling-2-mini":
            from inkling_vibe import load_model

            return load_model(snapshot)
        if name not in MODELS:
            backend = text_backend(name)
            if backend is None:
                raise ValueError(f"No text Vibe backend is installed for {name}")
            return backend.load(snapshot)

        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        kind, revision = MODELS[name]
        config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
        if config.model_type != kind or snapshot.name != revision:
            raise ValueError(f"Expected the pinned {name} snapshot {revision}")
        options = dict(
            local_files_only=True,
            device_map={"": 0},
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        if name == "glimmer":
            from transformers import (
                BitsAndBytesConfig,
                MuseGlimmerForConditionalGeneration,
            )

            options["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_storage=torch.bfloat16,
            )
            loader = MuseGlimmerForConditionalGeneration
        else:
            loader = AutoModelForCausalLM
        model = loader.from_pretrained(snapshot, **options)
        tower = model.model.language_model if name == "glimmer" else model.model
        if any(p.device.type != "cuda" for p in model.parameters()):
            raise ValueError("Text model must fit entirely on the admitted GPU")
        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        identity = dict(
            model=name,
            revision=revision,
            config_sha256=sha256((snapshot / "config.json").read_bytes()).hexdigest(),
            precision="nf4-bf16" if name == "glimmer" else "bf16",
        )
        return cls(model, tokenizer, tower, identity)

    def encode(self, prompt, cue=""):
        # The Tiny Aya template accepts user content on every supported runtime.
        content = f"{cue}\n\n{prompt}" if cue else prompt
        messages = [dict(role="user", content=content)]
        prefix = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            reasoning_strength="low",
        )
        if self.identity["model"] == "glimmer":
            # Complete the model's ATEM user channel, before generating any answer tokens.
            prefix += " to=user<|message|>"
        ids = self.tokenizer(prefix, add_special_tokens=False, return_tensors="pt")[
            "input_ids"
        ].to(self.device)
        if ids.shape[1] > 2048:
            raise ValueError("Text prompt exceeds the 2048-token input budget")
        return ids

    def response(self, ids):
        hidden = self.tower(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            use_cache=False,
            return_dict=True,
        ).last_hidden_state
        return hidden[:, -1, :].float()

    def next_token_logits(self, hidden):
        """Project a final hidden state exactly as the native causal-LM forward does."""
        head = self.model.lm_head
        logits = head(hidden.to(head.weight.dtype))
        if self.identity["model"] == "inkling-2-mini":
            return self.model.logit_softcap(logits.float())
        if self.identity["model"] == "tiny-aya":
            return (logits * self.model.logit_scale).float()
        config = self.model.config.text_config  # Muse Glimmer
        cap = config.final_logit_softcapping
        return (((logits * config.output_multiplier / cap).tanh()) * cap).float()

    def completion_stop(self, prompt_length):
        """Optional per-call Transformers stopping criterion for a delimited passage."""
        return None

    @torch.no_grad()
    def reply(self, prompt, *, cue="", strengths=None, max_tokens=None, profiles=None):
        ids = self.encode(prompt, cue)
        requested = self.max_tokens if max_tokens is None else max_tokens
        budget = reply_budget(self.model, self.tokenizer, ids.shape[1], requested)
        strengths = {key: effective_dose(strength, self.alphas.get(key, 1.0))
                     for key, strength in (strengths or {}).items()}
        schedules = self.profiles if profiles is None else profiles
        with ExitStack() as stack:
            stack.enter_context(self.mixer.scales(strengths))
            unions = [adapter.particles for key in strengths
                      if (adapter := self.mixer.adapters.get(key)) is not None
                      and getattr(adapter.particles, "has_schedule", False)]
            for clouds in unions:
                stack.callback(clouds.set_position, 0)
            if unions or any(schedules.get(key, "constant") != "constant" for key in strengths):
                position = 0

                def apply_schedule(module, args):
                    nonlocal position
                    for clouds in unions:
                        clouds.set_position(position)
                    for key, strength in strengths.items():
                        self.mixer.strengths[key] = strength * token_gain(
                            schedules.get(key, "constant"), position
                        )
                    position += 1

                handle = self.model.register_forward_pre_hook(apply_schedule)
                stack.callback(handle.remove)
            guard = self.model.register_forward_pre_hook(lambda *_: check_resources())
            stack.callback(guard.remove)
            boundary = self.completion_stop(ids.shape[1])
            stop_options = {"stopping_criteria": [boundary]} if boundary is not None else {}
            options = getattr(self, "completion_options", None)
            if options is not None:
                stop_options.update(options(prompt, cue, ids.shape[1]))
            out = self.model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                do_sample=False,
                max_new_tokens=budget,
                use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id,
                **stop_options,
            )
        suffix = out[0, ids.shape[1] :].tolist()
        reply = dict(
            text=self.tokenizer.decode(suffix, skip_special_tokens=True).strip(),
            tokens=suffix,
        )
        if requested > DEFAULT_REPLY_TOKENS:
            generation_config = getattr(self.model, "generation_config", None)
            eos = getattr(generation_config, "eos_token_id", None)
            eos = eos if isinstance(eos, (list, tuple)) else [eos]
            stopped = len(suffix) < budget or (suffix and suffix[-1] in eos)
            if not stopped and boundary is not None:
                stopped = bool(boundary(out, None).item())
            reply["finish_reason"] = "stop" if stopped else "length"
        return reply

    def new_adapter(self, key, *, formulation=PROFILE):
        adapter = TextAdapter(self.tower, formulation=formulation).to(self.device)
        self.mixer.add(key, adapter)
        return adapter

    def adapter_for_raw(self, key, meta):
        """Attach a native adapter using the verified artifact's saved formulation."""
        return self.new_adapter(key, formulation=meta.get("formulation"))

    def accepts_raw_identity(self, meta):
        return meta.get("identity") == self.identity

    def load_adapter(self, key, path, *, calibrated=True):
        """Attach an export. Reply strengths for ``key`` are then relative to its searched alpha.

        ``calibrated=False`` attaches a fit's RAW for the strength search itself,
        where strengths are raw doses by design.
        """
        with safe_open(path, framework="pt", device="cpu") as file:
            meta = json.loads((file.metadata() or {}).get("text_vibe", "{}"))
        alpha = read_calibration(meta, source=Path(path).name).alpha if calibrated else 1.0
        from .text_merge import UNION_FORMAT, load_union
        if meta.get("format") == UNION_FORMAT:
            adapter, meta = load_union(path, self.identity, self.tower,
                                       accepts_identity=self.accepts_raw_identity)
            self.mixer.add(key, adapter.to(self.device))
            self.profiles[key] = "constant"
            self.alphas[key] = alpha
            return meta
        if (
            not raw_text_format(meta)
            or not raw_weight_policy(meta)
            or not self.accepts_raw_identity(meta)
        ):
            raise ValueError("Incompatible text slider weights or base model")
        schedule = meta.get("schedule", "constant")
        token_gain(schedule, 0)
        state = load_file(path)
        if any(not torch.isfinite(t.to(self.device)).all() for t in state.values()):
            raise ValueError("Text slider contains nonfinite weights")

        # Product-specific factories attach their adapter to the mixer. A rejected
        # target list or tensor shape must leave the slot available for a retry.
        with self.mixer.attaching(key):
            adapter = self.adapter_for_raw(key, meta)
            if meta.get("targets") != adapter.names:
                raise ValueError("Text slider attention targets differ")
            adapter.load_state_dict(state, strict=True)
        self.profiles[key] = schedule
        self.alphas[key] = alpha
        return meta


class TextResponse:
    def __init__(self, host, network):
        self.host, self.network = host, network

    def metadata(self):
        return dict(
            base=self.host.identity,
            targets=self.network.names,
            response="last-hidden/shared-token-history",
        )

    def generated(self, prepared):
        return self.host.response(prepared.row.neutral.to(self.host.device))


def _histories(pair, *, full, openings):
    tokens = pair["neutral"]["tokens"]
    early = tokens[:-1] if full else tokens
    if full and openings:
        # Observe each of the first nine teacher decisions. A shared first
        # word need not imply a shared second word. Never include a stop ID.
        if any(pair[side].get("finish_reason") != "stop" or not pair[side]["tokens"]
               for side in ("neutral", "positive")):
            raise ValueError("Teacher opening histories require two complete replies")
        teacher = pair["positive"]["tokens"][:-1]
        histories = [tuple(teacher[:length]) for length in range(9)]
        histories.extend((tuple(early[:4]), tuple(teacher), tuple(early)))
    else:
        histories = [tuple(early[:length]) for length in (0, 4, 12)]
        if full:
            other = pair["positive"]["tokens"]
            shorter, longer = sorted((tokens, other), key=len)
            # Observe where the shorter answer ends and follow the longer
            # trajectory into its middle and just before its end token.
            histories.extend((
                tuple(shorter[:-1]), tuple(longer[:len(longer) // 2]), tuple(longer[:-1]),
            ))
    return tuple(dict.fromkeys(histories))


def freeze_rows(host, pairs):
    rows = []
    full = full_replies(host)
    openings = getattr(host, "observe_teacher_openings", False) is True
    with torch.no_grad(), host.mixer.scales({}):
        for pair in pairs:
            check_resources()
            neutral = host.encode(pair["prompt"])
            positive = host.encode(pair["prompt"], pair["cue"])
            # Both conditions see exactly the same continuation tokens at each observation.
            for history in _histories(pair, full=full, openings=openings):
                suffix = neutral.new_tensor([history])
                n, p = [
                    torch.cat((prefix, suffix), dim=1) for prefix in (neutral, positive)
                ]
                row = ResponseRow(
                    neutral=n.cpu(),
                    positive=p.cpu(),
                    negative=None,
                    latent=suffix.cpu(),
                )
                rows.append(
                    PreparedResponse(
                        row, host.response(p).cpu(), host.response(n).cpu()
                    )
                )
    return rows


class TeacherProbe:
    """Compare RAW strength one to the cued teacher at fixed, matched continuation positions."""

    @torch.no_grad()
    def __init__(self, host, rows):
        self.host = host
        self.rows = rows if len(rows) <= 8 else [rows[i * (len(rows) - 1) // 7] for i in range(8)]
        self.hidden = torch.cat([r.target for r in self.rows]).to(host.device)
        self.logits = host.next_token_logits(self.hidden).float()
        self.log_probs = self.logits.log_softmax(dim=-1)

    @torch.no_grad()
    def measure(self, *, baseline=False):
        if baseline:
            hidden = torch.cat([r.neutral for r in self.rows]).to(self.host.device)
        else:
            measured = []
            for row in self.rows:
                check_resources()
                measured.append(self.host.response(row.row.neutral.to(self.host.device)))
            hidden = torch.cat(measured)
        logits = self.host.next_token_logits(hidden).float()
        kl = torch.nn.functional.kl_div(
            logits.log_softmax(dim=-1), self.log_probs, reduction="batchmean", log_target=True
        )
        return dict(
            teacher_probe_rows=len(self.rows),
            teacher_hidden_mse=(hidden - self.hidden).float().square().mean().item(),
            teacher_logit_mse=(logits - self.logits).square().mean().item(),
            kl_to_teacher=kl.clamp_min(0).item(),
            teacher_top1_pct=100 * (logits.argmax(-1) == self.logits.argmax(-1)).float().mean().item(),
        )


def _teacher_group(index, prepared):
    """All offsets of one matched token history must stay in one fold."""
    row = prepared.row
    history = 0 if row.latent is None else row.latent.shape[-1]
    prefix = row.neutral.shape[-1] - history
    if prefix <= 0:
        raise ValueError("Missing neutral prefix in frozen text teacher")
    return digest(row.neutral[..., :prefix].tolist())


def fit(
    host,
    rows,
    destination,
    *,
    steps=None,
    horizon=None,
    seed=None,
    generator_lr=None,
    critic_lr=None,
    ema_decay=None,
    progress=lambda *_: None,
    check_output=None,
    formulation=PROFILE,
):
    """Fit with stock ParticleGAN, batch two and product training rates."""
    from particle_sliders.export_v2 import EXPORT_V2, export_weights

    if formulation not in (None, *PROFILES):
        raise ValueError("Unknown text training formulation")
    installed = require_formulation(fresh=formulation is not None)
    if formulation is None and installed != PG_VERSION:
        raise RuntimeError(f"Legacy text fitting requires its original ParticleGAN {PG_VERSION} runtime")
    require_no_weight_ema(ema_decay)
    recipe = text_recipe(host.identity["model"])
    steps = recipe.steps if steps is None else steps
    horizon = recipe.horizon if horizon is None else horizon
    seed = recipe.seed if seed is None else seed
    g_lr = recipe.generator_lr if generator_lr is None else generator_lr
    critic_lr = recipe.critic_lr if critic_lr is None else critic_lr
    if (
        not math.isfinite(g_lr)
        or g_lr <= 0
        or not math.isfinite(critic_lr)
        or critic_lr <= 0
    ):
        raise ValueError("Learning rates must be finite and positive")
    if not 1 <= steps <= horizon:
        raise ValueError("The update budget must fit the optimizer schedule")
    torch.manual_seed(seed)
    adapter = host.new_adapter("training", formulation=formulation)
    neutral = torch.cat([row.neutral for row in rows])
    initialization = None
    if formulation is not None:
        branch_type, critic_type = ((SharedNetBranch, JointComparatorCritic) if formulation == PROFILE
                                    else (Cycle28Branch, PairedFormCritic))
        if (getattr(adapter, "formulation", None) != formulation or tuple(adapter.particles.shape) != (256, 4)
                or not adapter.branches or not all(isinstance(b, branch_type) for b in adapter.branches)):
            raise ValueError(f"Expected native {formulation} projections and one shared 256x4 cloud")
        # Each frozen continuation offset is one native B×C response.
        conditions = pair_condition(torch.cat([row.target for row in rows]), neutral)
        critic = critic_type(neutral.shape[1]).to(host.device)
        initialization = PROFILES[formulation].initialize_fresh(
            adapter, critic, particles=adapter.particles, seed=seed,
            cohort_id="text-vibe", source_identity=host.identity)
        if formulation == PROFILE:
            from particle_sliders.joint2_game import Joint2Game as game_type
        else:
            from particle_sliders.anima_v2_game import AnimaV2Game as game_type
    else:
        pg_init.deterministic_orthogonal_(FreshWeights(adapter), seed=seed, strict=True)
        if any(torch.count_nonzero(b.up.weight) for b in adapter.branches):
            raise RuntimeError("Fresh text adapter must start at zero output")
        conditions = neutral
        critic = ResponseCritic(neutral.shape[1]).to(host.device)
        game_type = ConditionalParticleGAN
    prepare_prefixes = getattr(host, "prepare_training_prefixes", None)
    if prepare_prefixes is not None:
        prepare_prefixes(rows)
    bank_lr = 0.03
    game = game_type(
        TextResponse(host, adapter),
        rows,
        critic,
        conditions=conditions,
        particles=adapter.particles,
        preset=DEFAULT_PRESET,
        batch_size=2,
        total_steps=horizon,
        seed=seed,
        response_domain="continuous_vector",
        penalty_input_domain="continuous",
        optimizer_dense_profile="recipe",
        recipe_overrides=dict(
            lr=g_lr,
            d_lr_mult=critic_lr / g_lr,
            prior_lr_mult=bank_lr / g_lr,
        ),
    )
    if (
        game.recipe.effective_critic_formulation != DEFAULT_PRESET
        or game.recipe.reg_every != 1
        or game.recipe.ema_decay != 0.0
    ):
        raise RuntimeError("Expected the stock ParticleGAN formulation and live weights")

    def save_raw(path, proof):
        meta = dict(
            format=PROFILE_FORMATS.get(formulation, FORMAT),
            identity=host.identity,
            targets=adapter.names,
            weights="raw",
            ema_decay=None,
            particlegan=installed,
            preset=DEFAULT_PRESET,
            updates=game.completed_steps,
            schedule_horizon=horizon,
            seed=seed,
            rates=dict(g=g_lr, d=critic_lr, particle=bank_lr),
        )
        if formulation is not None:
            signature = game.signature
            provenance = {key: signature[key] for key in (
                "pg_version", "pg_source_profile", "pg_release_wheel_sha256", "pg_source_commit",
                "pg_sources_sha256", "rows_sha256", "conditions_sha256",
            )}
            meta.update(formulation=formulation, geometry=geometry(formulation), initialization=initialization,
                        engine=provenance)
        if proof is not None:
            meta.update(export_policy=EXPORT_V2)
        temp = path.with_suffix(".partial")
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in adapter.state_dict().items()},
            temp,
            metadata={"text_vibe": json.dumps(meta)},
        )
        temp.replace(path)
        if proof is not None:
            weight_export.bind(path, proof)
        return meta

    with ExitStack() as stack:
        host.tower.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        stack.callback(host.tower.gradient_checkpointing_disable)
        for block in host.tower.layers:
            # Enable the HF checkpoint wrapper without changing frozen submodule/dropout modes.
            stack.callback(setattr, block, "training", block.training)
            block.training = True
        stack.enter_context(host.mixer.scales({"training": 1.0}))
        path = Path(destination)
        metrics = stack.enter_context(path.with_name("metrics.jsonl").open("w", encoding="utf-8"))
        probe = TeacherProbe(host, rows)
        print(json.dumps(dict(step=0, **probe.measure(baseline=True)), allow_nan=False), file=metrics, flush=True)
        for step in range(1, steps + 1):
            check_resources()
            started = perf_counter()
            row = game.step()
            seconds = perf_counter() - started
            if seconds > 0:
                row.update(seconds=seconds, steps_per_second=1 / seconds)
            checkpoint_due = step % max(1, steps // 4) == 0 or step == steps
            with ExitStack() as inference:
                # Fit on the original matched histories with gradient checkpointing
                # still enabled. Only the final endpoint enters strength selection.
                proof = None
                if step == steps:
                    proof = inference.enter_context(export_weights(game, groups=_teacher_group))
                if step == 1 or step % 16 == 0 or checkpoint_due:
                    for block in host.tower.layers:
                        inference.callback(setattr, block, "training", block.training)
                        block.training = False
                    row.update(probe.measure())
                print(json.dumps(row, allow_nan=False), file=metrics, flush=True)
                progress(step, steps)
                if checkpoint_due:
                    checkpoint = path if step == steps else path.with_name(f"raw-{step}.safetensors")
                    meta = save_raw(checkpoint, proof)
                    if check_output is not None:
                        check_output(step)
    if game.completed_steps != steps:
        raise RuntimeError("Optimizer update count differs from the budget")
    return meta
