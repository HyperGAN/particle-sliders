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
from particle_sliders.routed_mixer import Branch, Mixer
from particle_sliders.weight_policy import require_no_weight_ema
from particle_sliders.backends import PreparedResponse, ResponseRow
from particle_sliders.engine import ConditionalParticleGAN, PG_VERSION
from particlegan import DEFAULT_RECIPE, init as pg_init

from .text_backend import TextRecipe, text_backend
from .text_device import check_resources

MODELS = {
    "glimmer": ("muse_glimmer", "a4e59da52a7bc87ae7251dd5545c0dd437c44b68"),
    "tiny-aya": ("cohere2", "af89d219b53ed9b13b8a4645f9c8028973510324"),
}
FORMAT = "text-vibe-routed-v2"
LEGACY_FORMAT = "text-vibe-routed-empf-v1"
LEGACY_PG_VERSION = "0.12.0"
DEFAULT_REPLY_TOKENS = 96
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


def require_formulation():
    if (
        version("particlegan") != PG_VERSION
        or version("particle-sliders-core") != "0.16.0"
    ):
        raise RuntimeError(
            f"Text vibes require ParticleGAN {PG_VERSION} and particle-sliders-core 0.16.0"
        )


def raw_weight_policy(meta):
    return (
        meta.get("particlegan") in (LEGACY_PG_VERSION, PG_VERSION)
        and meta.get("weights") == "raw"
        and meta.get("ema_decay", False) is None
    )


def raw_text_format(meta):
    return (meta.get("particlegan"), meta.get("format")) in (
        (LEGACY_PG_VERSION, LEGACY_FORMAT),
        (PG_VERSION, FORMAT),
    )


def token_gain(schedule, position):
    if schedule == "constant":
        return 1.0
    if schedule not in ("early", "late"):
        raise ValueError("Unknown text strength schedule")
    early = 1.5 if position < 4 else 0.5 if position < 8 else 1.0
    return early if schedule == "early" else 2.0 - early


class TextAdapter(nn.Module):
    def __init__(self, tower):
        super().__init__()
        self.names = [
            f"layers.{i}.self_attn.{name}"
            for i in range(len(tower.layers))
            for name in PROJECTIONS
        ]
        self.particles = nn.Parameter(torch.randn(128, 4))
        self.branches = nn.ModuleList()
        for name in self.names:
            module = tower.get_submodule(name)
            self.branches.append(Branch(module.in_features, module.out_features))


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
            self.adapters.pop(key, None)
            self.strengths.pop(key, None)
            self.strengths.update(previous_strength)
            raise

    def add(self, key, adapter):
        # Roll back the slot if the mixer fails while installing its hooks.
        with self.attaching(key):
            super().add(key, adapter)


class TextModel:
    keep_gpu_during_prompt_writing = False

    def __init__(self, model, tokenizer, tower, identity):
        self.model = model.eval().requires_grad_(False)
        self.tokenizer, self.tower, self.identity = tokenizer, tower, identity
        self.device = next(tower.parameters()).device
        self.mixer = _TextMixer(tower)
        self.profiles = {}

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

    @torch.no_grad()
    def reply(self, prompt, *, cue="", strengths=None, max_tokens=DEFAULT_REPLY_TOKENS, profiles=None):
        ids = self.encode(prompt, cue)
        strengths = strengths or {}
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
            out = self.model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                do_sample=False,
                max_new_tokens=max_tokens,
                use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        suffix = out[0, ids.shape[1] :].tolist()
        return dict(
            text=self.tokenizer.decode(suffix, skip_special_tokens=True).strip(),
            tokens=suffix,
        )

    def new_adapter(self, key):
        adapter = TextAdapter(self.tower).to(self.device)
        self.mixer.add(key, adapter)
        return adapter

    def accepts_raw_identity(self, meta):
        return meta.get("identity") == self.identity

    def load_adapter(self, key, path):
        with safe_open(path, framework="pt", device="cpu") as file:
            meta = json.loads((file.metadata() or {}).get("text_vibe", "{}"))
        from .text_merge import UNION_FORMAT, load_union
        if meta.get("format") == UNION_FORMAT:
            adapter, meta = load_union(path, self.identity, self.tower,
                                       accepts_identity=self.accepts_raw_identity)
            self.mixer.add(key, adapter.to(self.device))
            self.profiles[key] = "constant"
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
            adapter = self.new_adapter(key)
            if meta.get("targets") != adapter.names:
                raise ValueError("Text slider attention targets differ")
            adapter.load_state_dict(state, strict=True)
        self.profiles[key] = schedule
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


def freeze_rows(host, pairs):
    rows = []
    with torch.no_grad(), host.mixer.scales({}):
        for pair in pairs:
            check_resources()
            neutral = host.encode(pair["prompt"])
            positive = host.encode(pair["prompt"], pair["cue"])
            # Both conditions see exactly the same continuation tokens at each observation.
            tokens = pair["neutral"]["tokens"]
            for length in sorted({0, min(4, len(tokens)), min(12, len(tokens))}):
                suffix = neutral.new_tensor([tokens[:length]])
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
):
    """Fit with stock ParticleGAN, batch two and product training rates."""
    require_formulation()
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
    adapter = host.new_adapter("training")
    pg_init.deterministic_orthogonal_(FreshWeights(adapter), seed=seed, strict=True)
    if any(torch.count_nonzero(b.up.weight) for b in adapter.branches):
        raise RuntimeError("Fresh text adapter must start at zero output")
    prepare_prefixes = getattr(host, "prepare_training_prefixes", None)
    if prepare_prefixes is not None:
        prepare_prefixes(rows)
    conditions = torch.cat([row.neutral for row in rows])
    critic = ResponseCritic(conditions.shape[1]).to(host.device)
    bank_lr = 0.03
    game = ConditionalParticleGAN(
        TextResponse(host, adapter),
        rows,
        critic,
        conditions=conditions,
        particles=adapter.particles,
        preset=DEFAULT_RECIPE,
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
        game.recipe.effective_critic_formulation != DEFAULT_RECIPE
        or game.recipe.reg_every != 1
        or game.recipe.ema_decay != 0.0
    ):
        raise RuntimeError("Expected the stock ParticleGAN formulation and live weights")

    def save_raw(path):
        meta = dict(
            format=FORMAT,
            identity=host.identity,
            targets=adapter.names,
            weights="raw",
            ema_decay=None,
            particlegan=PG_VERSION,
            preset=DEFAULT_RECIPE,
            updates=game.completed_steps,
            schedule_horizon=horizon,
            seed=seed,
            rates=dict(g=g_lr, d=critic_lr, particle=bank_lr),
        )
        temp = path.with_suffix(".partial")
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in adapter.state_dict().items()},
            temp,
            metadata={"text_vibe": json.dumps(meta)},
        )
        temp.replace(path)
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
                if step == 1 or step % 16 == 0 or checkpoint_due:
                    for block in host.tower.layers:
                        inference.callback(setattr, block, "training", block.training)
                        block.training = False
                    row.update(probe.measure())
                print(json.dumps(row, allow_nan=False), file=metrics, flush=True)
                progress(step, steps)
                if checkpoint_due:
                    checkpoint = path if step == steps else path.with_name(f"raw-{step}.safetensors")
                    meta = save_raw(checkpoint)
                    if check_output is not None:
                        check_output(step)
    if game.completed_steps != steps:
        raise RuntimeError("Optimizer update count differs from the budget")
    return meta
