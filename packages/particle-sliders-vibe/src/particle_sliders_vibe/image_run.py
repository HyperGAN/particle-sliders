"""Content-bound native renders for phrase-defined image training."""
import os
from pathlib import Path
from uuid import uuid4

from . import digest, file_digest, read_json, write_json
from .image_budget import bind_review_budget
from .scene_grid import DEFAULT_SCENE_SEED, author_grid, writer_settings
from .teacher_review import POLICY


def pin(path):
    path = Path(path).resolve()
    return dict(path=str(path), bytes=path.stat().st_size, sha256=file_digest(path))


class ImageRun:
    def __init__(self, directory, host, phrase, provider=None, *, scene_seed=None,
                 review_teachers=None, finish_review_early=False):
        if type(finish_review_early) is not bool:
            raise ValueError("finish_review_early must be a boolean")
        self.finish_review_early = finish_review_early
        if review_teachers is not None and type(review_teachers) is not bool:
            raise ValueError("review_teachers must be a boolean")
        if scene_seed is not None and (type(scene_seed) is not int or not 0 <= scene_seed < 2**53):
            raise ValueError("scene_seed must be an integer between 0 and 2**53 - 1")
        self.root = Path(directory).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.host = host
        self.vibe = phrase.strip()
        if not self.vibe:
            raise ValueError("a visual effect phrase is required")
        self.provider = provider
        path = self.root / "spec.json"
        if path.is_file() and read_json(path).get("version") == "character-vibe-v1":
            # The previous scorer, foreground targets and calibration are incompatible.
            # Preserve all old outputs if a caller resumes an old directory.
            old = read_json(path)
            if (old["grid"]["vibe"] != self.vibe or old["model"] != host.runtime.identity
                    or old["profile"] != host.profile):
                raise ValueError("Run belongs to another phrase, model or sampler")
            self.root = self.root / "scene-v2"
            self.root.mkdir(exist_ok=True)
            path = self.root / "spec.json"
        journal = self.root / "teacher-review.json"
        if finish_review_early and not journal.is_file():
            raise ValueError("--finish-review-early requires a paused teacher review")
        if journal.exists() and not path.is_file():
            raise ValueError("Missing image run spec for teacher review")
        writer = writer_settings(provider)
        binding = dict(version="scene-vibe-v2", model=host.runtime.identity, profile=host.profile,
                       phrase=self.vibe, writer=writer, judge=digest(getattr(provider, "config", None)))
        if path.exists():
            self.identity = read_json(path)
            policy = self.identity.get("teacher_review")
            if policy not in (None, POLICY) or (
                    review_teachers is not None and review_teachers != (policy == POLICY)):
                raise ValueError("Image teacher review policy changed. Start a new run directory.")
            if scene_seed is not None and self.identity.get("scene_seed", DEFAULT_SCENE_SEED) != scene_seed:
                raise ValueError("Image run belongs to another scene seed")
            if any(self.identity.get(k) != v for k, v in binding.items()):
                raise ValueError("Image run belongs to another phrase, sampler or provider")
            self.grid = self.identity["grid"]
            if digest(self.grid) != self.identity["grid_sha256"]:
                raise ValueError("Saved image grid changed")
            bind_review_budget(self.root, provider, policy, self.identity)
        else:
            if review_teachers:
                binding["teacher_review"] = POLICY
            if scene_seed is not None:
                binding["scene_seed"] = scene_seed
            bind_review_budget(self.root, provider, review_teachers, binding, fresh=True)
            self.grid = author_grid(self.root, self.vibe, writer, provider,
                                    seed=binding.get("scene_seed", DEFAULT_SCENE_SEED))
            self.identity = dict(binding, grid=self.grid, grid_sha256=digest(self.grid))
            write_json(path, self.identity)

    def image_request(self, prompt, seed, *, raw=None, strength=0., step_gains=None):
        request = dict(model=self.host.runtime.identity, profile=self.host.profile, prompt=prompt,
                       seed=seed, raw=raw, strength=strength)
        if step_gains is not None:
            request["step_gains"] = list(step_gains)
        return request

    def verify_render(self, ref, request):
        path = self.root / "images" / (digest(request) + ".png")
        receipt = path.with_suffix(".json")
        if (not receipt.is_file() or not path.is_file()
                or read_json(receipt) != dict(request=request, image=ref) or pin(path) != ref):
            raise ValueError("saved native image differs from its request or render receipt")

    def image(self, prompt, seed, *, raw=None, strength=0., step_gains=None):
        cfg = self.image_request(prompt, seed, raw=raw, strength=strength, step_gains=step_gains)
        path = self.root / "images" / (digest(cfg) + ".png")
        receipt = path.with_suffix(".json")
        if receipt.exists():
            saved = read_json(receipt)
            if saved["request"] != cfg or pin(path) != saved["image"]:
                raise ValueError("cached native image differs from its receipt")
            return saved["image"]
        path.parent.mkdir(exist_ok=True)
        image = self.host.render(prompt, seed, strength, **({"gains": step_gains} if step_gains is not None else {}))
        temporary = path.with_suffix(f".{uuid4().hex}.pending")
        image.save(temporary, format="PNG")
        os.replace(temporary, path)
        result = pin(path)
        write_json(receipt, dict(request=cfg, image=result))
        return result

    def prepare_scenes(self, scenes):
        prepare = getattr(self.host, "prepare_prompts", None)
        if prepare is not None:
            prompts = [scene["neutral"] for scene in scenes]
            prompts.extend(t[key] for scene in scenes for t in scene["treatments"] for key in ("positive", "explicit"))
            prepare(prompts)

    def candidates(self, scene, attempt):
        self.prepare_scenes([scene])
        seed = scene["seed"] + 104729 * attempt
        return dict(scene=scene["id"], seed=seed, attempt=attempt,
                    neutral=self.image(scene["neutral"], seed),
                    options=[dict(t, image=self.image(t["positive"], seed)) for t in scene["treatments"]])
