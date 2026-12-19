"""``particle-slider-sampler``: one agent-friendly CLI for every slider model.

Every command prints JSON on stdout (errors as ``{"error": ...}`` with exit 2)::

    particle-slider-sampler list
    particle-slider-sampler describe anima-2b
    particle-slider-sampler catalog --model anima-2b
    particle-slider-sampler sample anima-2b --prompt "a fox" --seed 7 \\
        --slider sl_0123…:0.8 --slider ./smile.safetensors:-0.5 --option steps=8
    particle-slider-sampler sample --json request.json        # or --json - for stdin
    particle-slider-sampler merge anima-2b sl_aaa…:1 sl_bbb…:0.5 --output smile-fox.safetensors
    particle-slider-sampler serve --port 8919 [--model anima-2b]
    particle-slider-sampler mcp [--model anima-2b]
"""

from __future__ import annotations

import argparse
import json
import sys

from .contract import SAMPLE_SCHEMA, RequestError


def _option(text):
    key, sep, value = text.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError("options look like key=value")
    try:
        return key, json.loads(value)
    except json.JSONDecodeError:
        return key, value


def parser():
    p = argparse.ArgumentParser(prog="particle-slider-sampler", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-dir", help="where renders and merges go (PARTICLE_SLIDERS_OUTPUT)")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="installed samplers")
    d = sub.add_parser("describe", help="one sampler's options and outputs")
    d.add_argument("model")
    c = sub.add_parser("catalog", help="sliders on the platform for this token")
    c.add_argument("--model")
    s = sub.add_parser("sample", help="render with sliders")
    s.add_argument("model", nargs="?")
    s.add_argument("--json", dest="request", help="a particle-slider-sample-v1 file, or - for stdin")
    s.add_argument("--prompt")
    s.add_argument("--negative-prompt")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--slider", action="append", default=[], help="ref[:strength], repeatable")
    s.add_argument("--option", action="append", default=[], type=_option, help="key=value, repeatable")
    s.add_argument("--output")
    m = sub.add_parser("merge", help="merge sliders into one file")
    m.add_argument("model")
    m.add_argument("sliders", nargs="+", help="ref[:strength]")
    m.add_argument("--mode", choices=("exact", "native"), help="default: the model's first merge mode")
    m.add_argument("--output")
    for name in ("serve", "mcp"):
        sp = sub.add_parser(name, help="HTTP server" if name == "serve" else "stdio MCP server")
        sp.add_argument("--model", action="append", help="restrict to these models")
        if name == "serve":
            sp.add_argument("--host", default="127.0.0.1")
            sp.add_argument("--port", type=int, default=8919)
    return p


def _request(args):
    if args.request:
        raw = sys.stdin.read() if args.request == "-" else open(args.request, encoding="utf-8").read()
        return json.loads(raw)
    if not args.model or args.prompt is None:
        raise RequestError("sample needs MODEL and --prompt, or --json")
    return {"schema": SAMPLE_SCHEMA, "model": args.model, "prompt": args.prompt, "seed": args.seed,
            "negative_prompt": args.negative_prompt, "sliders": args.slider,
            "options": dict(args.option), "output": args.output}


def run(args):
    from .hub import Hub

    hub = Hub(getattr(args, "model", None) if args.command in ("serve", "mcp") else None,
              output_dir=args.output_dir)
    if args.command == "list":
        return {"samplers": hub.describe()}
    if args.command == "describe":
        return hub.describe(args.model)
    if args.command == "catalog":
        from .catalog import Client
        return {"sliders": Client.from_environment().catalog(args.model)}
    if args.command == "sample":
        return hub.sample(_request(args))
    if args.command == "merge":
        return hub.merge(args.model, args.sliders, mode=args.mode, output=args.output)
    if args.command == "serve":
        from .http import serve
        print(json.dumps({"listening": f"http://{args.host}:{args.port}", "models": hub.available()}), flush=True)
        serve(hub, args.host, args.port)
        return None
    if args.command == "mcp":
        from .mcp import serve
        serve(hub)
        return None
    raise RequestError(f"unknown command {args.command}")


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = run(args)
    except (RequestError, FileExistsError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(json.dumps({"error": str(exc)}))
        return 2
    if result is not None:
        print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
