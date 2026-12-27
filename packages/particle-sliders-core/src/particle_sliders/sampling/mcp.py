"""Minimal stdio MCP server (JSON-RPC 2.0, newline-delimited) over a Hub.

Tools: ``list_samplers``, ``describe_sampler``, ``list_sliders``, ``sample``,
``merge_sliders``, ``unload``. Register it in any MCP client as::

    {"command": "particle-slider-sampler", "args": ["mcp"]}
"""

from __future__ import annotations

import json
import sys

from .contract import RequestError

PROTOCOL = "2025-06-18"
SLIDERS = {"type": "array", "items": {"type": ["string", "object"]},
           "description": "Slider refs: 'sl_…:0.8', a local path, 'sha256:…', or {ref, strength}."}

TOOLS = [
    {"name": "list_samplers", "description": "Installed slider samplers and what each model accepts.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "describe_sampler", "description": "Options, outputs and merge modes for one model.",
     "inputSchema": {"type": "object", "properties": {"model": {"type": "string"}}, "required": ["model"]}},
    {"name": "list_sliders", "description": "Sliders on sliders.ntcai.xyz you can use, optionally for one model.",
     "inputSchema": {"type": "object", "properties": {"model": {"type": "string"}}}},
    {"name": "sample", "description": "Render with zero or more sliders. Strength 1.0 is each slider's searched best.",
     "inputSchema": {"type": "object", "required": ["model", "prompt"], "properties": {
         "model": {"type": "string"}, "prompt": {"type": "string"}, "seed": {"type": "integer"},
         "negative_prompt": {"type": "string"}, "sliders": SLIDERS, "options": {"type": "object"}}}},
    {"name": "merge_sliders", "description": "Merge sliders into one exact union file (or the model's native merge).",
     "inputSchema": {"type": "object", "required": ["model", "sliders"], "properties": {
         "model": {"type": "string"}, "sliders": SLIDERS,
         "mode": {"type": "string", "enum": ["exact", "native"], "description": "default: the model's first merge mode"}}}},
    {"name": "unload", "description": "Free GPU memory held by a model (or all).",
     "inputSchema": {"type": "object", "properties": {"model": {"type": "string"}}}},
]


def _call(hub, name, args):
    if name == "list_samplers":
        return {"samplers": hub.describe()}
    if name == "describe_sampler":
        return hub.describe(args["model"])
    if name == "list_sliders":
        from .catalog import Client
        return {"sliders": (hub.client or Client.from_environment()).catalog(args.get("model"))}
    if name == "sample":
        return hub.sample({"schema": "particle-slider-sample-v1", **args})
    if name == "merge_sliders":
        return hub.merge(args["model"], args["sliders"], mode=args.get("mode"))
    if name == "unload":
        return hub.unload(args.get("model"))
    raise RequestError(f"unknown tool {name}")


def handle(hub, message):
    method, mid = message.get("method"), message.get("id")
    if method == "initialize":
        result = {"protocolVersion": PROTOCOL, "capabilities": {"tools": {}},
                  "serverInfo": {"name": "particle-slider-sampler", "version": "1"}}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        params = message.get("params") or {}
        try:
            value = _call(hub, params.get("name"), params.get("arguments") or {})
            result = {"content": [{"type": "text", "text": json.dumps(value, indent=2)}],
                      "structuredContent": value if isinstance(value, dict) else {"result": value}}
        except (RequestError, KeyError, FileExistsError) as exc:
            result = {"content": [{"type": "text", "text": f"error: {exc}"}], "isError": True}
    elif method == "ping":
        result = {}
    elif mid is None:  # notification (e.g. notifications/initialized)
        return None
    else:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"unknown method {method}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def serve(hub, stdin=sys.stdin, stdout=sys.stdout):
    for line in stdin:
        if not line.strip():
            continue
        try:
            reply = handle(hub, json.loads(line))
        except json.JSONDecodeError:
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
        if reply is not None:
            stdout.write(json.dumps(reply) + "\n")
            stdout.flush()
