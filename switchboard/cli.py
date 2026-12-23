# Copyright (C) 2026 IronBench Software, LLC
# SPDX-License-Identifier: AGPL-3.0-only
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, version 3 of the License.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.

"""CLI entrypoint for the Cognitive Switchboard."""
from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from .config import SwitchboardConfig
from .daemon import serve_forever
from .encoders import download_onnx_assets
from .engine import CognitiveSwitchboard


def _load_config(config_path: Optional[str]) -> SwitchboardConfig:
    if config_path:
        return SwitchboardConfig.from_yaml(config_path)
    return SwitchboardConfig()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="switchboard",
        description="The Cognitive Switchboard — Three-Layer Local AI Router",
    )
    parser.add_argument("-c", "--config", help="Path to switchboard YAML config")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_route = sub.add_parser("route", help="Route a single query and print constrained JSON")
    p_route.add_argument("query", help="Raw user query")
    p_route.add_argument("--prefer-cloud", action="store_true")
    p_route.add_argument("--air-gap", action="store_true")

    p_graph = sub.add_parser("inspect-graph", help="Inspect Layer 2 graph stats or a term")
    p_graph.add_argument("--term", help="Specific term/alias to inspect")

    p_dl = sub.add_parser("download-models", help="Download pre-quantized ONNX INT8 CPU models")
    p_dl.add_argument("--no-cross-encoder", action="store_true")

    p_cache = sub.add_parser("cache", help="Manage the Verified Few-Shot Cache")
    p_cache.add_argument("action", choices=["list", "approve", "delete", "clear"])
    p_cache.add_argument("--query", default="")
    p_cache.add_argument("--obsidian", nargs="*", default=[])
    p_cache.add_argument("--vectordb", nargs="*", default=[])
    p_cache.add_argument("--store", default="obsidian")
    p_cache.add_argument("--id", dest="entry_id", default="")

    p_serve = sub.add_parser("serve", help="Run the local HTTP daemon")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)

    args = parser.parse_args(argv)
    cfg = _load_config(args.config)

    if args.cmd == "download-models":
        m, t = download_onnx_assets(
            cfg.layer3.encoder_repo, cfg.layer3.encoder_onnx_file, cfg.model_cache_dir
        )
        print(f"Downloaded bi-encoder ONNX INT8: {m} (tokenizer: {t})")
        if not args.no_cross_encoder:
            cm, ct = download_onnx_assets(
                cfg.layer3.cross_encoder_repo,
                cfg.layer3.cross_encoder_onnx_file,
                cfg.model_cache_dir,
            )
            print(f"Downloaded cross-encoder ONNX INT8: {cm} (tokenizer: {ct})")
        return 0

    sb = CognitiveSwitchboard(cfg)

    if args.cmd == "route":
        if args.air_gap:
            sb.set_air_gap(True)
        decision = sb.route(args.query, prefer_cloud=args.prefer_cloud)
        print(decision.to_json(indent=2))
        return 0

    if args.cmd == "inspect-graph":
        if args.term:
            print(json.dumps(sb.layer2.inspect_node(args.term), indent=2))
        else:
            print(json.dumps(sb.layer2.stats(), indent=2))
        return 0

    if args.cmd == "cache":
        if args.action == "list":
            print(
                json.dumps(
                    [e.to_dict() for e in sb.layer3.few_shot_cache.list_entries()],
                    indent=2,
                )
            )
        elif args.action == "approve":
            entry = sb.layer3.approve_few_shot(
                query=args.query,
                obsidian_paths=args.obsidian,
                vectordb_collections=args.vectordb,
                store=args.store,
            )
            print(json.dumps(entry.to_dict() if entry else {"rejected": True}, indent=2))
        elif args.action == "delete":
            ok = sb.layer3.few_shot_cache.delete(args.entry_id)
            print(json.dumps({"deleted": ok}))
        elif args.action == "clear":
            sb.layer3.few_shot_cache.clear()
            print(json.dumps({"cleared": True}))
        return 0

    if args.cmd == "serve":
        serve_forever(sb, host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
