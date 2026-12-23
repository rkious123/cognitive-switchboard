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

"""Lightweight zero-dependency local HTTP daemon for the Cognitive Switchboard.

Keeps the in-RAM Layer 2 graph and CPU ONNX INT8 Layer 3 encoder hot across
multiple local clients (RALF CLI, voice assistant, Obsidian plugins, scripts).
Binds strictly to 127.0.0.1 by default.
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any, Dict, Tuple

from .engine import CognitiveSwitchboard
from .layer1_guardrails import RuntimeBudgetState


def create_server(
    switchboard: CognitiveSwitchboard,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    class SwitchboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # Keep stdout clean; telemetry handles structured logging

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "air_gap": switchboard.layer1.global_air_gap,
                        "encoder": switchboard.layer3.bi_encoder.backend_name,
                        "graph": switchboard.layer2.stats(),
                        "few_shot_entries": len(switchboard.layer3.few_shot_cache),
                    },
                )
            elif self.path == "/cache":
                entries = [e.to_dict() for e in switchboard.layer3.few_shot_cache.list_entries()]
                self._send_json(200, {"entries": entries})
            elif self.path == "/graph/stats":
                self._send_json(200, switchboard.layer2.stats())
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(400, {"error": f"invalid_json:{exc}"})
                return

            if self.path == "/route":
                query = str(body.get("query") or "")
                budget = RuntimeBudgetState(
                    session_spend_usd=float(body.get("session_spend_usd", 0.0)),
                    turn_spend_usd=float(body.get("turn_spend_usd", 0.0)),
                    queue_depth=int(body.get("queue_depth", 0)),
                )
                decision = switchboard.route(
                    query=query,
                    budget=budget,
                    extra_tags=body.get("tags"),
                    prefer_cloud=bool(body.get("prefer_cloud", False)),
                    requested_endpoint=body.get("requested_endpoint"),
                )
                self._send_json(200, decision.to_dict())
            elif self.path == "/refresh":
                info = switchboard.refresh()
                self._send_json(200, info)
            elif self.path == "/airgap":
                enabled = bool(body.get("enabled", True))
                switchboard.set_air_gap(enabled)
                self._send_json(200, {"air_gap": switchboard.layer1.global_air_gap})
            elif self.path == "/cache/approve":
                entry = switchboard.layer3.approve_few_shot(
                    query=str(body.get("query") or ""),
                    obsidian_paths=body.get("obsidian_paths") or [],
                    vectordb_collections=body.get("vectordb_collections") or [],
                    store=str(body.get("store") or "obsidian"),
                    retried=bool(body.get("retried", False)),
                    notes=str(body.get("notes") or ""),
                )
                if entry is None:
                    self._send_json(400, {"error": "retried_routes_rejected"})
                else:
                    self._send_json(200, {"entry": entry.to_dict()})
            elif self.path == "/cache/delete":
                ok = switchboard.layer3.few_shot_cache.delete(str(body.get("entry_id") or ""))
                self._send_json(200 if ok else 404, {"deleted": ok})
            else:
                self._send_json(404, {"error": "not_found"})

    return ThreadingHTTPServer((host, port), SwitchboardHandler)


def serve_forever(
    switchboard: CognitiveSwitchboard,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> Tuple[str, int]:
    server = create_server(switchboard, host=host, port=port)
    print(f"Cognitive Switchboard listening on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return host, port
