# Copyright (C) 2026 IronBench Software, LLC
# SPDX-License-Identifier: AGPL-3.0-only

"""End-to-end tests: 3-Layer Switchboard orchestrator and local HTTP daemon."""
from __future__ import annotations

import json
import threading
import urllib.request

from switchboard.daemon import create_server
from switchboard.engine import CognitiveSwitchboard
from switchboard.types import ExecutionTier, ResolvedBy, RouteStore


def test_end_to_end_three_layer_routing_and_airgap(fast_switchboard: CognitiveSwitchboard) -> None:
    # 1. Layer 2 Direct Bypass -> acca_rules
    d1 = fast_switchboard.route("check Manual S heat pump oversizing", prefer_cloud=True)
    assert d1.resolved_by == ResolvedBy.LAYER2_DIRECT_BYPASS
    assert d1.store == RouteStore.VECTORDB
    assert "acca_rules" in d1.vectordb_collections
    assert d1.air_gapped is False
    assert d1.endpoint == "gemini:gemini-2.5-flash"

    # 2. Private Obsidian alias ("Q4 Budget" inside /finances) -> forced LOCAL_ONLY even with prefer_cloud=True!
    d2 = fast_switchboard.route("open Q4 Budget spreadsheet notes", prefer_cloud=True)
    assert d2.resolved_by == ResolvedBy.LAYER2_DIRECT_BYPASS
    assert "finances/q4_budget.md" in d2.obsidian_paths
    assert d2.air_gapped is True
    assert d2.execution_tier == ExecutionTier.LOCAL_ONLY
    assert d2.endpoint.startswith("ollama:")

    # 3. Fuzzy semantic query -> Layer 3 Split-Head Router
    d3 = fast_switchboard.route("how do we roll back failed containers in production?")
    assert d3.resolved_by in (ResolvedBy.LAYER3_BI_ENCODER, ResolvedBy.LAYER3_CROSS_ENCODER)
    assert "engineering/deployment_runbook.md" in d3.obsidian_paths


def test_local_http_daemon_roundtrip(fast_switchboard: CognitiveSwitchboard) -> None:
    server = create_server(fast_switchboard, host="127.0.0.1", port=0)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
            health = json.loads(resp.read().decode("utf-8"))
            assert health["status"] == "ok"

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/route",
            data=json.dumps({"query": "Manual S cooling capacity", "prefer_cloud": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            routed = json.loads(resp.read().decode("utf-8"))
            assert routed["store"] == "vectordb"
            assert "acca_rules" in routed["vectordb_collections"]
    finally:
        server.shutdown()
        server.server_close()
