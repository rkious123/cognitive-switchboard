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

"""CognitiveSwitchboard: Three-Layer Local AI Router Orchestrator.

Execution flow:
  1. Layer 1 Pre-Flight (<1 ms): Air-gap locks, regex/tag interlocks, budget & VRAM circuit breakers
  2. Layer 2 Fast Path (<0.2 ms): In-RAM 1-3 word n-gram + Obsidian/DB graph
       - High-confidence match -> Direct Bypass (skips Layer 3!)
       - Ambiguous/partial match -> Subgraph Context Injection into Layer 3
  3. Layer 3 Semantic Router (3-35 ms): CPU ONNX INT8 shared encoder ->
       isolated Obsidian Path Head + Vector DB Collection Head +
       Verified Few-Shot Cache + optional Cross-Encoder tie-breaker
  4. Layer 1 Post-Flight (<0.2 ms): Constrained decoding against live allowlist
     of existing vault paths, DB collections, and active endpoints + final
     air-gap enforcement on resolved destinations.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional

from .config import SwitchboardConfig
from .encoders import BiEncoderProtocol, CrossEncoderProtocol
from .layer1_guardrails import DeterministicGuardrails, RuntimeBudgetState
from .layer2_graph import GraphFastPath
from .layer3_router import SplitHeadSemanticRouter
from .types import (
    ExecutionTier,
    LiveAllowlist,
    ResolvedBy,
    RouteDecision,
    RouteStore,
)


class CognitiveSwitchboard:
    """Complete 3-layer Cognitive Switchboard engine."""

    def __init__(
        self,
        config: SwitchboardConfig,
        bi_encoder: Optional[BiEncoderProtocol] = None,
        cross_encoder: Optional[CrossEncoderProtocol] = None,
        vram_probe: Optional[Callable[[], Optional[float]]] = None,
        extra_db_schemas: Optional[Dict[str, Dict[str, Any]]] = None,
        telemetry_path: Optional[str] = None,
    ) -> None:
        self.config = config
        self.telemetry_path = Path(telemetry_path) if telemetry_path else None
        self._extra_db_schemas = extra_db_schemas or {}

        self.layer1 = DeterministicGuardrails(config.layer1, vram_probe=vram_probe)
        self.layer2 = GraphFastPath(config.layer2)
        self.layer3 = SplitHeadSemanticRouter(
            config=config.layer3,
            model_cache_dir=config.model_cache_dir,
            few_shot_db_path=config.few_shot_db_path,
            bi_encoder=bi_encoder,
            cross_encoder=cross_encoder,
        )
        self.allowlist: LiveAllowlist = LiveAllowlist()

        self.refresh()

    def refresh(self) -> Dict[str, Any]:
        """Sync live Obsidian vault, LanceDB schemas, allowlist, and Layer 3 heads."""
        graph_stats = self.layer2.rebuild(
            vault_path=self.config.vault_path,
            lancedb_path=self.config.lancedb_path,
            extra_db_schemas=self._extra_db_schemas,
        )
        self.allowlist = self.layer2.build_allowlist(
            local_endpoints=self.config.layer1.local_endpoints,
            cloud_endpoints=self.config.layer1.cloud_endpoints,
        )
        t_sync = time.perf_counter()
        obs_schemas = (
            {
                k: v
                for k, v in self.layer2.obsidian_schemas.items()
                if k.startswith("/")
            }
            if self.config.layer3.folder_only_layer3
            else self.layer2.obsidian_schemas
        )
        n_obs, n_vdb = self.layer3.sync_schemas(
            obsidian_schemas=obs_schemas,
            vectordb_schemas=self.layer2.vectordb_schemas,
        )
        sync_ms = (time.perf_counter() - t_sync) * 1000.0
        return {
            "graph": graph_stats,
            "layer3_indexed_obsidian": n_obs,
            "layer3_indexed_vectordb": n_vdb,
            "layer3_sync_ms": round(sync_ms, 3),
            "encoder_backend": self.layer3.bi_encoder.backend_name,
            "cross_encoder_backend": (
                self.layer3.cross_encoder.backend_name
                if self.layer3.cross_encoder
                else None
            ),
        }

    def set_air_gap(self, enabled: bool) -> None:
        self.layer1.set_air_gap(enabled)

    def route(
        self,
        query: str,
        budget: Optional[RuntimeBudgetState] = None,
        extra_tags: Optional[List[str]] = None,
        prefer_cloud: bool = False,
        requested_endpoint: Optional[str] = None,
    ) -> RouteDecision:
        """Route an incoming query through Layers 1 -> 2 -> 3 -> Post-Flight."""
        t0 = time.perf_counter()
        latencies: Dict[str, float] = {}

        # --- LAYER 1: Deterministic Pre-Flight Guardrails (<1 ms) ---
        g_report = self.layer1.pre_flight(query=query, budget=budget, extra_tags=extra_tags)
        latencies["layer1_pre_ms"] = round(g_report.latency_ms, 4)

        default_ep = requested_endpoint or (
            self.config.layer1.default_cloud_endpoint
            if (prefer_cloud and not g_report.air_gapped)
            else self.config.layer1.default_local_endpoint
        )

        # --- LAYER 2: Graph-Augmented N-Gram Fast Path (<0.2 ms) ---
        l2 = self.layer2.lookup(query)
        latencies["layer2_ms"] = round(l2.latency_ms, 4)

        if l2.direct_bypass:
            # --- LAYER 2 DIRECT BYPASS (Layer 3 stays asleep!) ---
            obs_paths = [c.target for c in l2.obsidian_targets]
            vdb_cols = [c.target for c in l2.vectordb_targets]
            store = self._resolve_store(obs_paths, vdb_cols)
            top_conf = max(
                [c.score for c in (l2.obsidian_targets + l2.vectordb_targets)],
                default=0.9,
            )
            decision = RouteDecision(
                query=query,
                store=store,
                execution_tier=(
                    ExecutionTier.LOCAL_ONLY
                    if g_report.air_gapped
                    else ExecutionTier.CLOUD_ALLOWED
                ),
                endpoint=default_ep,
                resolved_by=ResolvedBy.LAYER2_DIRECT_BYPASS,
                obsidian_paths=obs_paths,
                vectordb_collections=vdb_cols,
                confidence=top_conf,
                air_gapped=g_report.air_gapped,
                subgraph_hints=l2.subgraph_hints,
                layer_latencies_ms=latencies,
                shadow_mode=self.config.shadow_mode,
                metadata={"matched_ngrams": l2.matched_ngrams},
            )
        else:
            # --- LAYER 3: CPU Split-Head Semantic Router (3-35 ms) ---
            l3 = self.layer3.route(raw_query=query, layer2_result=l2)
            latencies["layer3_encode_ms"] = l3.encode_ms
            latencies["layer3_score_ms"] = l3.score_ms
            if l3.used_cross_encoder:
                latencies["layer3_cross_encoder_ms"] = l3.cross_encoder_ms
            latencies["layer3_total_ms"] = l3.total_ms

            obs_paths = [c.target for c in l3.obsidian_candidates]
            vdb_cols = [c.target for c in l3.vectordb_candidates]
            store = self._resolve_store(obs_paths, vdb_cols)
            top_conf = max(
                [c.score for c in (l3.obsidian_candidates + l3.vectordb_candidates)],
                default=0.0,
            )

            if l3.used_few_shot_cache:
                resolved_by = ResolvedBy.LAYER3_FEW_SHOT_CACHE
            elif l3.used_cross_encoder:
                resolved_by = ResolvedBy.LAYER3_CROSS_ENCODER
            else:
                resolved_by = ResolvedBy.LAYER3_BI_ENCODER

            decision = RouteDecision(
                query=query,
                store=store,
                execution_tier=(
                    ExecutionTier.LOCAL_ONLY
                    if g_report.air_gapped
                    else ExecutionTier.CLOUD_ALLOWED
                ),
                endpoint=default_ep,
                resolved_by=resolved_by,
                obsidian_paths=obs_paths,
                vectordb_collections=vdb_cols,
                confidence=top_conf,
                air_gapped=g_report.air_gapped,
                subgraph_hints=l2.subgraph_hints,
                layer_latencies_ms=latencies,
                shadow_mode=self.config.shadow_mode,
                metadata={
                    "truncated_input": l3.truncated_input,
                    "used_cross_encoder": l3.used_cross_encoder,
                    "used_few_shot_cache": l3.used_few_shot_cache,
                    "few_shot_match_id": l3.few_shot_match_id,
                    "obsidian_scores": [
                        {"target": c.target, "score": c.score, "source": c.source}
                        for c in l3.obsidian_candidates
                    ],
                    "vectordb_scores": [
                        {"target": c.target, "score": c.score, "source": c.source}
                        for c in l3.vectordb_candidates
                    ],
                },
            )

        # --- LAYER 1: Post-Flight Constrained Decoding & Allowlist Enforcement ---
        decision = self.layer1.post_flight_validate(
            decision=decision,
            allowlist=self.allowlist,
            guardrail_report=g_report,
            prefer_cloud=prefer_cloud,
        )
        decision.total_latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        if self.telemetry_path is not None:
            self._write_telemetry(decision)
        return decision

    @staticmethod
    def _resolve_store(obs_paths: List[str], vdb_cols: List[str]) -> RouteStore:
        if obs_paths and vdb_cols:
            return RouteStore.HYBRID
        if obs_paths:
            return RouteStore.OBSIDIAN
        if vdb_cols:
            return RouteStore.VECTORDB
        return RouteStore.DIRECT_LLM

    def _write_telemetry(self, decision: RouteDecision) -> None:
        try:
            self.telemetry_path.parent.mkdir(parents=True, exist_ok=True)
            row = {
                "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
                "store": decision.store.value,
                "execution_tier": decision.execution_tier.value,
                "endpoint": decision.endpoint,
                "resolved_by": decision.resolved_by.value,
                "air_gapped": decision.air_gapped,
                "total_latency_ms": decision.total_latency_ms,
                "layer_latencies_ms": decision.layer_latencies_ms,
                "shadow_mode": decision.shadow_mode,
            }
            with open(self.telemetry_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
        except OSError:
            pass
