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

"""Strict typed schemas for the Cognitive Switchboard routing pipeline.

Post-flight constrained decoding validates every emitted RouteDecision against
the live allowlist of vault paths, vector DB collections, and model endpoints.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
from typing import Any, Dict, List, Optional


class RouteStore(str, Enum):
    OBSIDIAN = "obsidian"
    VECTORDB = "vectordb"
    HYBRID = "hybrid"
    DIRECT_LLM = "direct_llm"
    BLOCKED = "blocked"


class ExecutionTier(str, Enum):
    LOCAL_ONLY = "local_only"
    CLOUD_ALLOWED = "cloud_allowed"
    DEFERRED_OVERLOAD = "deferred_overload"


class ResolvedBy(str, Enum):
    LAYER1_GUARDRAIL = "layer1_guardrail"
    LAYER2_DIRECT_BYPASS = "layer2_direct_bypass"
    LAYER3_BI_ENCODER = "layer3_bi_encoder"
    LAYER3_CROSS_ENCODER = "layer3_cross_encoder"
    LAYER3_FEW_SHOT_CACHE = "layer3_few_shot_cache"


@dataclass
class ScoredCandidate:
    target: str
    store: str  # "obsidian" | "vectordb"
    score: float
    source: str = "bi_encoder"  # "ngram" | "bi_encoder" | "cross_encoder" | "few_shot"
    description: str = ""


@dataclass
class GuardrailReport:
    air_gapped: bool = False
    air_gap_reasons: List[str] = field(default_factory=list)
    circuit_breaker_tripped: bool = False
    circuit_breaker_reasons: List[str] = field(default_factory=list)
    budget_exceeded: bool = False
    vram_utilization: Optional[float] = None
    queue_depth: int = 0
    matched_tags: List[str] = field(default_factory=list)
    matched_folders: List[str] = field(default_factory=list)
    latency_ms: float = 0.0


@dataclass
class GraphFastPathResult:
    direct_bypass: bool = False
    matched_ngrams: List[str] = field(default_factory=list)
    obsidian_targets: List[ScoredCandidate] = field(default_factory=list)
    vectordb_targets: List[ScoredCandidate] = field(default_factory=list)
    subgraph_hints: List[str] = field(default_factory=list)
    latency_ms: float = 0.0

    def hint_sheet(self, max_chars: int = 160) -> str:
        """Compact hint string for Layer 3 short-input discipline."""
        if not self.subgraph_hints:
            return ""
        joined = "; ".join(self.subgraph_hints)
        if len(joined) > max_chars:
            return joined[: max_chars - 3].rstrip() + "..."
        return joined


@dataclass
class Layer3Result:
    obsidian_candidates: List[ScoredCandidate] = field(default_factory=list)
    vectordb_candidates: List[ScoredCandidate] = field(default_factory=list)
    used_cross_encoder: bool = False
    used_few_shot_cache: bool = False
    few_shot_match_id: Optional[str] = None
    truncated_input: str = ""
    encode_ms: float = 0.0
    score_ms: float = 0.0
    cross_encoder_ms: float = 0.0
    total_ms: float = 0.0


@dataclass
class RouteDecision:
    """Constrained final routing output validated by Layer 1 post-flight checks."""

    query: str
    store: RouteStore
    execution_tier: ExecutionTier
    endpoint: str
    resolved_by: ResolvedBy
    obsidian_paths: List[str] = field(default_factory=list)
    vectordb_collections: List[str] = field(default_factory=list)
    confidence: float = 0.0
    air_gapped: bool = False
    subgraph_hints: List[str] = field(default_factory=list)
    validation_errors: List[str] = field(default_factory=list)
    layer_latencies_ms: Dict[str, float] = field(default_factory=dict)
    total_latency_ms: float = 0.0
    shadow_mode: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["store"] = self.store.value
        data["execution_tier"] = self.execution_tier.value
        data["resolved_by"] = self.resolved_by.value
        return data

    def to_json(self, indent: Optional[int] = None) -> str:
        return json.dumps(self.to_dict(), indent=indent)


@dataclass
class LiveAllowlist:
    """Live schema allowlist discovered from disk/DBs for post-flight validation."""

    obsidian_paths: set[str] = field(default_factory=set)
    vectordb_collections: set[str] = field(default_factory=set)
    local_endpoints: set[str] = field(default_factory=set)
    cloud_endpoints: set[str] = field(default_factory=set)

    @property
    def all_endpoints(self) -> set[str]:
        return self.local_endpoints | self.cloud_endpoints
