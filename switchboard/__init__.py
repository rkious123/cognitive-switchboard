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

"""The Cognitive Switchboard — Three-Layer Local AI Router."""

from .config import (
    ExplicitEdgeConfig,
    Layer1Config,
    Layer2Config,
    Layer3Config,
    SwitchboardConfig,
)
from .encoders import (
    HashedNgramFallbackEncoder,
    LexicalInteractionCrossEncoder,
    OnnxInt8BiEncoder,
    OnnxInt8CrossEncoder,
    download_onnx_assets,
    find_local_onnx_assets,
)
from .engine import CognitiveSwitchboard
from .few_shot_cache import VerifiedFewShotCache, VerifiedRouteEntry
from .layer1_guardrails import (
    DeterministicGuardrails,
    RuntimeBudgetState,
    probe_system_vram_utilization,
)
from .layer2_graph import DestinationSchema, GraphFastPath
from .layer3_router import IsolatedScoringHead, SplitHeadSemanticRouter
from .types import (
    ExecutionTier,
    GraphFastPathResult,
    GuardrailReport,
    Layer3Result,
    LiveAllowlist,
    ResolvedBy,
    RouteDecision,
    RouteStore,
    ScoredCandidate,
)

__all__ = [
    "CognitiveSwitchboard",
    "DestinationSchema",
    "DeterministicGuardrails",
    "ExecutionTier",
    "ExplicitEdgeConfig",
    "GraphFastPath",
    "GraphFastPathResult",
    "GuardrailReport",
    "HashedNgramFallbackEncoder",
    "IsolatedScoringHead",
    "Layer1Config",
    "Layer2Config",
    "Layer3Config",
    "Layer3Result",
    "LexicalInteractionCrossEncoder",
    "LiveAllowlist",
    "OnnxInt8BiEncoder",
    "OnnxInt8CrossEncoder",
    "ResolvedBy",
    "RouteDecision",
    "RouteStore",
    "RuntimeBudgetState",
    "ScoredCandidate",
    "SplitHeadSemanticRouter",
    "SwitchboardConfig",
    "VerifiedFewShotCache",
    "VerifiedRouteEntry",
    "download_onnx_assets",
    "find_local_onnx_assets",
    "probe_system_vram_utilization",
]
