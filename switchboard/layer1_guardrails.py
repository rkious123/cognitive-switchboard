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

"""Layer 1: Deterministic Software Guardrails (<1 ms, CPU-compiled).

Privacy and hardware stability never rely on a system prompt. Layer 1 wraps
routing both pre-flight and post-flight:
  - Air-Gap Privacy Lock (private folders, private tags, global toggle)
  - Pre-Flight Interlocks (compiled regexes, API budget caps, GPU VRAM & queue depth)
  - Post-Flight Constrained Decoding (strict validation against live allowlists)
"""
from __future__ import annotations

from dataclasses import dataclass
import glob
import os
import re
import time
from typing import Callable, Iterable, List, Optional, Tuple

from .config import Layer1Config
from .types import (
    ExecutionTier,
    GuardrailReport,
    LiveAllowlist,
    ResolvedBy,
    RouteDecision,
    RouteStore,
)


def probe_system_vram_utilization() -> Optional[float]:
    """Read live GPU VRAM utilization in sub-millisecond time via Linux sysfs.

    Supports AMD ROCm / amdgpu cards directly from `/sys/class/drm/card*/device/`
    without spawning a subprocess (<0.05 ms). Returns None if unavailable.
    """
    try:
        for used_path in sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_used")):
            total_path = used_path.replace("mem_info_vram_used", "mem_info_vram_total")
            if not os.path.isfile(total_path):
                continue
            with open(used_path, "r", encoding="utf-8") as fu:
                used = int(fu.read().strip())
            with open(total_path, "r", encoding="utf-8") as ft:
                total = int(ft.read().strip())
            if total > 0:
                return min(1.0, max(0.0, used / total))
    except Exception:
        return None
    return None


@dataclass
class RuntimeBudgetState:
    session_spend_usd: float = 0.0
    turn_spend_usd: float = 0.0
    queue_depth: int = 0


class DeterministicGuardrails:
    """Layer 1 deterministic wrapper enforcing air-gap, hardware, and schema locks."""

    def __init__(
        self,
        config: Layer1Config,
        vram_probe: Optional[Callable[[], Optional[float]]] = None,
    ) -> None:
        self.config = config
        self._vram_probe = vram_probe or probe_system_vram_utilization
        self._global_air_gap = bool(config.global_air_gap)

        # Pre-compile regexes & normalized prefixes once at startup for <0.1ms checks.
        self._compiled_regexes: List[Tuple[str, re.Pattern[str]]] = [
            (pat, re.compile(pat)) for pat in config.air_gap_regexes
        ]
        self._private_folders: List[str] = [
            self._norm_folder(f) for f in config.private_folders
        ]
        self._private_tags: List[str] = [t.lower().strip() for t in config.private_tags]
        self._tag_pattern = re.compile(r"(?<!\w)(#[a-zA-Z0-9_\-/]+)")

    @staticmethod
    def _norm_folder(folder: str) -> str:
        clean = folder.strip().replace("\\", "/")
        if not clean.startswith("/"):
            clean = "/" + clean
        return clean.rstrip("/").lower()

    def set_air_gap(self, enabled: bool) -> None:
        """Runtime UI/API toggle for strict local-only mode."""
        self._global_air_gap = bool(enabled)

    @property
    def global_air_gap(self) -> bool:
        return self._global_air_gap

    def is_private_path(self, path: str) -> Optional[str]:
        """Return matching private folder rule if `path` falls under a private folder."""
        norm = "/" + path.strip().replace("\\", "/").lstrip("/").lower()
        for priv in self._private_folders:
            if norm == priv or norm.startswith(priv + "/") or (priv + "/") in norm:
                return priv
        return None

    def pre_flight(
        self,
        query: str,
        budget: Optional[RuntimeBudgetState] = None,
        extra_tags: Optional[Iterable[str]] = None,
    ) -> GuardrailReport:
        """Run deterministic pre-flight interlocks before Layer 2 or Layer 3."""
        t0 = time.perf_counter()
        budget = budget or RuntimeBudgetState()
        report = GuardrailReport(queue_depth=budget.queue_depth)

        if self._global_air_gap:
            report.air_gapped = True
            report.air_gap_reasons.append("global_air_gap_toggle")

        q_lower = query.lower()

        # 1. Private folder mentions inside query text
        for priv in self._private_folders:
            bare = priv.lstrip("/")
            if priv in q_lower or re.search(rf"(?<!\w)/?{re.escape(bare)}(?:/|\b)", q_lower):
                report.air_gapped = True
                report.matched_folders.append(priv)
                report.air_gap_reasons.append(f"private_folder:{priv}")

        # 2. Private tags in query or attached metadata
        found_tags = {m.group(1).lower() for m in self._tag_pattern.finditer(query)}
        if extra_tags:
            for t in extra_tags:
                t_norm = t.lower().strip()
                if not t_norm.startswith("#"):
                    t_norm = "#" + t_norm
                found_tags.add(t_norm)
        for tag in sorted(found_tags):
            if tag in self._private_tags:
                report.air_gapped = True
                report.matched_tags.append(tag)
                report.air_gap_reasons.append(f"private_tag:{tag}")

        # 3. Compiled regex interlocks (PII, API keys, financial/medical terms)
        for raw_pat, compiled in self._compiled_regexes:
            if compiled.search(query):
                report.air_gapped = True
                report.air_gap_reasons.append(f"regex_interlock:{raw_pat[:36]}")

        # 4. API budget circuit breakers (force local-only when cloud cap reached)
        if budget.session_spend_usd >= self.config.session_budget_usd:
            report.budget_exceeded = True
            report.air_gapped = True
            report.air_gap_reasons.append(
                f"session_budget_cap:${budget.session_spend_usd:.2f}>=${self.config.session_budget_usd:.2f}"
            )
        if budget.turn_spend_usd >= self.config.turn_budget_usd:
            report.budget_exceeded = True
            report.air_gapped = True
            report.air_gap_reasons.append(
                f"turn_budget_cap:${budget.turn_spend_usd:.2f}>=${self.config.turn_budget_usd:.2f}"
            )

        # 5. Hardware circuit breakers (local GPU VRAM + queue depth)
        vram = self._vram_probe()
        report.vram_utilization = vram
        if vram is not None and vram >= self.config.max_vram_utilization:
            report.circuit_breaker_tripped = True
            report.circuit_breaker_reasons.append(
                f"vram_overload:{vram:.1%}>={self.config.max_vram_utilization:.1%}"
            )
        if budget.queue_depth >= self.config.max_queue_depth:
            report.circuit_breaker_tripped = True
            report.circuit_breaker_reasons.append(
                f"queue_depth:{budget.queue_depth}>={self.config.max_queue_depth}"
            )

        report.latency_ms = (time.perf_counter() - t0) * 1000.0
        return report

    def post_flight_validate(
        self,
        decision: RouteDecision,
        allowlist: LiveAllowlist,
        guardrail_report: GuardrailReport,
        prefer_cloud: bool = False,
    ) -> RouteDecision:
        """Enforce constrained decoding against live allowlists and air-gap rules.

        Eliminates hallucinated paths/tables and guarantees private destinations
        can NEVER route to a cloud endpoint regardless of downstream suggestions.
        """
        t0 = time.perf_counter()
        errors: List[str] = list(decision.validation_errors)

        # 1. Strip any hallucinated Obsidian paths not present in live vault allowlist
        valid_obsidian: List[str] = []
        for path in decision.obsidian_paths:
            if path in allowlist.obsidian_paths:
                valid_obsidian.append(path)
            else:
                errors.append(f"rejected_hallucinated_obsidian_path:{path}")
        decision.obsidian_paths = valid_obsidian

        # 2. Strip any hallucinated Vector DB collections not in live allowlist
        valid_vdb: List[str] = []
        for col in decision.vectordb_collections:
            if col in allowlist.vectordb_collections:
                valid_vdb.append(col)
            else:
                errors.append(f"rejected_hallucinated_vectordb_collection:{col}")
        decision.vectordb_collections = valid_vdb

        # Reconcile store enum if hallucinated paths were stripped
        if decision.store != RouteStore.BLOCKED:
            if decision.obsidian_paths and decision.vectordb_collections:
                decision.store = RouteStore.HYBRID
            elif decision.obsidian_paths:
                decision.store = RouteStore.OBSIDIAN
            elif decision.vectordb_collections:
                decision.store = RouteStore.VECTORDB
            else:
                decision.store = RouteStore.DIRECT_LLM

        # 3. Secondary air-gap check on RESOLVED vault destinations!
        # Even if the user query didn't name "/finances", if Layer 2/3 resolved
        # a note inside "/finances", Layer 1 hard-locks execution to LOCAL_ONLY.
        air_gapped = guardrail_report.air_gapped or decision.air_gapped
        air_gap_reasons = list(guardrail_report.air_gap_reasons)
        for path in decision.obsidian_paths:
            priv_hit = self.is_private_path(path)
            if priv_hit:
                air_gapped = True
                air_gap_reasons.append(f"resolved_private_path:{path}({priv_hit})")

        decision.air_gapped = air_gapped

        # 4. Enforce endpoint allowlist + air-gap + hardware circuit breaker
        local_default = self.config.default_local_endpoint
        if allowlist.local_endpoints and local_default not in allowlist.local_endpoints:
            local_default = sorted(allowlist.local_endpoints)[0]

        cloud_default = self.config.default_cloud_endpoint
        if allowlist.cloud_endpoints and cloud_default not in allowlist.cloud_endpoints:
            cloud_default = sorted(allowlist.cloud_endpoints)[0]

        if air_gapped:
            if guardrail_report.circuit_breaker_tripped:
                # Air-gapped AND local GPU overloaded -> NEVER leak to cloud; defer!
                decision.execution_tier = ExecutionTier.DEFERRED_OVERLOAD
                decision.endpoint = local_default
                decision.store = RouteStore.BLOCKED
                decision.resolved_by = ResolvedBy.LAYER1_GUARDRAIL
                errors.append("air_gapped_local_overload_deferred")
            else:
                decision.execution_tier = ExecutionTier.LOCAL_ONLY
                if decision.endpoint not in allowlist.local_endpoints:
                    if decision.endpoint and decision.endpoint in allowlist.cloud_endpoints:
                        errors.append(f"air_gap_blocked_cloud_endpoint:{decision.endpoint}")
                    decision.endpoint = local_default
        else:
            if guardrail_report.circuit_breaker_tripped:
                # Non-private query while local GPU is saturated -> burst to cloud if allowed
                if allowlist.cloud_endpoints and not guardrail_report.budget_exceeded:
                    decision.execution_tier = ExecutionTier.CLOUD_ALLOWED
                    decision.endpoint = cloud_default
                else:
                    decision.execution_tier = ExecutionTier.DEFERRED_OVERLOAD
                    decision.endpoint = local_default
                    decision.store = RouteStore.BLOCKED
                    decision.resolved_by = ResolvedBy.LAYER1_GUARDRAIL
            else:
                if prefer_cloud and allowlist.cloud_endpoints:
                    decision.execution_tier = ExecutionTier.CLOUD_ALLOWED
                    if decision.endpoint not in allowlist.cloud_endpoints:
                        decision.endpoint = cloud_default
                else:
                    decision.execution_tier = ExecutionTier.CLOUD_ALLOWED
                    if decision.endpoint not in allowlist.all_endpoints:
                        decision.endpoint = local_default

        decision.validation_errors = errors
        decision.metadata["air_gap_reasons"] = air_gap_reasons
        decision.metadata["circuit_breaker_reasons"] = list(
            guardrail_report.circuit_breaker_reasons
        )
        decision.metadata["vram_utilization"] = guardrail_report.vram_utilization
        post_ms = (time.perf_counter() - t0) * 1000.0
        decision.layer_latencies_ms["layer1_post_ms"] = round(post_ms, 4)
        return decision
