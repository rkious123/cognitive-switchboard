"""Unit tests for Layer 1: Deterministic Software Guardrails (<1 ms)."""
from __future__ import annotations

from switchboard.config import Layer1Config
from switchboard.layer1_guardrails import DeterministicGuardrails, RuntimeBudgetState
from switchboard.types import (
    ExecutionTier,
    LiveAllowlist,
    ResolvedBy,
    RouteDecision,
    RouteStore,
)


def _allowlist() -> LiveAllowlist:
    return LiveAllowlist(
        obsidian_paths={"finances/q4_budget.md", "engineering/shopbox_arch.md"},
        vectordb_collections={"acca_rules", "support_tickets"},
        local_endpoints={"ollama:qwen3.8:latest"},
        cloud_endpoints={"gemini:gemini-2.5-flash"},
    )


def test_air_gap_blocks_private_folder_and_cloud_request() -> None:
    l1 = DeterministicGuardrails(Layer1Config(), vram_probe=lambda: 0.2)
    report = l1.pre_flight("summarize my /finances projections for Q4")
    assert report.air_gapped is True
    assert report.latency_ms < 2.0

    # Downstream tries to force a cloud endpoint -> Layer 1 MUST override to local!
    raw = RouteDecision(
        query="summarize my /finances projections for Q4",
        store=RouteStore.OBSIDIAN,
        execution_tier=ExecutionTier.CLOUD_ALLOWED,
        endpoint="gemini:gemini-2.5-flash",
        resolved_by=ResolvedBy.LAYER3_BI_ENCODER,
        obsidian_paths=["finances/q4_budget.md"],
    )
    validated = l1.post_flight_validate(raw, _allowlist(), report, prefer_cloud=True)
    assert validated.air_gapped is True
    assert validated.execution_tier == ExecutionTier.LOCAL_ONLY
    assert validated.endpoint == "ollama:qwen3.8:latest"
    assert any("air_gap_blocked_cloud_endpoint" in e for e in validated.validation_errors)


def test_post_flight_secondary_air_gap_on_resolved_private_note() -> None:
    """Even if query never mentions '/finances', resolving a note inside it forces air-gap."""
    l1 = DeterministicGuardrails(Layer1Config(), vram_probe=lambda: 0.15)
    report = l1.pre_flight("what is the Q4 budget projection?")
    assert report.air_gapped is False  # query text itself had no folder/tag

    raw = RouteDecision(
        query="what is the Q4 budget projection?",
        store=RouteStore.OBSIDIAN,
        execution_tier=ExecutionTier.CLOUD_ALLOWED,
        endpoint="gemini:gemini-2.5-flash",
        resolved_by=ResolvedBy.LAYER2_DIRECT_BYPASS,
        obsidian_paths=["finances/q4_budget.md"],
    )
    validated = l1.post_flight_validate(raw, _allowlist(), report, prefer_cloud=True)
    assert validated.air_gapped is True
    assert validated.execution_tier == ExecutionTier.LOCAL_ONLY
    assert validated.endpoint == "ollama:qwen3.8:latest"


def test_post_flight_strips_hallucinated_paths_and_tables() -> None:
    l1 = DeterministicGuardrails(Layer1Config(), vram_probe=lambda: 0.15)
    report = l1.pre_flight("check architecture docs")
    raw = RouteDecision(
        query="check architecture docs",
        store=RouteStore.HYBRID,
        execution_tier=ExecutionTier.CLOUD_ALLOWED,
        endpoint="nonexistent:model",
        resolved_by=ResolvedBy.LAYER3_BI_ENCODER,
        obsidian_paths=["engineering/shopbox_arch.md", "phantom/hallucinated.md"],
        vectordb_collections=["nonexistent_table"],
    )
    validated = l1.post_flight_validate(raw, _allowlist(), report)
    assert validated.obsidian_paths == ["engineering/shopbox_arch.md"]
    assert validated.vectordb_collections == []
    assert validated.store == RouteStore.OBSIDIAN  # reconciled cleanly
    assert validated.endpoint in _allowlist().all_endpoints
    assert any("hallucinated_obsidian" in e for e in validated.validation_errors)
    assert any("hallucinated_vectordb" in e for e in validated.validation_errors)


def test_budget_and_vram_circuit_breakers() -> None:
    l1 = DeterministicGuardrails(Layer1Config(max_vram_utilization=0.85), vram_probe=lambda: 0.94)
    # 1. Non-private query with overloaded local GPU -> bursts to cloud if budget allows
    rep_open = l1.pre_flight("explain HVAC load calculations", budget=RuntimeBudgetState(session_spend_usd=0.5))
    assert rep_open.circuit_breaker_tripped is True
    raw_open = RouteDecision(
        query="explain HVAC load calculations",
        store=RouteStore.VECTORDB,
        execution_tier=ExecutionTier.LOCAL_ONLY,
        endpoint="ollama:qwen3.8:latest",
        resolved_by=ResolvedBy.LAYER2_DIRECT_BYPASS,
        vectordb_collections=["acca_rules"],
    )
    val_open = l1.post_flight_validate(raw_open, _allowlist(), rep_open)
    assert val_open.endpoint == "gemini:gemini-2.5-flash"

    # 2. Private query (#confidential) with overloaded local GPU -> NEVER leaks to cloud; defers!
    rep_priv = l1.pre_flight("check #confidential lab results")
    assert rep_priv.air_gapped is True
    assert rep_priv.circuit_breaker_tripped is True
    raw_priv = RouteDecision(
        query="check #confidential lab results",
        store=RouteStore.OBSIDIAN,
        execution_tier=ExecutionTier.LOCAL_ONLY,
        endpoint="ollama:qwen3.8:latest",
        resolved_by=ResolvedBy.LAYER2_DIRECT_BYPASS,
        obsidian_paths=["finances/q4_budget.md"],
    )
    val_priv = l1.post_flight_validate(raw_priv, _allowlist(), rep_priv)
    assert val_priv.execution_tier == ExecutionTier.DEFERRED_OVERLOAD
    assert val_priv.store == RouteStore.BLOCKED
    assert val_priv.endpoint == "ollama:qwen3.8:latest"


def test_regex_interlock_and_global_air_gap_toggle() -> None:
    l1 = DeterministicGuardrails(Layer1Config(), vram_probe=lambda: 0.1)
    assert l1.pre_flight("my SSN is 123-45-6789").air_gapped is True
    assert l1.pre_flight("hello world").air_gapped is False
    l1.set_air_gap(True)
    assert l1.pre_flight("hello world").air_gapped is True
