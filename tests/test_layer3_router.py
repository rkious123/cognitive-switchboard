"""Unit tests for Layer 3: CPU Split-Head Semantic Router & Verified Few-Shot Cache."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from switchboard.config import Layer3Config
from switchboard.encoders import HashedNgramFallbackEncoder, LexicalInteractionCrossEncoder
from switchboard.layer2_graph import DestinationSchema
from switchboard.layer3_router import SplitHeadSemanticRouter
from switchboard.types import GraphFastPathResult


def _build_router(tmp_path: Path, tie_margin: float = 0.05) -> SplitHeadSemanticRouter:
    cfg = Layer3Config(
        obsidian_threshold=0.18,
        vectordb_threshold=0.18,
        tie_margin=tie_margin,
        few_shot_threshold=0.80,
        max_input_chars=180,
        allow_network_download=False,
    )
    router = SplitHeadSemanticRouter(
        config=cfg,
        model_cache_dir=str(tmp_path / "no_models"),
        few_shot_db_path=str(tmp_path / "cache"),
        bi_encoder=HashedNgramFallbackEncoder(dim=384),
        cross_encoder=LexicalInteractionCrossEncoder(),
    )
    router.sync_schemas(
        obsidian_schemas={
            "hvac/field_notes.md": DestinationSchema(
                target="hvac/field_notes.md",
                store="obsidian",
                description="Obsidian HVAC field notes about heat pump sizing, latent cooling load, and static pressure",
                aliases=["field notes"],
                tags=["hvac"],
            ),
            "engineering/deployment_runbook.md": DestinationSchema(
                target="engineering/deployment_runbook.md",
                store="obsidian",
                description="Production container deployment runbook, health checks, and rollback procedures",
                aliases=["deploy guide"],
                tags=["devops"],
            ),
        },
        vectordb_schemas={
            "acca_rules": DestinationSchema(
                target="acca_rules",
                store="vectordb",
                description="ACCA Manual S and Manual J heat pump sizing and cooling load rules",
                aliases=["hvac rules"],
                tags=["rule_code", "btu_limit"],
            ),
            "support_tickets": DestinationSchema(
                target="support_tickets",
                store="vectordb",
                description="Customer support tickets, incident history, and escalation SLAs",
                aliases=["tickets"],
                tags=["ticket_id", "priority"],
            ),
        },
    )
    return router


def test_parallel_split_heads_support_hybrid_queries(tmp_path: Path) -> None:
    router = _build_router(tmp_path)
    # Hybrid query mentions both personal field notes AND heat pump sizing rules
    res = router.route("compare heat pump sizing latent cooling load with field notes")
    assert any(c.target == "hvac/field_notes.md" for c in res.obsidian_candidates)
    assert any(c.target == "acca_rules" for c in res.vectordb_candidates)


def test_short_input_discipline_truncates_long_prompts(tmp_path: Path) -> None:
    router = _build_router(tmp_path)
    huge_history = "earlier conversation turn " * 60 + "check container rollback runbook"
    hints = GraphFastPathResult(subgraph_hints=["obsidian:engineering/deployment_runbook.md"])
    prepared = router.prepare_short_input(huge_history, hints)
    assert len(prepared) <= router.config.max_input_chars
    assert "hints:" in prepared


def test_verified_few_shot_cache_approve_hit_reject_retry_and_delete(tmp_path: Path) -> None:
    router = _build_router(tmp_path)
    # Retried routes MUST be rejected from entering the cache
    rejected = router.approve_few_shot(
        query="my cryptic personal shorthand xyzzy",
        obsidian_paths=["engineering/deployment_runbook.md"],
        store="obsidian",
        retried=True,
    )
    assert rejected is None
    assert len(router.few_shot_cache) == 0

    # Human-approved non-retried route enters the cache and drives routing
    entry = router.approve_few_shot(
        query="my cryptic personal shorthand xyzzy",
        obsidian_paths=["engineering/deployment_runbook.md"],
        store="obsidian",
        retried=False,
    )
    assert entry is not None
    assert len(router.few_shot_cache) == 1

    res = router.route("my cryptic personal shorthand xyzzy")
    assert res.used_few_shot_cache is True
    assert res.few_shot_match_id == entry.entry_id
    assert res.obsidian_candidates[0].target == "engineering/deployment_runbook.md"

    # Instant deletion removes the bad/stale route without any retraining
    assert router.few_shot_cache.delete(entry.entry_id) is True
    assert len(router.few_shot_cache) == 0


def test_cross_encoder_tie_breaker_wakes_only_on_close_ties(tmp_path: Path) -> None:
    class SpyCrossEncoder:
        backend_name = "spy-cross-encoder"
        calls = 0

        def score_pairs(self, query: str, candidates):
            self.calls += 1
            return [0.95 if "rollback" in c else 0.2 for c in candidates]

    spy = SpyCrossEncoder()
    cfg = Layer3Config(
        obsidian_threshold=0.15,
        vectordb_threshold=0.15,
        tie_margin=0.90,  # force a tie to verify wake-up
        allow_network_download=False,
    )
    router = SplitHeadSemanticRouter(
        config=cfg,
        model_cache_dir=str(tmp_path / "no_models"),
        few_shot_db_path=str(tmp_path / "cache_tie"),
        bi_encoder=HashedNgramFallbackEncoder(dim=384),
        cross_encoder=spy,
    )
    router.sync_schemas(
        obsidian_schemas={
            "a.md": DestinationSchema("a.md", "obsidian", "container deployment overview", [], []),
            "b.md": DestinationSchema("b.md", "obsidian", "container deployment rollback steps", [], []),
        },
        vectordb_schemas={},
    )
    res = router.route("container deployment rollback")
    assert res.used_cross_encoder is True
    assert spy.calls == 1
    assert res.obsidian_candidates[0].target == "b.md"
