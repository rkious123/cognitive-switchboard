"""Unit tests for Layer 2: Graph-Augmented N-Gram Fast Path (<0.2 ms)."""
from __future__ import annotations

from pathlib import Path

from switchboard.config import ExplicitEdgeConfig, Layer2Config
from switchboard.layer2_graph import GraphFastPath


def test_explicit_edge_direct_bypass_and_latency(sample_vault: Path, sample_lancedb: Path) -> None:
    cfg = Layer2Config(
        explicit_edges=[
            ExplicitEdgeConfig(
                source="Manual S",
                relation="requires",
                target_type="vectordb",
                target="acca_rules",
                confidence=0.95,
            )
        ]
    )
    g = GraphFastPath(cfg)
    stats = g.rebuild(vault_path=str(sample_vault), lancedb_path=str(sample_lancedb))
    assert stats["nodes"] > 0
    assert stats["edges"] > 0

    res = g.lookup("what does Manual S say about oversizing cooling?")
    assert res.direct_bypass is True
    assert "manual s" in res.matched_ngrams
    assert any(c.target == "acca_rules" for c in res.vectordb_targets)
    assert res.latency_ms < 2.0  # typically <0.1 ms in RAM


def test_alias_and_wikilink_subgraph_injection(sample_vault: Path, sample_lancedb: Path) -> None:
    g = GraphFastPath(Layer2Config())
    g.rebuild(vault_path=str(sample_vault), lancedb_path=str(sample_lancedb))

    # Exact alias match ("ShopBox") -> Direct Bypass + wikilink neighbor hint to deployment_runbook
    res = g.lookup("check ShopBox escalation pipeline")
    assert res.direct_bypass is True
    assert any(c.target == "engineering/shopbox_arch.md" for c in res.obsidian_targets)
    assert any("deployment_runbook.md" in h for h in res.subgraph_hints)

    # Folder-level / tag-only ambiguous match -> Subgraph Context Injection (not bypass)
    res_hint = g.lookup("show devops checklist for containers")
    assert res_hint.direct_bypass is False
    assert any("deployment_runbook" in h for h in res_hint.subgraph_hints)


def test_live_schema_update_zero_retraining(sample_vault: Path, sample_lancedb: Path) -> None:
    """Renaming or adding a note updates the live graph & allowlist immediately."""
    g = GraphFastPath(Layer2Config())
    g.rebuild(vault_path=str(sample_vault), lancedb_path=str(sample_lancedb))
    assert g.lookup("check WidgetX99 specs").direct_bypass is False

    # Add a brand new note on disk and refresh
    (sample_vault / "engineering" / "widget_x99.md").write_text(
        "---\naliases: [WidgetX99]\n---\n# WidgetX99 Spec\n",
        encoding="utf-8",
    )
    g.rebuild(vault_path=str(sample_vault), lancedb_path=str(sample_lancedb))
    res = g.lookup("check WidgetX99 specs")
    assert res.direct_bypass is True
    assert any(c.target == "engineering/widget_x99.md" for c in res.obsidian_targets)
