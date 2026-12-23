# Copyright (C) 2026 IronBench Software, LLC
# SPDX-License-Identifier: AGPL-3.0-only

"""Shared pytest fixtures: isolated Obsidian vault + LanceDB tables + configs."""
from __future__ import annotations

from pathlib import Path
from typing import Dict
import lancedb
import numpy as np
import pytest

from switchboard.config import (
    ExplicitEdgeConfig,
    Layer1Config,
    Layer2Config,
    Layer3Config,
    SwitchboardConfig,
)
from switchboard.encoders import HashedNgramFallbackEncoder, LexicalInteractionCrossEncoder
from switchboard.engine import CognitiveSwitchboard


@pytest.fixture
def sample_vault(tmp_path: Path) -> Path:
    vault = tmp_path / "vault"
    (vault / "finances").mkdir(parents=True)
    (vault / "medical").mkdir(parents=True)
    (vault / "engineering").mkdir(parents=True)
    (vault / "hvac").mkdir(parents=True)

    (vault / "finances" / "q4_budget.md").write_text(
        "---\n"
        "aliases: [Q4 Budget, quarterly cashflow]\n"
        "tags: [finance, confidential]\n"
        "---\n"
        "# Q4 Financial Projections\n"
        "Payroll, operating expenses, and tax reserve allocations.\n",
        encoding="utf-8",
    )
    (vault / "medical" / "lab_results.md").write_text(
        "---\n"
        "aliases: [blood panel, annual physical]\n"
        "tags: [health, hipaa]\n"
        "---\n"
        "# Annual Physical Lab Panel\n"
        "Cholesterol, blood pressure, and doctor follow-up notes.\n",
        encoding="utf-8",
    )
    (vault / "engineering" / "shopbox_arch.md").write_text(
        "---\n"
        "aliases: [ShopBox, SB Arch]\n"
        "tags: [architecture, backend]\n"
        "---\n"
        "# ShopBox Architecture\n"
        "Links to [[deployment_runbook]] and ticket escalation pipeline.\n",
        encoding="utf-8",
    )
    (vault / "engineering" / "deployment_runbook.md").write_text(
        "---\n"
        "aliases: [deploy guide, prod rollout]\n"
        "tags: [devops, runbook]\n"
        "---\n"
        "# Production Deployment Runbook\n"
        "Steps for rolling out containers, health checks, and rollback procedures.\n",
        encoding="utf-8",
    )
    (vault / "hvac" / "field_notes.md").write_text(
        "---\n"
        "aliases: [HVAC Field Notes, sizing tips]\n"
        "tags: [hvac, field]\n"
        "---\n"
        "# HVAC Field Notes\n"
        "Practical notes on heat pump sizing, latent cooling load, and ductwork static pressure.\n",
        encoding="utf-8",
    )
    return vault


@pytest.fixture
def sample_lancedb(tmp_path: Path) -> Path:
    db_dir = tmp_path / "lancedb"
    db = lancedb.connect(str(db_dir))
    vec = np.zeros(8, dtype=np.float32).tolist()
    db.create_table(
        "acca_rules",
        data=[{"id": 1, "rule_code": "MS-101", "topic": "heat pump sizing", "vector": vec}],
    )
    db.create_table(
        "support_tickets",
        data=[{"id": 1, "ticket_id": "SB-42", "status": "open", "vector": vec}],
    )
    return db_dir


@pytest.fixture
def extra_db_schemas() -> Dict[str, Dict]:
    return {
        "acca_rules": {
            "description": "ACCA Manual J and Manual S HVAC load calculation and heat pump equipment sizing rules and cooling capacity tables",
            "columns": ["rule_code", "equipment_type", "btu_limit", "latent_factor"],
            "aliases": ["hvac standards", "manual s rules"],
        },
        "support_tickets": {
            "description": "Customer support tickets, bug reports, escalation SLAs, and ShopBox incident history",
            "columns": ["ticket_id", "customer", "priority", "resolution"],
            "aliases": ["helpdesk tickets", "incidents"],
        },
        "parts_catalog": {
            "description": "Industrial HVAC compressor, evaporator coil, and refrigerant part numbers and pricing",
            "columns": ["sku", "manufacturer", "tonnage", "unit_price"],
            "aliases": ["part numbers", "equipment catalog"],
        },
    }


@pytest.fixture
def sample_config(sample_vault: Path, sample_lancedb: Path, tmp_path: Path) -> SwitchboardConfig:
    return SwitchboardConfig(
        vault_path=str(sample_vault),
        lancedb_path=str(sample_lancedb),
        few_shot_db_path=str(tmp_path / "few_shot_cache"),
        model_cache_dir=str(tmp_path / "empty_models"),
        layer1=Layer1Config(
            private_folders=["/finances", "/medical"],
            private_tags=["#confidential", "#hipaa"],
            session_budget_usd=2.50,
            turn_budget_usd=0.75,
            max_vram_utilization=0.90,
            max_queue_depth=4,
        ),
        layer2=Layer2Config(
            direct_bypass_confidence=0.88,
            explicit_edges=[
                ExplicitEdgeConfig(
                    source="Manual S",
                    relation="requires",
                    target_type="vectordb",
                    target="acca_rules",
                    confidence=0.95,
                ),
            ],
        ),
        layer3=Layer3Config(
            obsidian_threshold=0.14,
            vectordb_threshold=0.14,
            tie_margin=0.05,
            few_shot_threshold=0.80,
            allow_network_download=False,
        ),
    )


@pytest.fixture
def fast_switchboard(sample_config: SwitchboardConfig, extra_db_schemas: Dict) -> CognitiveSwitchboard:
    return CognitiveSwitchboard(
        config=sample_config,
        bi_encoder=HashedNgramFallbackEncoder(dim=384),
        cross_encoder=LexicalInteractionCrossEncoder(),
        vram_probe=lambda: 0.25,
        extra_db_schemas=extra_db_schemas,
    )
