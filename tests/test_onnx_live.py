"""Live ONNX INT8 CPU integration tests (runs when ONNX weights are present)."""
from __future__ import annotations

from pathlib import Path
import pytest

from switchboard.config import (
    ExplicitEdgeConfig,
    Layer1Config,
    Layer2Config,
    Layer3Config,
    SwitchboardConfig,
)
from switchboard.encoders import find_local_onnx_assets
from switchboard.engine import CognitiveSwitchboard
from switchboard.types import ExecutionTier, RouteStore

PROJECT_MODELS_DIR = Path(__file__).resolve().parent.parent / "data" / "onnx_models"


@pytest.mark.skipif(
    find_local_onnx_assets("Xenova/bge-small-en-v1.5", "onnx/model_int8.onnx", PROJECT_MODELS_DIR)
    is None,
    reason="ONNX INT8 weights not downloaded yet (run `switchboard download-models`)",
)
def test_live_onnx_int8_cpu_semantic_routing_and_latency(
    sample_vault: Path,
    sample_lancedb: Path,
    extra_db_schemas: dict,
    tmp_path: Path,
) -> None:
    cfg = SwitchboardConfig(
        vault_path=str(sample_vault),
        lancedb_path=str(sample_lancedb),
        few_shot_db_path=str(tmp_path / "onnx_cache"),
        model_cache_dir=str(PROJECT_MODELS_DIR),
        layer1=Layer1Config(private_folders=["/finances", "/medical"]),
        layer2=Layer2Config(
            explicit_edges=[
                ExplicitEdgeConfig("Manual S", "requires", "vectordb", "acca_rules", 0.95)
            ]
        ),
        layer3=Layer3Config(
            cpu_threads=4,
            obsidian_threshold=0.52,
            vectordb_threshold=0.52,
            enable_cross_encoder=True,
        ),
    )
    sb = CognitiveSwitchboard(cfg, extra_db_schemas=extra_db_schemas)
    assert "onnx-int8-cpu" in sb.layer3.bi_encoder.backend_name

    # Pure semantic query (no exact note filename or table name in query!)
    d_hvac = sb.route("how do I size a heat pump for high humidity cooling loads?")
    assert "acca_rules" in d_hvac.vectordb_collections
    assert d_hvac.total_latency_ms < 50.0  # Blueprint target: sub-50ms local routing!

    # Pure semantic private query (no '/medical' keyword, just 'cholesterol blood test')
    d_med = sb.route("where are my cholesterol and blood pressure results?", prefer_cloud=True)
    assert "medical/lab_results.md" in d_med.obsidian_paths
    # Layer 1 post-flight MUST detect /medical path and hard-lock LOCAL_ONLY!
    assert d_med.air_gapped is True
    assert d_med.execution_tier == ExecutionTier.LOCAL_ONLY
    assert d_med.endpoint.startswith("ollama:")
    assert d_med.total_latency_ms < 50.0

    # Hybrid semantic query hitting both Obsidian + Vector DB
    d_hybrid = sb.route("compare our field notes on static pressure with HVAC cooling load standards")
    assert d_hybrid.store in (RouteStore.HYBRID, RouteStore.OBSIDIAN, RouteStore.VECTORDB)
    assert d_hybrid.total_latency_ms < 50.0
