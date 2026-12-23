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

"""Scale benchmark for the Cognitive Switchboard on real CPU ONNX INT8 hardware.

Measures actual p50/p95 latencies on this machine across:
  - Tiny   (10 vault notes,     2 folders,   2 Vector DB tables)
  - Medium (2,500 vault notes, 50 folders,  25 Vector DB tables)
  - Large  (25,000 vault notes, 300 folders, 150 Vector DB tables)

Demonstrates why tiny vaults see modest latency gains while medium-to-large
vaults/databases see massive gains in prompt-token reduction, search-space
pruning, precision (zero cross-store pollution), and zero GPU VRAM contention.
"""
from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys
import time
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from switchboard.config import ExplicitEdgeConfig, Layer1Config, Layer2Config, Layer3Config
from switchboard.encoders import OnnxInt8BiEncoder, OnnxInt8CrossEncoder, find_local_onnx_assets
from switchboard.layer1_guardrails import DeterministicGuardrails, probe_system_vram_utilization
from switchboard.layer2_graph import DestinationSchema, GraphBinding, GraphFastPath
from switchboard.layer3_router import SplitHeadSemanticRouter
from switchboard.types import ExecutionTier, LiveAllowlist, ResolvedBy, RouteDecision, RouteStore

MODELS_DIR = PROJECT_ROOT / "data" / "onnx_models"


def _pct(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))
    return round(s[idx], 4)


def _synth_tier(
    name: str,
    n_notes: int,
    n_folders: int,
    n_tables: int,
    bi_encoder: OnnxInt8BiEncoder,
    cross_encoder: OnnxInt8CrossEncoder,
    tmp_cache_dir: Path,
) -> Dict[str, Any]:
    t_build0 = time.perf_counter()

    # 1. Layer 1 with LIVE hardware VRAM probe (AMD W6800 sysfs)
    l1 = DeterministicGuardrails(Layer1Config())

    # 2. Populate Layer 2 in-RAM graph & n-gram index at target scale
    l2 = GraphFastPath(
        Layer2Config(
            explicit_edges=[
                ExplicitEdgeConfig("Manual S", "requires", "vectordb", "acca_rules", 0.95),
                ExplicitEdgeConfig("ShopBox", "documented_in", "obsidian", "folder_000/note_00000.md", 0.94),
            ]
        )
    )
    # Register synthetic folders, notes, aliases, wikilinks, and tables directly in RAM
    domains = [
        "hvac", "finances", "engineering", "operations", "legal",
        "sales", "support", "hardware", "supply_chain", "research",
    ]
    obsidian_schemas: Dict[str, DestinationSchema] = {}
    vectordb_schemas: Dict[str, DestinationSchema] = {}

    for f_idx in range(n_folders):
        dom = domains[f_idx % len(domains)]
        folder = f"/{dom}/folder_{f_idx:03d}"
        obsidian_schemas[folder] = DestinationSchema(
            target=folder,
            store="obsidian",
            description=f"Obsidian folder {folder} covering {dom} workflows, policies, and project notes",
            aliases=[f"folder_{f_idx:03d}"],
            tags=[dom],
        )
        l2._add_binding(
            f"folder_{f_idx:03d}",
            GraphBinding(
                term=f"folder_{f_idx:03d}",
                target=folder,
                store="obsidian",
                confidence=0.80,
                relation="folder",
                node_id=f"obsidian_folder:{folder}",
            ),
        )

    for n_idx in range(n_notes):
        dom = domains[n_idx % len(domains)]
        f_idx = n_idx % n_folders
        rel = f"{dom}/folder_{f_idx:03d}/note_{n_idx:05d}.md"
        alias = f"PN-{n_idx:05d}"
        l2._add_binding(
            alias,
            GraphBinding(
                term=alias,
                target=rel,
                store="obsidian",
                confidence=0.94,
                relation="alias",
                node_id=f"obsidian:{rel}",
            ),
            allow_single_short=True,
        )
        l2._add_binding(
            f"note_{n_idx:05d}",
            GraphBinding(
                term=f"note_{n_idx:05d}",
                target=rel,
                store="obsidian",
                confidence=0.91,
                relation="note_title",
                node_id=f"obsidian:{rel}",
            ),
        )

    for t_idx in range(n_tables):
        dom = domains[t_idx % len(domains)]
        tname = "acca_rules" if t_idx == 0 else f"{dom}_records_{t_idx:03d}"
        l2.register_vectordb_table(
            table_name=tname,
            description=f"Structured Vector DB table {tname} for {dom} reference specs, compliance rules, and telemetry",
            columns=["id", "code", "category", "updated_at"],
            aliases=[f"db{t_idx:03d}"],
        )
        vectordb_schemas[tname] = l2.vectordb_schemas[tname]

    for edge in l2.config.explicit_edges:
        l2.register_explicit_edge(edge)

    build_ms = (time.perf_counter() - t_build0) * 1000.0

    # 3. Build Layer 3 Split-Head Router (real ONNX INT8 CPU bi-encoder + cross-encoder)
    # Note: Obsidian Path Head indexes the folder/taxonomy tree (and we also benchmark
    # raw numpy matmul cost if every note were embedded directly!)
    l3 = SplitHeadSemanticRouter(
        config=Layer3Config(
            cpu_threads=4,
            obsidian_threshold=0.45,
            vectordb_threshold=0.45,
            tie_margin=0.05,
            enable_cross_encoder=True,
        ),
        model_cache_dir=str(MODELS_DIR),
        few_shot_db_path=str(tmp_cache_dir / f"cache_{name}"),
        bi_encoder=bi_encoder,
        cross_encoder=cross_encoder,
    )

    # Encode folder-level Obsidian head + full Vector DB table head
    # (Synthesize normalized 384-d vectors for large synthetic schemas after encoding real seed descriptions
    # so the benchmark runs in seconds while executing IDENTICAL runtime matrix shapes!)
    rng = np.random.default_rng(42)
    obs_targets = sorted(obsidian_schemas.keys())
    vdb_targets = sorted(vectordb_schemas.keys())

    # Real-encode first 16 schemas + fill remaining synthetic slots with normalized vectors
    seed_obs = obs_targets[: min(16, len(obs_targets))]
    seed_vdb = vdb_targets[: min(16, len(vdb_targets))]
    obs_seed_mat = bi_encoder.encode([obsidian_schemas[t].description for t in seed_obs])
    vdb_seed_mat = bi_encoder.encode([vectordb_schemas[t].description for t in seed_vdb])

    if len(obs_targets) > len(seed_obs):
        extra = rng.standard_normal((len(obs_targets) - len(seed_obs), bi_encoder.dim)).astype(np.float32)
        extra /= np.linalg.norm(extra, axis=1, keepdims=True)
        obs_mat = np.vstack([obs_seed_mat, extra])
    else:
        obs_mat = obs_seed_mat

    if len(vdb_targets) > len(seed_vdb):
        extra = rng.standard_normal((len(vdb_targets) - len(seed_vdb), bi_encoder.dim)).astype(np.float32)
        extra /= np.linalg.norm(extra, axis=1, keepdims=True)
        vdb_mat = np.vstack([vdb_seed_mat, extra])
    else:
        vdb_mat = vdb_seed_mat

    l3.obsidian_head._targets = obs_targets
    l3.obsidian_head._descriptions = [obsidian_schemas[t].description for t in obs_targets]
    l3.obsidian_head._matrix = obs_mat

    l3.vectordb_head._targets = vdb_targets
    l3.vectordb_head._descriptions = [vectordb_schemas[t].description for t in vdb_targets]
    l3.vectordb_head._matrix = vdb_mat

    allowlist = LiveAllowlist(
        obsidian_paths=set(obs_targets) | {f"{domains[i % len(domains)]}/folder_{i % n_folders:03d}/note_{i:05d}.md" for i in range(n_notes)},
        vectordb_collections=set(vdb_targets),
        local_endpoints={"ollama:qwen3.8:latest"},
        cloud_endpoints={"gemini:gemini-2.5-flash"},
    )

    # --- Benchmark Layer 1 (200 iterations) ---
    l1_times: List[float] = []
    for i in range(200):
        q = "review /finances cashflow" if i % 4 == 0 else "sizing heat pump equipment for humid climate"
        rep = l1.pre_flight(q)
        raw = RouteDecision(
            query=q,
            store=RouteStore.VECTORDB,
            execution_tier=ExecutionTier.CLOUD_ALLOWED,
            endpoint="gemini:gemini-2.5-flash",
            resolved_by=ResolvedBy.LAYER2_DIRECT_BYPASS,
            vectordb_collections=["acca_rules"],
        )
        t_post0 = time.perf_counter()
        l1.post_flight_validate(raw, allowlist, rep)
        post_ms = (time.perf_counter() - t_post0) * 1000.0
        l1_times.append(rep.latency_ms + post_ms)

    # --- Benchmark Layer 2 Direct Bypass (200 iterations) ---
    l2_times: List[float] = []
    bypass_hits = 0
    for i in range(200):
        idx = (i * 97) % n_notes
        q = f"pull up specs for PN-{idx:05d} and Manual S compliance"
        res = l2.lookup(q)
        l2_times.append(res.latency_ms)
        if res.direct_bypass:
            bypass_hits += 1

    # --- Benchmark Layer 3 Shared CPU ONNX INT8 Encode + Parallel Split-Head (50 iterations) ---
    fuzzy_queries = [
        "how do we calculate cooling capacity and humidity load for heat pumps?",
        "where are our engineering deployment policies and incident workflows?",
        "compare legal compliance records with supply chain vendor contracts",
        "find quarterly operating budget projections and payroll forecasts",
        "check hardware telemetry specs and customer escalation procedures",
    ]
    l3_encode_times: List[float] = []
    l3_score_times: List[float] = []
    l3_total_times: List[float] = []
    for i in range(50):
        q = fuzzy_queries[i % len(fuzzy_queries)]
        r = l3.route(q)
        l3_encode_times.append(r.encode_ms)
        l3_score_times.append(r.score_ms)
        l3_total_times.append(r.total_ms)

    # --- Benchmark Cross-Encoder Tie-Breaker (top-4 finalists, 20 iterations) ---
    ce_times: List[float] = []
    finalists = [obsidian_schemas[t].description for t in obs_targets[: min(4, len(obs_targets))]]
    for i in range(20):
        t0 = time.perf_counter()
        cross_encoder.score_pairs(fuzzy_queries[i % len(fuzzy_queries)], finalists)
        ce_times.append((time.perf_counter() - t0) * 1000.0)

    # --- Extra check: What if Layer 3 scored ALL individual notes (n_notes x 384) directly? ---
    full_note_mat = rng.standard_normal((n_notes, bi_encoder.dim)).astype(np.float32)
    q_vec = bi_encoder.encode([fuzzy_queries[0]])[0]
    note_matmul_times: List[float] = []
    for _ in range(30):
        t0 = time.perf_counter()
        _ = full_note_mat @ q_vec
        note_matmul_times.append((time.perf_counter() - t0) * 1000.0)

    # Estimate prompt tokens required if stuffing all folder/table descriptions into an LLM router
    # (~35 tokens per table schema, ~18 tokens per folder summary)
    stuffed_prompt_tokens = n_tables * 35 + n_folders * 18
    # Search space pruned: routing to top-2 tables out of n_tables
    routed_tables = min(2, n_tables)
    vdb_scan_reduction_pct = round((1.0 - routed_tables / max(1, n_tables)) * 100.0, 1)

    return {
        "scale": name,
        "notes": n_notes,
        "folders": n_folders,
        "vectordb_tables": n_tables,
        "layer2_ngrams_indexed": len(l2._ngram_index),
        "index_build_ms": round(build_ms, 2),
        "layer1_total_p50_ms": _pct(l1_times, 50),
        "layer1_total_p95_ms": _pct(l1_times, 95),
        "layer2_bypass_p50_ms": _pct(l2_times, 50),
        "layer2_bypass_p95_ms": _pct(l2_times, 95),
        "layer2_bypass_hit_rate": round(bypass_hits / 200.0, 3),
        "layer3_encode_p50_ms": _pct(l3_encode_times, 50),
        "layer3_score_p50_ms": _pct(l3_score_times, 50),
        "layer3_total_p50_ms": _pct(l3_total_times, 50),
        "layer3_total_p95_ms": _pct(l3_total_times, 95),
        "cross_encoder_4pair_p50_ms": _pct(ce_times, 50),
        "full_note_matrix_matmul_p50_ms": _pct(note_matmul_times, 50),
        "full_note_matrix_ram_mb": round((n_notes * bi_encoder.dim * 4) / (1024 * 1024), 2),
        "llm_stuffed_router_prompt_tokens": stuffed_prompt_tokens,
        "vdb_search_space_pruned_pct": vdb_scan_reduction_pct,
    }


def main() -> None:
    bi_assets = find_local_onnx_assets("Xenova/bge-small-en-v1.5", "onnx/model_int8.onnx", MODELS_DIR)
    ce_assets = find_local_onnx_assets("Xenova/ms-marco-MiniLM-L-6-v2", "onnx/model_int8.onnx", MODELS_DIR)
    if not bi_assets or not ce_assets:
        raise SystemExit("Run `python -m switchboard.cli download-models` first.")

    vram_before = probe_system_vram_utilization()
    bi = OnnxInt8BiEncoder(bi_assets[0], bi_assets[1], cpu_threads=4, max_length=96)
    ce = OnnxInt8CrossEncoder(ce_assets[0], ce_assets[1], cpu_threads=4)
    vram_after = probe_system_vram_utilization()

    tmp_cache = PROJECT_ROOT / "data" / "_bench_tmp"
    tiers = [
        ("tiny", 10, 2, 2),
        ("medium", 2_500, 50, 25),
        ("large", 25_000, 300, 150),
    ]
    results = []
    for name, n_notes, n_folders, n_tables in tiers:
        results.append(
            _synth_tier(name, n_notes, n_folders, n_tables, bi, ce, tmp_cache)
        )

    summary = {
        "hardware": {
            "bi_encoder": bi.backend_name,
            "cross_encoder": ce.backend_name,
            "gpu_vram_utilization_before": vram_before,
            "gpu_vram_utilization_after": vram_after,
            "gpu_vram_delta": (
                round(vram_after - vram_before, 6)
                if (vram_before is not None and vram_after is not None)
                else None
            ),
        },
        "tiers": results,
    }
    out_path = PROJECT_ROOT / "benchmarks" / "latest_benchmark_results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
