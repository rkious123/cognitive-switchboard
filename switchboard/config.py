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

"""Configuration loader for the Cognitive Switchboard."""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any, Dict, List
import yaml


@dataclass
class ExplicitEdgeConfig:
    source: str
    relation: str
    target_type: str  # "obsidian" | "vectordb"
    target: str
    confidence: float = 0.92


@dataclass
class Layer1Config:
    global_air_gap: bool = False
    private_folders: List[str] = field(
        default_factory=lambda: ["/finances", "/medical", "/legal", "/private"]
    )
    private_tags: List[str] = field(
        default_factory=lambda: ["#confidential", "#private", "#airgap", "#hipaa", "#pii"]
    )
    air_gap_regexes: List[str] = field(
        default_factory=lambda: [
            r"(?i)\b(ssn|social security|routing number|account number|tax return|medical record)\b",
            r"(?i)\b(sk-[a-z0-9]{16,}|AIza[0-9A-Za-z\-_]{20,})\b",
        ]
    )
    session_budget_usd: float = 2.50
    turn_budget_usd: float = 0.75
    max_vram_utilization: float = 0.90
    max_queue_depth: int = 8
    local_endpoints: List[str] = field(
        default_factory=lambda: ["ollama:qwen3.8:latest", "ollama:qwen2.5-coder:14b"]
    )
    cloud_endpoints: List[str] = field(
        default_factory=lambda: ["gemini:gemini-2.5-flash"]
    )
    default_local_endpoint: str = "ollama:qwen3.8:latest"
    default_cloud_endpoint: str = "gemini:gemini-2.5-flash"


@dataclass
class Layer2Config:
    max_ngram: int = 3
    direct_bypass_confidence: float = 0.88
    subgraph_hop_depth: int = 1
    max_hint_nodes: int = 6
    explicit_edges: List[ExplicitEdgeConfig] = field(default_factory=list)


@dataclass
class Layer3Config:
    encoder_repo: str = "Xenova/bge-small-en-v1.5"
    encoder_onnx_file: str = "onnx/model_int8.onnx"
    cross_encoder_repo: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    cross_encoder_onnx_file: str = "onnx/model_int8.onnx"
    enable_cross_encoder: bool = False  # Opt-in for ties across near-duplicate schemas
    cpu_threads: int = 4
    max_input_chars: int = 320
    max_input_tokens: int = 96
    obsidian_threshold: float = 0.42
    vectordb_threshold: float = 0.42
    tie_margin: float = 0.04
    tie_top_k: int = 4
    few_shot_threshold: float = 0.82
    few_shot_boost: float = 0.18
    allow_network_download: bool = False
    folder_only_layer3: bool = False


@dataclass
class SwitchboardConfig:
    vault_path: str = "./vault"
    lancedb_path: str = "./data/lancedb"
    few_shot_db_path: str = "./data/switchboard_cache"
    model_cache_dir: str = "./data/onnx_models"
    shadow_mode: bool = False
    layer1: Layer1Config = field(default_factory=Layer1Config)
    layer2: Layer2Config = field(default_factory=Layer2Config)
    layer3: Layer3Config = field(default_factory=Layer3Config)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SwitchboardConfig":
        l1_raw = data.get("layer1") or {}
        l2_raw = dict(data.get("layer2") or {})
        edges_raw = l2_raw.pop("explicit_edges", []) or []
        edges = [
            e if isinstance(e, ExplicitEdgeConfig) else ExplicitEdgeConfig(**e)
            for e in edges_raw
        ]
        l3_raw = data.get("layer3") or {}
        return cls(
            vault_path=data.get("vault_path", cls.vault_path),
            lancedb_path=data.get("lancedb_path", cls.lancedb_path),
            few_shot_db_path=data.get("few_shot_db_path", cls.few_shot_db_path),
            model_cache_dir=data.get("model_cache_dir", cls.model_cache_dir),
            shadow_mode=bool(data.get("shadow_mode", False)),
            layer1=Layer1Config(**l1_raw),
            layer2=Layer2Config(explicit_edges=edges, **l2_raw),
            layer3=Layer3Config(**l3_raw),
        )

    @classmethod
    def from_yaml(cls, path: str | os.PathLike[str]) -> "SwitchboardConfig":
        p = Path(path)
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        return cls.from_dict(raw)
