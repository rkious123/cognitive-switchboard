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

"""Layer 3: CPU-Side Split-Head Semantic Router (5–35 ms, ONNX INT8).

Architecture highlights from the Cognitive Switchboard Blueprint:
  - Single shared CPU encoder embeds the short query ONCE (~3-15 ms INT8)
  - Two tiny, isolated scoring heads run in parallel on that single vector (<1 ms):
      1. ObsidianPathHead (vault folders, notes, aliases, tags)
      2. VectorDBCollectionHead (structured DB tables & schemas)
  - Hybrid queries naturally trigger BOTH stores when both heads clear thresholds
  - Optional Cross-Encoder Tie-Breaker wakes ONLY when top 3-5 finalists tie
  - Verified Few-Shot Cache personalizes routes without weight fine-tuning
  - Short-Input Discipline strips conversation history and caps query + hint length
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import Layer3Config
from .encoders import (
    BiEncoderProtocol,
    CrossEncoderProtocol,
    HashedNgramFallbackEncoder,
    LexicalInteractionCrossEncoder,
    OnnxInt8BiEncoder,
    OnnxInt8CrossEncoder,
    download_onnx_assets,
    find_local_onnx_assets,
)
from .few_shot_cache import VerifiedFewShotCache
from .layer2_graph import DestinationSchema
from .types import GraphFastPathResult, Layer3Result, ScoredCandidate


class IsolatedScoringHead:
    """Lightweight isolated vector head for one store (Obsidian OR Vector DB).

    Stores pre-computed L2-normalized embeddings of live destination schemas.
    Updating folders or tables simply re-embeds the changed schema descriptions
    with zero off-site training.
    """

    def __init__(self, store_name: str, threshold: float) -> None:
        self.store_name = store_name
        self.threshold = threshold
        self._targets: List[str] = []
        self._descriptions: List[str] = []
        self._matrix: Optional[np.ndarray] = None  # shape (M, D)

    def fit_schemas(
        self,
        schemas: Dict[str, DestinationSchema],
        encoder: BiEncoderProtocol,
    ) -> int:
        self._targets = sorted(schemas.keys())
        self._descriptions = [schemas[t].description for t in self._targets]
        if not self._descriptions:
            self._matrix = None
            return 0
        self._matrix = encoder.encode(self._descriptions)
        return len(self._targets)

    def score(self, query_vec: np.ndarray, top_k: int = 5) -> List[ScoredCandidate]:
        """Score query vector strictly against this store's live schemas (<0.2 ms)."""
        if self._matrix is None or not self._targets:
            return []
        sims = self._matrix @ query_vec  # (M,)
        k = min(top_k, len(self._targets))
        if k < len(self._targets):
            top_idx = np.argpartition(-sims, k - 1)[:k]
            top_idx = top_idx[np.argsort(-sims[top_idx])]
        else:
            top_idx = np.argsort(-sims)

        out: List[ScoredCandidate] = []
        for idx in top_idx:
            i = int(idx)
            out.append(
                ScoredCandidate(
                    target=self._targets[i],
                    store=self.store_name,
                    score=round(float(sims[i]), 4),
                    source="bi_encoder",
                    description=self._descriptions[i],
                )
            )
        return out

    def description_for(self, target: str) -> str:
        try:
            idx = self._targets.index(target)
            return self._descriptions[idx]
        except ValueError:
            return target

    @property
    def size(self) -> int:
        return len(self._targets)


class SplitHeadSemanticRouter:
    """Layer 3 router: 1 shared CPU encoder -> 2 isolated parallel scoring heads."""

    def __init__(
        self,
        config: Layer3Config,
        model_cache_dir: str,
        few_shot_db_path: str,
        bi_encoder: Optional[BiEncoderProtocol] = None,
        cross_encoder: Optional[CrossEncoderProtocol] = None,
    ) -> None:
        self.config = config
        self.model_cache_dir = model_cache_dir

        self.bi_encoder: BiEncoderProtocol = bi_encoder or self._init_bi_encoder()
        self.cross_encoder: Optional[CrossEncoderProtocol] = (
            cross_encoder if cross_encoder is not None else self._init_cross_encoder()
        )

        self.obsidian_head = IsolatedScoringHead(
            store_name="obsidian",
            threshold=config.obsidian_threshold,
        )
        self.vectordb_head = IsolatedScoringHead(
            store_name="vectordb",
            threshold=config.vectordb_threshold,
        )
        self.few_shot_cache = VerifiedFewShotCache(
            db_path=few_shot_db_path,
            dim=self.bi_encoder.dim,
        )

    def _init_bi_encoder(self) -> BiEncoderProtocol:
        assets = find_local_onnx_assets(
            self.config.encoder_repo,
            self.config.encoder_onnx_file,
            self.model_cache_dir,
        )
        if assets is None and self.config.allow_network_download:
            try:
                assets = download_onnx_assets(
                    self.config.encoder_repo,
                    self.config.encoder_onnx_file,
                    self.model_cache_dir,
                )
            except Exception:
                assets = None

        if assets is not None:
            model_path, tok_path = assets
            return OnnxInt8BiEncoder(
                model_path=model_path,
                tokenizer_path=tok_path,
                cpu_threads=self.config.cpu_threads,
                max_length=self.config.max_input_tokens,
            )
        return HashedNgramFallbackEncoder(dim=384)

    def _init_cross_encoder(self) -> Optional[CrossEncoderProtocol]:
        if not self.config.enable_cross_encoder:
            return None
        assets = find_local_onnx_assets(
            self.config.cross_encoder_repo,
            self.config.cross_encoder_onnx_file,
            self.model_cache_dir,
        )
        if assets is None and self.config.allow_network_download:
            try:
                assets = download_onnx_assets(
                    self.config.cross_encoder_repo,
                    self.config.cross_encoder_onnx_file,
                    self.model_cache_dir,
                )
            except Exception:
                assets = None

        if assets is not None:
            model_path, tok_path = assets
            return OnnxInt8CrossEncoder(
                model_path=model_path,
                tokenizer_path=tok_path,
                cpu_threads=self.config.cpu_threads,
            )
        return LexicalInteractionCrossEncoder()

    def sync_schemas(
        self,
        obsidian_schemas: Dict[str, DestinationSchema],
        vectordb_schemas: Dict[str, DestinationSchema],
    ) -> Tuple[int, int]:
        """Embed live vault and DB schemas directly—zero retraining needed."""
        n_obs = self.obsidian_head.fit_schemas(obsidian_schemas, self.bi_encoder)
        n_vdb = self.vectordb_head.fit_schemas(vectordb_schemas, self.bi_encoder)
        return n_obs, n_vdb

    def prepare_short_input(
        self,
        raw_query: str,
        layer2_result: Optional[GraphFastPathResult] = None,
    ) -> str:
        """Short-Input Discipline: raw user query + compact Layer 2 hints ONLY.

        Never ingests full conversation history so CPU attention stays sub-35 ms.
        """
        # Strip any accidental multi-turn transcript markers if passed in
        clean_q = " ".join(raw_query.strip().split())
        hint_budget = min(120, self.config.max_input_chars // 3)
        q_budget = self.config.max_input_chars - hint_budget - 12

        if len(clean_q) > q_budget:
            clean_q = clean_q[:q_budget].rstrip()

        hint_text = layer2_result.hint_sheet(max_chars=hint_budget) if layer2_result else ""
        if hint_text:
            combined = f"{clean_q} | hints: {hint_text}"
        else:
            combined = clean_q

        return combined[: self.config.max_input_chars]

    def _is_tied(self, candidates: List[ScoredCandidate]) -> bool:
        if len(candidates) < 2:
            return False
        top = candidates[0].score
        runner_up = candidates[1].score
        return (top - runner_up) <= self.config.tie_margin

    def _apply_cross_encoder(
        self,
        short_input: str,
        candidates: List[ScoredCandidate],
    ) -> Tuple[List[ScoredCandidate], float]:
        if not self.cross_encoder or len(candidates) < 2:
            return candidates, 0.0
        finalists = candidates[: self.config.tie_top_k]
        t0 = time.perf_counter()
        ce_scores = self.cross_encoder.score_pairs(
            short_input, [c.description or c.target for c in finalists]
        )
        ce_ms = (time.perf_counter() - t0) * 1000.0

        rescored: List[ScoredCandidate] = []
        for cand, ce_sc in zip(finalists, ce_scores):
            # Blend bi-encoder cosine score + joint cross-encoder precision score
            blended = round(0.45 * cand.score + 0.55 * float(ce_sc), 4)
            rescored.append(
                ScoredCandidate(
                    target=cand.target,
                    store=cand.store,
                    score=blended,
                    source="cross_encoder",
                    description=cand.description,
                )
            )
        rescored.sort(key=lambda c: c.score, reverse=True)
        return rescored + candidates[self.config.tie_top_k :], ce_ms

    def route(
        self,
        raw_query: str,
        layer2_result: Optional[GraphFastPathResult] = None,
    ) -> Layer3Result:
        """Run shared CPU encoder once, then score both isolated heads + few-shot cache."""
        t_total = time.perf_counter()
        short_input = self.prepare_short_input(raw_query, layer2_result)

        # 1. Single shared CPU bi-encoder pass
        t_enc = time.perf_counter()
        q_vec = self.bi_encoder.encode([short_input])[0]
        encode_ms = (time.perf_counter() - t_enc) * 1000.0

        # 2. Both isolated heads + Verified Few-Shot Cache score the SAME embedding
        t_score = time.perf_counter()
        obs_cands = self.obsidian_head.score(q_vec, top_k=5)
        vdb_cands = self.vectordb_head.score(q_vec, top_k=5)
        few_shot_hits = self.few_shot_cache.search(
            q_vec,
            threshold=self.config.few_shot_threshold,
            top_k=2,
        )

        used_few_shot = False
        few_shot_id: Optional[str] = None
        if few_shot_hits:
            best_entry, sim = few_shot_hits[0]
            used_few_shot = True
            few_shot_id = best_entry.entry_id
            obs_cands = self._boost_from_few_shot(
                obs_cands, best_entry.obsidian_paths, "obsidian", sim
            )
            vdb_cands = self._boost_from_few_shot(
                vdb_cands, best_entry.vectordb_collections, "vectordb", sim
            )

        # Add modest bonus for Layer 2 subgraph partial hits (non-bypass hints)
        if layer2_result:
            obs_cands = self._merge_layer2_hints(obs_cands, layer2_result.obsidian_targets)
            vdb_cands = self._merge_layer2_hints(vdb_cands, layer2_result.vectordb_targets)

        score_ms = (time.perf_counter() - t_score) * 1000.0

        # 3. Optional Cross-Encoder Tie-Breaker (ONLY if top candidates are nearly tied)
        used_ce = False
        ce_ms = 0.0
        if self.cross_encoder is not None:
            if obs_cands and obs_cands[0].score >= (self.config.obsidian_threshold - 0.12) and self._is_tied(obs_cands):
                obs_cands, dt_obs = self._apply_cross_encoder(short_input, obs_cands)
                ce_ms += dt_obs
                used_ce = True
            if vdb_cands and vdb_cands[0].score >= (self.config.vectordb_threshold - 0.12) and self._is_tied(vdb_cands):
                vdb_cands, dt_vdb = self._apply_cross_encoder(short_input, vdb_cands)
                ce_ms += dt_vdb
                used_ce = True

        # Filter to winners clearing each isolated head's threshold
        obs_winners = [c for c in obs_cands if c.score >= self.config.obsidian_threshold]
        vdb_winners = [c for c in vdb_cands if c.score >= self.config.vectordb_threshold]

        total_ms = (time.perf_counter() - t_total) * 1000.0
        return Layer3Result(
            obsidian_candidates=obs_winners[:3],
            vectordb_candidates=vdb_winners[:3],
            used_cross_encoder=used_ce,
            used_few_shot_cache=used_few_shot,
            few_shot_match_id=few_shot_id,
            truncated_input=short_input,
            encode_ms=round(encode_ms, 4),
            score_ms=round(score_ms, 4),
            cross_encoder_ms=round(ce_ms, 4),
            total_ms=round(total_ms, 4),
        )

    def _boost_from_few_shot(
        self,
        candidates: List[ScoredCandidate],
        approved_targets: List[str],
        store: str,
        cache_sim: float,
    ) -> List[ScoredCandidate]:
        if not approved_targets:
            return candidates
        by_target = {c.target: c for c in candidates}
        head = self.obsidian_head if store == "obsidian" else self.vectordb_head
        for target in approved_targets:
            if target in by_target:
                old = by_target[target]
                boosted = min(1.0, round(max(old.score + self.config.few_shot_boost, cache_sim), 4))
                by_target[target] = ScoredCandidate(
                    target=target,
                    store=store,
                    score=boosted,
                    source="few_shot",
                    description=old.description,
                )
            else:
                by_target[target] = ScoredCandidate(
                    target=target,
                    store=store,
                    score=round(cache_sim, 4),
                    source="few_shot",
                    description=head.description_for(target),
                )
        return sorted(by_target.values(), key=lambda c: c.score, reverse=True)

    @staticmethod
    def _merge_layer2_hints(
        candidates: List[ScoredCandidate],
        hints: List[ScoredCandidate],
    ) -> List[ScoredCandidate]:
        if not hints:
            return candidates
        by_target = {c.target: c for c in candidates}
        for h in hints:
            if h.target in by_target:
                old = by_target[h.target]
                by_target[h.target] = ScoredCandidate(
                    target=old.target,
                    store=old.store,
                    score=min(1.0, round(old.score + 0.08, 4)),
                    source=old.source,
                    description=old.description,
                )
        return sorted(by_target.values(), key=lambda c: c.score, reverse=True)

    def approve_few_shot(
        self,
        query: str,
        obsidian_paths: Optional[List[str]] = None,
        vectordb_collections: Optional[List[str]] = None,
        store: str = "obsidian",
        approved_by: str = "human",
        retried: bool = False,
        notes: str = "",
    ):
        short_q = self.prepare_short_input(query)
        q_vec = self.bi_encoder.encode([short_q])[0]
        return self.few_shot_cache.approve_route(
            query=short_q,
            vector=q_vec,
            obsidian_paths=obsidian_paths,
            vectordb_collections=vectordb_collections,
            store=store,
            approved_by=approved_by,
            retried=retried,
            notes=notes,
        )
