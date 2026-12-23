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

"""Verified Few-Shot Cache backed by LanceDB + in-RAM cosine matrix.

Instead of fine-tuning router weights overnight (which causes drift and weight
poisoning on messy personal notes), Layer 3 personalizes to user habits via a
rolling, human-approved local vector cache. Every entry can be inspected or
deleted instantaneously.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import datetime as dt
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import uuid

import numpy as np


@dataclass
class VerifiedRouteEntry:
    entry_id: str
    query: str
    obsidian_paths: List[str]
    vectordb_collections: List[str]
    store: str
    approved_by: str
    created_at: str
    retried: bool = False
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class VerifiedFewShotCache:
    """Persistent LanceDB cache with an in-RAM L2-normalized vector index."""

    TABLE_NAME = "verified_few_shot_routes"

    def __init__(self, db_path: str | os.PathLike[str], dim: int = 384) -> None:
        self.db_path = Path(db_path)
        self.db_path.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self._entries: List[VerifiedRouteEntry] = []
        self._vectors: Optional[np.ndarray] = None
        self._db = None
        self._table = None
        self._load_from_disk()

    def _connect(self):
        if self._db is None:
            import lancedb

            self._db = lancedb.connect(str(self.db_path))
        return self._db

    def _table_exists(self) -> bool:
        db = self._connect()
        raw = db.list_tables()
        names = list(raw.tables) if hasattr(raw, "tables") else list(raw)
        return self.TABLE_NAME in names

    def _load_from_disk(self) -> None:
        self._entries = []
        self._vectors = None
        try:
            if not self._table_exists():
                return
            db = self._connect()
            self._table = db.open_table(self.TABLE_NAME)
            rows = self._table.to_arrow().to_pylist()
            vecs: List[np.ndarray] = []
            for r in rows:
                if r.get("retried", False):
                    continue
                v = np.asarray(r["vector"], dtype=np.float32)
                if v.shape[0] != self.dim:
                    continue
                entry = VerifiedRouteEntry(
                    entry_id=str(r["entry_id"]),
                    query=str(r["query"]),
                    obsidian_paths=json.loads(r.get("obsidian_paths_json") or "[]"),
                    vectordb_collections=json.loads(r.get("vectordb_collections_json") or "[]"),
                    store=str(r.get("store") or "direct_llm"),
                    approved_by=str(r.get("approved_by") or "human"),
                    created_at=str(r.get("created_at") or ""),
                    retried=bool(r.get("retried", False)),
                    notes=str(r.get("notes") or ""),
                )
                self._entries.append(entry)
                vecs.append(v)
            if vecs:
                mat = np.stack(vecs, axis=0)
                norms = np.clip(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12, None)
                self._vectors = (mat / norms).astype(np.float32)
        except Exception:
            self._entries = []
            self._vectors = None

    def _rewrite_table(self) -> None:
        db = self._connect()
        if self._table_exists():
            db.drop_table(self.TABLE_NAME)
        self._table = None
        if not self._entries or self._vectors is None:
            return
        records = []
        for entry, vec in zip(self._entries, self._vectors):
            records.append(
                {
                    "entry_id": entry.entry_id,
                    "query": entry.query,
                    "obsidian_paths_json": json.dumps(entry.obsidian_paths),
                    "vectordb_collections_json": json.dumps(entry.vectordb_collections),
                    "store": entry.store,
                    "approved_by": entry.approved_by,
                    "created_at": entry.created_at,
                    "retried": entry.retried,
                    "notes": entry.notes,
                    "vector": vec.astype(np.float32).tolist(),
                }
            )
        self._table = db.create_table(self.TABLE_NAME, data=records)

    def approve_route(
        self,
        query: str,
        vector: np.ndarray,
        obsidian_paths: Optional[List[str]] = None,
        vectordb_collections: Optional[List[str]] = None,
        store: str = "obsidian",
        approved_by: str = "human",
        retried: bool = False,
        notes: str = "",
    ) -> Optional[VerifiedRouteEntry]:
        """Store a verified, non-retried human-approved route in the rolling cache."""
        if retried:
            # Blueprint invariant: only non-retried routes enter the verified cache.
            return None

        vec = np.asarray(vector, dtype=np.float32).reshape(-1)
        if vec.shape[0] != self.dim:
            raise ValueError(f"Expected embedding dim {self.dim}, got {vec.shape[0]}")
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec = vec / norm

        entry = VerifiedRouteEntry(
            entry_id=uuid.uuid4().hex[:12],
            query=query.strip(),
            obsidian_paths=list(obsidian_paths or []),
            vectordb_collections=list(vectordb_collections or []),
            store=store,
            approved_by=approved_by,
            created_at=dt.datetime.now(dt.timezone.utc).isoformat(),
            retried=False,
            notes=notes,
        )
        self._entries.append(entry)
        if self._vectors is None:
            self._vectors = vec[None, :]
        else:
            self._vectors = np.vstack([self._vectors, vec[None, :]])

        self._rewrite_table()
        return entry

    def search(
        self,
        query_vector: np.ndarray,
        threshold: float = 0.82,
        top_k: int = 3,
    ) -> List[Tuple[VerifiedRouteEntry, float]]:
        """Sub-millisecond cosine search over verified human-approved routes."""
        if not self._entries or self._vectors is None:
            return []
        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.dim:
            return []
        norm = float(np.linalg.norm(q))
        if norm > 1e-12:
            q = q / norm

        scores = self._vectors @ q
        order = np.argsort(-scores)[:top_k]
        hits: List[Tuple[VerifiedRouteEntry, float]] = []
        for idx in order:
            sc = float(scores[idx])
            if sc >= threshold:
                hits.append((self._entries[int(idx)], round(sc, 4)))
        return hits

    def list_entries(self) -> List[VerifiedRouteEntry]:
        return list(self._entries)

    def delete(self, entry_id: str) -> bool:
        """Instantly delete a bad route without retraining any model weights."""
        keep_idx = [i for i, e in enumerate(self._entries) if e.entry_id != entry_id]
        if len(keep_idx) == len(self._entries):
            return False
        self._entries = [self._entries[i] for i in keep_idx]
        if self._vectors is not None and keep_idx:
            self._vectors = self._vectors[keep_idx]
        else:
            self._vectors = None
        self._rewrite_table()
        return True

    def clear(self) -> None:
        self._entries = []
        self._vectors = None
        self._rewrite_table()

    def __len__(self) -> int:
        return len(self._entries)
