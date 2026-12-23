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

"""Layer 2: Graph-Augmented N-Gram Fast Path (<0.2 ms in RAM).

Builds a live, inspectable adjacency graph in RAM from:
  - Obsidian vault folders, markdown notes, YAML frontmatter aliases/tags,
    inline #tags, and [[wikilinks]]
  - Vector DB (LanceDB) table names, column schemas, and explicit schema rules
    such as Node("Manual S") -> Edge(requires) -> Table("acca_rules").

Supports Dual Execution Mode:
  - High-confidence match -> Direct Bypass straight to target(s) without waking Layer 3
  - Ambiguous/partial match -> Subgraph Context Injection (compact hint sheet to Layer 3)
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import networkx as nx
import yaml

from .config import ExplicitEdgeConfig, Layer2Config
from .types import GraphFastPathResult, LiveAllowlist, ScoredCandidate

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_\-/]*")
_WIKILINK_RE = re.compile(r"\[\[([^\[\]|#]+)(?:#[^\[\]|]+)?(?:\|([^\[\]]+))?\]\]")
_INLINE_TAG_RE = re.compile(r"(?<!\w)#([a-zA-Z][a-zA-Z0-9_\-/]*)")
_HEX_COLOR_RE = re.compile(r"^(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")
_FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*(?:\n|$)", re.DOTALL)

# Common English stop-words excluded from unigram exact bypass matching
_UNIGRAM_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "what", "when",
        "where", "which", "who", "how", "why", "about", "into", "over", "under",
        "check", "find", "show", "get", "list", "read", "open", "run", "make",
        "update", "edit", "fix", "add", "delete", "help", "please", "need",
        "want", "can", "could", "would", "should", "have", "has", "had",
        "are", "was", "were", "will", "not", "all", "any", "our", "your",
        "my", "notes", "note", "file", "files", "data", "table", "query",
        "search", "lookup", "info", "summary", "report", "latest", "current",
    }
)


@dataclass
class GraphBinding:
    term: str
    target: str
    store: str  # "obsidian" | "vectordb"
    confidence: float
    relation: str
    node_id: str
    description: str = ""


@dataclass
class DestinationSchema:
    """Rich text representation of a live destination for Layer 3 embedding."""

    target: str
    store: str  # "obsidian" | "vectordb"
    description: str
    aliases: List[str]
    tags: List[str]


def _normalize_phrase(text: str) -> str:
    tokens = _TOKEN_RE.findall(text.lower())
    return " ".join(tokens)


def _extract_frontmatter(content: str) -> Dict[str, Any]:
    match = _FRONTMATTER_RE.match(content)
    if not match:
        return {}
    try:
        parsed = yaml.safe_load(match.group(1))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _as_str_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    return []


class GraphFastPath:
    """In-RAM adjacency graph + 1–3 word n-gram index with zero poisoning risk."""

    def __init__(self, config: Layer2Config) -> None:
        self.config = config
        self.graph: nx.DiGraph = nx.DiGraph()
        self._ngram_index: Dict[str, List[GraphBinding]] = {}
        self._obsidian_schemas: Dict[str, DestinationSchema] = {}
        self._vectordb_schemas: Dict[str, DestinationSchema] = {}
        self._note_stem_to_relpath: Dict[str, str] = {}
        self._build_ms: float = 0.0

    # ------------------------------------------------------------------
    # Live indexing (Obsidian vault + LanceDB / custom DB schemas)
    # ------------------------------------------------------------------
    def rebuild(
        self,
        vault_path: Optional[str] = None,
        lancedb_path: Optional[str] = None,
        extra_db_schemas: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Rebuild the in-RAM graph cleanly from live disk/DB state."""
        t0 = time.perf_counter()
        self.graph = nx.DiGraph()
        self._ngram_index = {}
        self._obsidian_schemas = {}
        self._vectordb_schemas = {}
        self._note_stem_to_relpath = {}

        if vault_path and os.path.isdir(vault_path):
            self._index_obsidian_vault(Path(vault_path))

        if lancedb_path and os.path.isdir(lancedb_path):
            self._index_lancedb(lancedb_path)

        if extra_db_schemas:
            for table_name, meta in extra_db_schemas.items():
                self.register_vectordb_table(
                    table_name=table_name,
                    description=str(meta.get("description") or ""),
                    columns=list(meta.get("columns") or []),
                    aliases=list(meta.get("aliases") or []),
                )

        # Register explicit schema edges (e.g., Manual S -> requires -> acca_rules)
        for edge in self.config.explicit_edges:
            self.register_explicit_edge(edge)

        self._build_ms = (time.perf_counter() - t0) * 1000.0
        return self.stats()

    def _add_binding(self, phrase: str, binding: GraphBinding, allow_single_short: bool = False) -> None:
        norm = _normalize_phrase(phrase)
        if not norm:
            return
        words = norm.split()
        if len(words) > self.config.max_ngram:
            return
        if len(words) == 1:
            w = words[0]
            if w in _UNIGRAM_STOPWORDS:
                return
            if not allow_single_short and len(w) < 3:
                return
        bucket = self._ngram_index.setdefault(norm, [])
        # Avoid duplicate (target, store, relation) entries
        for existing in bucket:
            if existing.target == binding.target and existing.store == binding.store:
                if binding.confidence > existing.confidence:
                    existing.confidence = binding.confidence
                    existing.relation = binding.relation
                return
        bucket.append(binding)

    def _index_obsidian_vault(self, vault_root: Path) -> None:
        md_files: List[Path] = []
        for dirpath, dirnames, filenames in os.walk(vault_root):
            # Skip hidden directories such as .obsidian, .trash, .git
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
            for fn in filenames:
                if fn.lower().endswith(".md"):
                    md_files.append(Path(dirpath) / fn)

        # Pass 1: register folder nodes & note nodes so wikilinks resolve cleanly
        parsed_notes: List[Tuple[str, Path, str, Dict[str, Any]]] = []
        folder_notes: Dict[str, List[str]] = {}
        for md_path in sorted(md_files):
            rel = md_path.relative_to(vault_root).as_posix()
            stem = md_path.stem
            self._note_stem_to_relpath[stem.lower()] = rel
            parent = md_path.parent.relative_to(vault_root).as_posix()
            if parent and parent != ".":
                folder_notes.setdefault(parent, []).append(rel)
            try:
                content = md_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                content = ""
            fm = _extract_frontmatter(content)
            parsed_notes.append((rel, md_path, content, fm))

        # Register folder destinations for folder-level routing
        for folder, children in folder_notes.items():
            folder_target = f"/{folder}"
            fnode = f"obsidian_folder:{folder_target}"
            self.graph.add_node(
                fnode,
                kind="obsidian_folder",
                store="obsidian",
                target=folder_target,
                label=folder,
            )
            leaf_name = folder.rsplit("/", 1)[-1]
            self._obsidian_schemas[folder_target] = DestinationSchema(
                target=folder_target,
                store="obsidian",
                description=(
                    f"Obsidian folder {folder_target} containing notes: "
                    + ", ".join(Path(c).stem for c in children[:12])
                ),
                aliases=[folder, leaf_name, folder_target],
                tags=[],
            )
            self._add_binding(
                folder_target,
                GraphBinding(
                    term=folder_target,
                    target=folder_target,
                    store="obsidian",
                    confidence=0.80,
                    relation="folder_match",
                    node_id=fnode,
                    description=f"Folder {folder_target}",
                ),
            )
            self._add_binding(
                leaf_name,
                GraphBinding(
                    term=leaf_name,
                    target=folder_target,
                    store="obsidian",
                    confidence=0.74,
                    relation="folder_name",
                    node_id=fnode,
                    description=f"Folder {folder_target}",
                ),
            )

        # Pass 2: register notes, aliases, tags, and wikilink edges
        for rel, md_path, content, fm in parsed_notes:
            node_id = f"obsidian:{rel}"
            stem = md_path.stem
            aliases = _as_str_list(fm.get("aliases") or fm.get("alias"))
            fm_tags = [t.lstrip("#") for t in _as_str_list(fm.get("tags") or fm.get("tag"))]
            # Strip fenced code blocks so CSS colors / Python comments aren't misread as Obsidian tags
            body_no_fm = _FRONTMATTER_RE.sub("", content, count=1).strip()
            body_no_code = _FENCED_CODE_RE.sub(" ", body_no_fm[:10000])
            inline_tags = [
                t for t in _INLINE_TAG_RE.findall(body_no_code)
                if not _HEX_COLOR_RE.match(t)
            ]
            all_tags = sorted({t.lower() for t in fm_tags + inline_tags})

            # Extract first heading + brief excerpt for Layer 3 schema embedding
            snippet = " ".join(body_no_fm[:400].split())
            desc = f"Obsidian note {rel} (title: {stem})"
            if aliases:
                desc += f" aliases: {', '.join(aliases)}"
            if all_tags:
                desc += f" tags: {', '.join('#' + t for t in all_tags[:10])}"
            if snippet:
                desc += f" summary: {snippet[:220]}"

            self.graph.add_node(
                node_id,
                kind="obsidian_note",
                store="obsidian",
                target=rel,
                label=stem,
                aliases=aliases,
                tags=all_tags,
            )
            self._obsidian_schemas[rel] = DestinationSchema(
                target=rel,
                store="obsidian",
                description=desc,
                aliases=[stem] + aliases,
                tags=all_tags,
            )

            # Link note to parent folder
            parent = md_path.parent.relative_to(vault_root).as_posix()
            if parent and parent != ".":
                fnode = f"obsidian_folder:/{parent}"
                if fnode in self.graph:
                    self.graph.add_edge(node_id, fnode, relation="in_folder")
                    self.graph.add_edge(fnode, node_id, relation="contains")

            # Bind exact stem and space-separated stem
            stem_spaced = stem.replace("_", " ").replace("-", " ")
            for candidate_term, conf in ((stem, 0.90), (stem_spaced, 0.89), (rel, 0.96)):
                self._add_binding(
                    candidate_term,
                    GraphBinding(
                        term=candidate_term,
                        target=rel,
                        store="obsidian",
                        confidence=conf,
                        relation="note_title",
                        node_id=node_id,
                        description=f"Obsidian note {rel}",
                    ),
                )

            # Bind YAML aliases (high confidence personal shorthand!)
            for alias in aliases:
                self._add_binding(
                    alias,
                    GraphBinding(
                        term=alias,
                        target=rel,
                        store="obsidian",
                        confidence=0.93,
                        relation="alias",
                        node_id=node_id,
                        description=f"Alias '{alias}' -> {rel}",
                    ),
                    allow_single_short=True,
                )

            # Bind tags -> graph tag node -> note
            for tag in all_tags:
                tag_node = f"tag:#{tag}"
                if tag_node not in self.graph:
                    self.graph.add_node(tag_node, kind="tag", label=f"#{tag}")
                self.graph.add_edge(node_id, tag_node, relation="tagged_with")
                self.graph.add_edge(tag_node, node_id, relation="tag_member")
                self._add_binding(
                    tag,
                    GraphBinding(
                        term=f"#{tag}",
                        target=rel,
                        store="obsidian",
                        confidence=0.72,
                        relation="tag",
                        node_id=node_id,
                        description=f"Tag #{tag} on {rel}",
                    ),
                )

            # Parse [[wikilinks]] -> explicit graph edges
            for target_raw, display_alias in _WIKILINK_RE.findall(content[:16000]):
                target_clean = target_raw.strip()
                resolved_rel = self._note_stem_to_relpath.get(target_clean.lower())
                if not resolved_rel and target_clean.lower().endswith(".md"):
                    resolved_rel = self._note_stem_to_relpath.get(
                        Path(target_clean).stem.lower()
                    )
                if resolved_rel:
                    dst_node = f"obsidian:{resolved_rel}"
                    self.graph.add_edge(node_id, dst_node, relation="wikilink")
                    if display_alias and display_alias.strip():
                        self._add_binding(
                            display_alias.strip(),
                            GraphBinding(
                                term=display_alias.strip(),
                                target=resolved_rel,
                                store="obsidian",
                                confidence=0.86,
                                relation="wikilink_alias",
                                node_id=dst_node,
                                description=f"Wikilink alias -> {resolved_rel}",
                            ),
                        )

    def _index_lancedb(self, lancedb_path: str) -> None:
        try:
            import lancedb

            db = lancedb.connect(lancedb_path)
            raw_tables = db.list_tables()
            table_names = (
                list(raw_tables.tables)
                if hasattr(raw_tables, "tables")
                else list(raw_tables)
            )
            for name in table_names:
                columns: List[str] = []
                try:
                    tbl = db.open_table(name)
                    columns = [f.name for f in tbl.schema if f.name != "vector"]
                except Exception:
                    pass
                self.register_vectordb_table(
                    table_name=name,
                    description=f"LanceDB vector table '{name}' with columns: {', '.join(columns)}",
                    columns=columns,
                    aliases=[name.replace("_", " ")],
                )
        except Exception:
            # Fallback: inspect *.lance directories directly if lancedb fails to open
            for entry in sorted(os.listdir(lancedb_path)):
                if entry.endswith(".lance"):
                    tname = entry[:-6]
                    self.register_vectordb_table(
                        table_name=tname,
                        description=f"LanceDB vector table '{tname}'",
                        columns=[],
                        aliases=[tname.replace("_", " ")],
                    )

    def register_vectordb_table(
        self,
        table_name: str,
        description: str = "",
        columns: Optional[List[str]] = None,
        aliases: Optional[List[str]] = None,
    ) -> None:
        columns = columns or []
        aliases = aliases or []
        node_id = f"vectordb:{table_name}"
        full_desc = description or f"Vector DB collection {table_name}"
        if columns and "columns:" not in full_desc.lower():
            full_desc += f" (columns: {', '.join(columns)})"

        self.graph.add_node(
            node_id,
            kind="vectordb_table",
            store="vectordb",
            target=table_name,
            label=table_name,
            columns=columns,
        )
        self._vectordb_schemas[table_name] = DestinationSchema(
            target=table_name,
            store="vectordb",
            description=full_desc,
            aliases=[table_name] + aliases,
            tags=columns,
        )
        for term, conf in (
            (table_name, 0.94),
            (table_name.replace("_", " "), 0.91),
        ):
            self._add_binding(
                term,
                GraphBinding(
                    term=term,
                    target=table_name,
                    store="vectordb",
                    confidence=conf,
                    relation="table_name",
                    node_id=node_id,
                    description=full_desc,
                ),
            )
        for alias in aliases:
            self._add_binding(
                alias,
                GraphBinding(
                    term=alias,
                    target=table_name,
                    store="vectordb",
                    confidence=0.90,
                    relation="table_alias",
                    node_id=node_id,
                    description=full_desc,
                ),
                allow_single_short=True,
            )

    def register_explicit_edge(self, edge: ExplicitEdgeConfig) -> None:
        """Connect an explicit concept/entity term to a verified store destination."""
        src_node = f"concept:{_normalize_phrase(edge.source)}"
        self.graph.add_node(src_node, kind="concept", label=edge.source)
        dst_prefix = "vectordb" if edge.target_type == "vectordb" else "obsidian"
        dst_node = f"{dst_prefix}:{edge.target}"
        if dst_node not in self.graph:
            self.graph.add_node(
                dst_node,
                kind=f"{dst_prefix}_explicit",
                store=edge.target_type,
                target=edge.target,
                label=edge.target,
            )
        self.graph.add_edge(src_node, dst_node, relation=edge.relation)
        self._add_binding(
            edge.source,
            GraphBinding(
                term=edge.source,
                target=edge.target,
                store=edge.target_type,
                confidence=edge.confidence,
                relation=edge.relation,
                node_id=dst_node,
                description=f"Explicit rule: {edge.source} -[{edge.relation}]-> {edge.target}",
            ),
            allow_single_short=True,
        )

    # ------------------------------------------------------------------
    # Live allowlists & schema views for Layer 1 & Layer 3
    # ------------------------------------------------------------------
    def build_allowlist(
        self,
        local_endpoints: Iterable[str],
        cloud_endpoints: Iterable[str],
    ) -> LiveAllowlist:
        return LiveAllowlist(
            obsidian_paths=set(self._obsidian_schemas.keys()),
            vectordb_collections=set(self._vectordb_schemas.keys()),
            local_endpoints=set(local_endpoints),
            cloud_endpoints=set(cloud_endpoints),
        )

    @property
    def obsidian_schemas(self) -> Dict[str, DestinationSchema]:
        return self._obsidian_schemas

    @property
    def vectordb_schemas(self) -> Dict[str, DestinationSchema]:
        return self._vectordb_schemas

    # ------------------------------------------------------------------
    # Sub-0.2ms N-Gram Fast Path Lookup + Subgraph Context Injection
    # ------------------------------------------------------------------
    def lookup(self, query: str) -> GraphFastPathResult:
        """Scan query for 1-, 2-, and 3-word exact entities in RAM (<0.2ms)."""
        t0 = time.perf_counter()
        tokens = _TOKEN_RE.findall(query.lower())
        max_n = self.config.max_ngram

        matched_phrases: List[str] = []
        obsidian_best: Dict[str, ScoredCandidate] = {}
        vectordb_best: Dict[str, ScoredCandidate] = {}
        matched_node_ids: List[str] = []
        ambiguous_hits = 0

        seen_ngrams: Set[str] = set()
        # Scan longest phrases first (3-gram -> 2-gram -> 1-gram) for specificity
        for n in range(min(max_n, len(tokens)), 0, -1):
            for i in range(len(tokens) - n + 1):
                phrase = " ".join(tokens[i : i + n])
                if phrase in seen_ngrams:
                    continue
                bindings = self._ngram_index.get(phrase)
                if not bindings:
                    continue
                seen_ngrams.add(phrase)
                matched_phrases.append(phrase)

                # If one n-gram points to many different targets, treat as ambiguous hint
                distinct_targets = {(b.store, b.target) for b in bindings}
                ambiguity_penalty = 0.0 if len(distinct_targets) == 1 else 0.16
                if len(distinct_targets) > 1:
                    ambiguous_hits += 1

                for b in bindings:
                    # Slight specificity bonus for multi-word exact matches
                    eff_score = min(1.0, b.confidence + (0.03 if n >= 2 else 0.0) - ambiguity_penalty)
                    cand = ScoredCandidate(
                        target=b.target,
                        store=b.store,
                        score=round(eff_score, 4),
                        source="ngram",
                        description=b.description,
                    )
                    bucket = obsidian_best if b.store == "obsidian" else vectordb_best
                    if b.target not in bucket or eff_score > bucket[b.target].score:
                        bucket[b.target] = cand
                    matched_node_ids.append(b.node_id)

        obs_list = sorted(obsidian_best.values(), key=lambda c: c.score, reverse=True)
        vdb_list = sorted(vectordb_best.values(), key=lambda c: c.score, reverse=True)

        # Collect 1-hop subgraph neighbor hints for Layer 3 Context Injection
        hints = self._collect_subgraph_hints(matched_node_ids, obs_list, vdb_list)

        # Decide Dual Execution Mode: Direct Bypass vs Subgraph Context Injection
        all_candidates = obs_list + vdb_list
        top_score = max((c.score for c in all_candidates), default=0.0)
        # Direct bypass triggers when we have a high-confidence match and it isn't
        # drowned in ambiguous multi-target hits.
        direct_bypass = (
            bool(all_candidates)
            and top_score >= self.config.direct_bypass_confidence
            and (ambiguous_hits == 0 or top_score >= 0.93)
        )

        # Filter bypass targets to high-confidence winners so weak side-hits don't pollute
        if direct_bypass:
            cutoff = max(self.config.direct_bypass_confidence - 0.05, top_score - 0.08)
            obs_list = [c for c in obs_list if c.score >= cutoff]
            vdb_list = [c for c in vdb_list if c.score >= cutoff]

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return GraphFastPathResult(
            direct_bypass=direct_bypass,
            matched_ngrams=matched_phrases,
            obsidian_targets=obs_list[:5],
            vectordb_targets=vdb_list[:5],
            subgraph_hints=hints[: self.config.max_hint_nodes],
            latency_ms=round(latency_ms, 4),
        )

    def _collect_subgraph_hints(
        self,
        node_ids: List[str],
        obs_list: List[ScoredCandidate],
        vdb_list: List[ScoredCandidate],
    ) -> List[str]:
        hints: List[str] = []
        seen: Set[str] = set()
        for c in (obs_list[:2] + vdb_list[:2]):
            h = f"{c.store}:{c.target}"
            if h not in seen:
                seen.add(h)
                hints.append(h)

        for nid in node_ids[:4]:
            if nid not in self.graph:
                continue
            for nbr in self.graph.successors(nid):
                edge_data = self.graph.get_edge_data(nid, nbr) or {}
                rel = edge_data.get("relation", "linked")
                ndata = self.graph.nodes[nbr]
                label = ndata.get("target") or ndata.get("label") or nbr
                hint = f"{rel}->{label}"
                if hint not in seen:
                    seen.add(hint)
                    hints.append(hint)
                if len(hints) >= self.config.max_hint_nodes:
                    return hints
        return hints

    def stats(self) -> Dict[str, Any]:
        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "ngrams_indexed": len(self._ngram_index),
            "obsidian_destinations": len(self._obsidian_schemas),
            "vectordb_destinations": len(self._vectordb_schemas),
            "build_ms": round(self._build_ms, 3),
        }

    def inspect_node(self, term: str) -> Dict[str, Any]:
        norm = _normalize_phrase(term)
        bindings = self._ngram_index.get(norm, [])
        neighbors: List[Dict[str, str]] = []
        for b in bindings:
            if b.node_id in self.graph:
                for nbr in self.graph.successors(b.node_id):
                    rel = (self.graph.get_edge_data(b.node_id, nbr) or {}).get("relation", "")
                    neighbors.append({"from": b.node_id, "relation": rel, "to": nbr})
        return {
            "term": term,
            "normalized": norm,
            "bindings": [
                {
                    "target": b.target,
                    "store": b.store,
                    "confidence": b.confidence,
                    "relation": b.relation,
                }
                for b in bindings
            ],
            "neighbors": neighbors,
        }
