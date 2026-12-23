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

"""CPU-only ONNX Runtime INT8 Encoders (Bi-Encoder + Optional Cross-Encoder).

Strictly uses `CPUExecutionProvider` so Layer 3 NEVER touches GPU VRAM or
competes with Ollama / primary local coding models.

Includes:
  - OnnxInt8BiEncoder: e.g. Xenova/bge-small-en-v1.5 (33M, INT8, ~3-10ms on CPU)
  - OnnxInt8CrossEncoder: e.g. Xenova/ms-marco-MiniLM-L-6-v2 (22M, INT8)
  - HashedNgramFallbackEncoder: deterministic zero-download fallback for
    strictly offline/unit-test environments.
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
from typing import List, Optional, Protocol, Sequence, Tuple

import numpy as np


class BiEncoderProtocol(Protocol):
    dim: int
    backend_name: str

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return L2-normalized float32 embeddings of shape (N, dim)."""
        ...


class CrossEncoderProtocol(Protocol):
    backend_name: str

    def score_pairs(self, query: str, candidates: Sequence[str]) -> List[float]:
        """Return relevance scores in [0, 1] for each (query, candidate) pair."""
        ...


def download_onnx_assets(
    repo_id: str,
    onnx_filename: str,
    cache_dir: str | os.PathLike[str],
) -> Tuple[Path, Path]:
    """Download an ONNX INT8 model + tokenizer.json into a local directory."""
    cache_root = Path(cache_dir).resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    # Keep HF hub temp/cache strictly inside the project directory
    os.environ.setdefault("HF_HOME", str(cache_root / "_hf_home"))
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    from huggingface_hub import hf_hub_download

    target_dir = cache_root / repo_id.replace("/", "__")
    target_dir.mkdir(parents=True, exist_ok=True)
    model_path = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=onnx_filename,
            local_dir=str(target_dir),
        )
    )
    tokenizer_path = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename="tokenizer.json",
            local_dir=str(target_dir),
        )
    )
    return model_path, tokenizer_path


def find_local_onnx_assets(
    repo_id: str,
    onnx_filename: str,
    cache_dir: str | os.PathLike[str],
) -> Optional[Tuple[Path, Path]]:
    base = Path(cache_dir) / repo_id.replace("/", "__")
    model_path = base / onnx_filename
    tok_path = base / "tokenizer.json"
    if model_path.is_file() and tok_path.is_file():
        return model_path, tok_path
    return None


def _load_hf_tokenizer(tokenizer_path: Path, max_length: int):
    """Load tokenizer.json compatibly across both tokenizers 0.x and 1.0+."""
    import tokenizers

    tok = tokenizers.Tokenizer.from_file(str(tokenizer_path))
    if hasattr(tok, "enable_truncation"):
        tok.enable_truncation(max_length=max_length)
        tok.enable_padding(pad_id=0, pad_token="[PAD]")
        return tok
    tok.truncation = tokenizers.Truncation(max_length=max_length)
    tok.padding = tokenizers.Padding(pad_id=0, pad_token="[PAD]")
    return tok.compile()


class OnnxInt8BiEncoder:
    """CPU-only ONNX Runtime INT8 bi-encoder with strict short-input truncation."""

    def __init__(
        self,
        model_path: str | os.PathLike[str],
        tokenizer_path: str | os.PathLike[str],
        cpu_threads: int = 4,
        max_length: int = 96,
        pooling: str = "cls",
    ) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        self.tokenizer_path = Path(tokenizer_path)
        self.max_length = max_length
        self.pooling = pooling
        self.backend_name = f"onnx-int8-cpu:{self.model_path.name}"

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = max(1, int(cpu_threads))
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {i.name for i in self._session.get_inputs()}

        self._tokenizer = _load_hf_tokenizer(self.tokenizer_path, self.max_length)

        # Warm up once & detect embedding dimension
        probe = self.encode(["warmup"])
        self.dim = int(probe.shape[1])

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, getattr(self, "dim", 384)), dtype=np.float32)

        encs = self._tokenizer.encode_batch(list(texts))
        input_ids = np.array([e.ids for e in encs], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)

        feed = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self._input_names:
            feed["token_type_ids"] = np.array([e.type_ids for e in encs], dtype=np.int64)

        outputs = self._session.run(None, feed)
        token_embeddings = outputs[0]  # (B, T, D) or (B, D)

        if token_embeddings.ndim == 2:
            pooled = token_embeddings.astype(np.float32)
        elif self.pooling == "cls":
            pooled = token_embeddings[:, 0, :].astype(np.float32)
        else:
            mask_f = attention_mask[:, :, None].astype(np.float32)
            denom = np.clip(mask_f.sum(axis=1), 1e-9, None)
            pooled = (token_embeddings * mask_f).sum(axis=1) / denom

        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        norms = np.clip(norms, 1e-12, None)
        return (pooled / norms).astype(np.float32)


class OnnxInt8CrossEncoder:
    """CPU-only ONNX Runtime INT8 cross-encoder tie-breaker (wakes only on ties)."""

    def __init__(
        self,
        model_path: str | os.PathLike[str],
        tokenizer_path: str | os.PathLike[str],
        cpu_threads: int = 4,
        max_length: int = 160,
    ) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        self.tokenizer_path = Path(tokenizer_path)
        self.max_length = max_length
        self.backend_name = f"onnx-int8-cross-cpu:{self.model_path.name}"

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = max(1, int(cpu_threads))
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {i.name for i in self._session.get_inputs()}

        self._tokenizer = _load_hf_tokenizer(self.tokenizer_path, self.max_length)

    def score_pairs(self, query: str, candidates: Sequence[str]) -> List[float]:
        if not candidates:
            return []
        pairs = [(query, c) for c in candidates]
        encs = self._tokenizer.encode_batch(pairs)
        feed = {
            "input_ids": np.array([e.ids for e in encs], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in encs], dtype=np.int64),
        }
        if "token_type_ids" in self._input_names:
            feed["token_type_ids"] = np.array([e.type_ids for e in encs], dtype=np.int64)

        logits = self._session.run(None, feed)[0]
        flat = logits[:, 0] if logits.ndim == 2 else logits.reshape(-1)
        # Temperature-calibrated sigmoid for terse schema/folder descriptions
        # (MS-MARCO logits typically span [-11, +8]; preserves strict monotonicity)
        return [
            float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, (float(x) + 2.0) / 3.0)))))
            for x in flat
        ]


class HashedNgramFallbackEncoder:
    """Zero-dependency deterministic CPU bi-encoder for offline/unit testing.

    Uses signed feature hashing over word unigrams, bigrams, and character 3-5
    grams so semantically overlapping phrases score reliably without weights.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.backend_name = f"hashed-ngram-cpu:{dim}d"

    _STOPWORDS = frozenset(
        {
            "the", "a", "an", "and", "or", "in", "on", "at", "to", "for", "of",
            "is", "are", "was", "were", "be", "do", "does", "did", "we", "i",
            "you", "my", "our", "your", "how", "what", "where", "when", "why",
            "with", "from", "by", "that", "this", "it", "as", "into", "about",
        }
    )

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        clean = "".join(ch if ch.isalnum() or ch in " _-#/" else " " for ch in text.lower())
        words = [
            w for w in clean.replace("/", " ").replace("_", " ").replace("-", " ").split()
            if w and w not in self._STOPWORDS
        ]

        features: List[Tuple[str, float]] = []
        for w in words:
            features.append((f"w:{w}", 2.0))
            if len(w) >= 4:
                for i in range(len(w) - 2):
                    features.append((f"c:{w[i:i+3]}", 0.6))
        for i in range(len(words) - 1):
            features.append((f"b:{words[i]}_{words[i+1]}", 2.5))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            h = int.from_bytes(digest, "little")
            idx = h % self.dim
            sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        return vec

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._embed_one(t) for t in texts], axis=0)


class LexicalInteractionCrossEncoder:
    """Fast local fallback cross-encoder when ONNX cross-encoder weights aren't present."""

    backend_name = "lexical-interaction-cpu"

    def score_pairs(self, query: str, candidates: Sequence[str]) -> List[float]:
        q_tokens = set(query.lower().replace("/", " ").replace("_", " ").split())
        scores: List[float] = []
        for cand in candidates:
            c_tokens = set(cand.lower().replace("/", " ").replace("_", " ").split())
            if not q_tokens or not c_tokens:
                scores.append(0.0)
                continue
            overlap = len(q_tokens & c_tokens)
            # Asymmetric recall of query tokens in candidate description + Jaccard
            recall = overlap / max(1, len(q_tokens))
            jaccard = overlap / max(1, len(q_tokens | c_tokens))
            scores.append(round(0.75 * recall + 0.25 * jaccard, 4))
        return scores
