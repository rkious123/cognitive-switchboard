# The Cognitive Switchboard

**A Three-Layer, Sub-50ms, Zero-VRAM Local AI Router for Obsidian Vaults, Vector DBs, and Multi-Model Stacks. With Rust software Diodes**

Licensed under `AGPL-3.0-only` (`Copyright (C) 2026 IronBench Software, LLC`).

---

## Why Cognitive Switchboard?

Most local AI routing setups break down in one of two ways:
1. **Prompt-stuffed LLM routers** dump thousands of tokens of folder trees and database schemas into an LLM every turn—burning GPU KV-cache, adding seconds of latency, and hallucinating paths once schemas pass ~30–50 items.
2. **Fine-tuned small routers** slowly drift or corrupt weights when trained on messy, constantly changing personal notes—and running a 2B–4B router on GPU steals VRAM from your primary local model.

**Cognitive Switchboard** separates **deterministic structure** from **fuzzy semantic intent** across three progressive CPU-only tiers (touching **0 bytes of GPU VRAM**):

```mermaid
flowchart TD
    Q["Incoming User Query"] --> L1["Layer 1: Deterministic Guardrails (<1 ms, CPU)<br/>Air-Gap Privacy Locks · Regex/Tag Interlocks · Budget & VRAM Breakers"]
    L1 --> L2["Layer 2: Graph-Augmented N-Gram Fast Path (<0.2 ms, RAM)<br/>Obsidian Wikilinks/Aliases/Tags + LanceDB Schemas"]
    L2 -->|"High-Confidence Match (Direct Bypass)"| POST["Layer 1 Post-Flight Allowlist Validator<br/>Zero Hallucinated Paths · Secondary Private-Folder Air-Gap Check"]
    L2 -->|"Ambiguous (Subgraph Hint Sheet)"| L3["Layer 3: CPU ONNX INT8 Shared Encoder (3 ms, 0 VRAM)<br/>Short-Input Discipline + Verified Few-Shot Cache"]
    L3 --> H1["Obsidian Path Head<br/>(Folders, Notes, Aliases, Tags)"]
    L3 --> H2["Vector DB Collection Head<br/>(Tables & Technical Schemas)"]
    H1 --> POST
    H2 --> POST
    POST --> OUT["Validated Constrained JSON RouteDecision"]
```

## Architecture & Measured Performance

Measured on an **Intel Core i9-9900KF** (CPU-only `onnxruntime` INT8, **0 bytes GPU VRAM** used on an AMD Radeon PRO W6800):

| Metric | Tiny (10 notes / 2 tables) | Medium (2,500 notes / 25 tables) | Large (25,000 notes / 150 tables) |
| :--- | ---: | ---: | ---: |
| **Layer 1 Guardrails** (pre + post, p50) | 0.18 ms | 0.18 ms | 0.18 ms |
| **Layer 2 Direct Bypass** (p50) | 0.010 ms | 0.012 ms (5.1k n-grams) | 0.012 ms (50.7k n-grams) |
| **Layer 3 CPU ONNX INT8 Encode + Split Heads** (p50) | 2.82 ms | 2.98 ms | 3.23 ms |
| **Layer 3 w/ Optional Cross-Encoder Tie-Breaker** (p50) | 11.6 ms | 21.5 ms | 24.3 ms |
| **LLM Prompt-Stuffed Schema Tokens Saved** | ~106 / turn | **~1,775 / turn** | **~10,650 / turn** |
| **Vector DB Search Space Pruned (Top-2 Routing)** | 0% | **92.0%** | **98.7%** |

See [RESEARCH.md](RESEARCH.md) for the full benchmark analysis, scaling inflection points, and hierarchical routing guidance.

## Key Features
- **Layer 1 — Deterministic Guardrails (<1 ms):** Pre-flight **and** post-flight air-gap enforcement (even if a query never mentions `/medical` or `/finances`, resolving a note inside a private folder automatically hard-locks the turn to `LOCAL_ONLY`), API budget caps, live Linux GPU sysfs VRAM circuit breaker, and strict live-allowlist validation that strips hallucinated paths or tables.
- **Layer 2 — Live In-RAM N-Gram Graph (<0.2 ms):** Indexes Obsidian YAML frontmatter aliases, inline tags, `[[wikilinks]]`, folder hierarchies, LanceDB table schemas, and explicit rules (`Node("Manual S") -> Edge(requires) -> Table("acca_rules")`). High-confidence matches bypass Layer 3 completely; ambiguous matches inject a compact 1-hop subgraph hint sheet.
- **Layer 3 — CPU Split-Head Semantic Router (3–25 ms, 0 VRAM):** Runs one shared INT8 ONNX encoder (`Xenova/bge-small-en-v1.5`, 33 MB) on `CPUExecutionProvider`, feeding two isolated scoring heads in parallel so personal notes never pollute structured DB lookups while hybrid queries naturally trigger both stores.
- **Zero-Drift Personalization (Verified Few-Shot Cache):** Rolling local LanceDB cache of human-approved, non-retried routes. Inspect or delete bad routes instantly—no overnight fine-tuning and zero off-site training.

## Quickstart

```bash
# 1. Create a clean virtual environment and install
python3 -m venv .venv && source .venv/bin/activate
pip install -e . pytest

# 2. Run the automated test suite (uses isolated temporary fixtures)
pytest -v

# 3. Optional: download pre-quantized ONNX INT8 CPU encoder (~33 MB, stored locally in ./data/onnx_models)
switchboard download-models --no-cross-encoder

# 4. Copy and customize config
cp config.example.yaml switchboard.yaml

# 5. Inspect your live graph and route a query
switchboard -c switchboard.yaml inspect-graph
switchboard -c switchboard.yaml route "check Manual S heat pump sizing"

# 6. Run the lightweight local HTTP daemon (keeps graph & ONNX encoder warm in RAM)
switchboard -c switchboard.yaml serve --host 127.0.0.1 --port 8765
```

### Python API Example

```python
from switchboard import CognitiveSwitchboard, SwitchboardConfig

cfg = SwitchboardConfig.from_yaml("switchboard.yaml")
sb = CognitiveSwitchboard(cfg)

decision = sb.route("compare our field notes on static pressure with HVAC cooling load standards")
print(decision.to_json(indent=2))
```

### Rust Outbound Egress Guard (`soft_diode_wall/`)

For deployments that want a compiled Rust egress gate sitting on the outbound end of the router, [soft_diode_wall/](soft_diode_wall/) enforces external read-only TOML rules (per-field clearances, anti-fingerprinting limits, payload/depth ceilings, and red-team regex denylists):

```bash
cd soft_diode_wall
cargo test
cargo run -- edge_test_policy.toml
```

## Support & Commercial Licensing

- **Community Support:** GitHub Issues and Discussions are **community-supported** on a best-effort basis.
- **Commercial Licensing & Turnkey Deployments:** Commercial licenses (without AGPLv3 copyleft obligations) and turnkey air-gapped enterprise deployments are available separately from **IronBench Software, LLC**.

## License

GNU Affero General Public License v3.0 only (`AGPL-3.0-only`). See [LICENSE](LICENSE).
Copyright (C) 2026 IronBench Software, LLC.
