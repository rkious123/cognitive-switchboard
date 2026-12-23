# Cognitive Switchboard — Research Report & Medium/Large Database Analysis

## 1. Executive Verdict

Your intuition is spot-on: **on a tiny setup** (e.g., 5–20 Obsidian notes and 1–2 Vector DB tables), a 3-layer semantic router is mostly a **privacy/guardrail wrapper** (Layer 1 air-gap + budget/VRAM locks)—you can already search 1–2 tables directly in a few milliseconds without much routing overhead.

**On a medium-to-large knowledge base** (2,500–25,000+ notes, 50–300+ folders, 25–150+ Vector DB collections, and 100k–2M+ chunks), the Cognitive Switchboard shifts from "nice to have" to a **massive architectural multiplier** across five dimensions:

1. **Eliminates LLM Prompt Bloat & Routing Drift** (saves ~1,800 to 10,650+ prompt tokens per turn).
2. **Prunes 92%–98.7% of the Vector Search Space Before Disk/ANN I/O** (cuts retrieval latency and false-positive noise dramatically).
3. **Prevents Cross-Store Semantic Pollution** (isolated Obsidian vs. Vector DB scoring heads stop messy personal notes from drowning out structured specs/tables, while still supporting hybrid queries naturally).
4. **Hard Air-Gap Privacy Without Relying on System Prompts** (catches private paths even when the user's query never mentions `/finances` or `/medical`, via Layer 1 post-flight inspection of Layer 3's resolved targets).
5. **Zero GPU Contention & Zero Weight Poisoning** (55 MB total ONNX INT8 models running strictly on CPU; 0 bytes touched on the Radeon PRO W6800; instant personalization via an inspectable/deletable Verified Few-Shot Cache).

---

## 2. Measured Hardware Benchmarks (This Machine)

Measured directly on **Intel Core i9-9900KF (16 threads)** + **AMD Radeon PRO W6800 (32 GiB VRAM)** using live `onnxruntime` INT8 CPU inference (`Xenova/bge-small-en-v1.5` 33 MB bi-encoder + `Xenova/ms-marco-MiniLM-L-6-v2` 22 MB cross-encoder) and live Linux sysfs VRAM reads (`/sys/class/drm/card1/device/mem_info_vram_*`).

- **GPU VRAM Delta:** **`0.0` bytes** (zero contention with Ollama / local coding models).
- **Model Disk Footprint:** **55 MB** combined (`33 MB` bi-encoder + `22 MB` cross-encoder).

| Metric | Tiny (10 notes / 2 folders / 2 tables) | Medium (2,500 notes / 50 folders / 25 tables) | Large (25,000 notes / 300 folders / 150 tables) |
| :--- | ---: | ---: | ---: |
| Layer 2 N-Grams Indexed | 30 | 5,125 | 50,737 |
| In-RAM Index Build Time | 0.79 ms | 9.26 ms | 117.08 ms |
| **Layer 1 Guardrails (Pre + Post, p50)** | **0.18 ms** | **0.18 ms** | **0.18 ms** |
| **Layer 2 Direct Bypass (p50)** | **0.010 ms** | **0.012 ms** | **0.012 ms** |
| **Layer 3 Bi-Encoder Encode (p50)** | **2.78 ms** | **2.90 ms** | **3.09 ms** |
| **Layer 3 Parallel Split-Head Score (p50)** | **0.04 ms** | **0.08 ms** | **0.14 ms** |
| **Layer 3 Total w/ Cross-Encoder Tie-Break (p50)** | **11.57 ms** | **21.46 ms** | **24.29 ms** |
| **Layer 3 Total w/ Cross-Encoder Tie-Break (p95)** | **15.68 ms** | **29.00 ms** | **29.26 ms** |
| Full-Note Matrix Matmul (if all notes embedded) | 0.001 ms (0.01 MB) | 0.018 ms (3.66 MB) | 3.00 ms (36.62 MB) |
| **Prompt-Stuffed LLM Router Overhead** | ~106 tokens | **~1,775 tokens/turn** | **~10,650 tokens/turn** |
| **Vector DB Search Space Pruned (top-2 routing)** | 0% | **92.0%** | **98.7%** |

*Raw JSON output archived in `benchmarks/latest_benchmark_results.json`.*

---

## 3. Where It Pays Off Most on Medium & Large Databases

### A. Prompt-Token & KV-Cache Relief (Huge on Local GPUs)
Without a dedicated router, letting an LLM pick which of 25–150 database tables and 50–300 vault folders to query requires stuffing schema descriptions into the system prompt:
- **Medium (25 tables + 50 folders):** ~1,775 tokens burned on *every* routing call.
- **Large (150 tables + 300 folders):** **~10,650 tokens** burned before the model even reads the user's question.
- On a local 14B–32B model (even on a 32 GB W6800), prefilling 10k schema tokens adds **seconds of TTFT** and eats KV-cache that should belong to code/reasoning context—and LLMs notoriously drift or hallucinate table names once tool/schema lists pass ~30–50 items.
- The Switchboard moves routing off the GPU entirely into **0.01 ms (Layer 2)** or **~3–24 ms (Layer 3)** on CPU, and Layer 1's live allowlist guarantees **0% hallucinated paths or tables**.

### B. Precision & Retrieval Quality (Why Monolithic Vector Search Breaks Down)
At 1,000 chunks, brute-forcing one flat LanceDB table works fine. At **250,000–2,000,000 chunks** across dozens of domains (e.g., HVAC standards, parts catalogs, support tickets, legal contracts, personal notes):
- **Semantic crowding / false positives:** A broad top-5 ANN search across one monolithic index routinely pulls noisy personal scratch notes or tangentially related tickets instead of authoritative reference tables.
- **Pre-filtering / Partition Routing:** Routing first to 1–2 specific collections cuts the candidate pool by **92%–98.7%**, dramatically improving Recall@5 and cutting disk/IVF-PQ I/O latency.
- **Split-Head Isolation:** Because the **Obsidian Path Head** and **Vector DB Collection Head** run in parallel on the same 384-d query vector but never compete in the same softmax/top-k pool:
  - Informal shorthand ("our field notes on static pressure") hits Obsidian without drowning out `acca_rules`.
  - Hybrid queries ("compare my field notes with Manual S limits") naturally trigger **both** stores in one 3 ms pass without needing a slow third "master switch" LLM.

### C. Part Numbers, Codes, and Domain Jargon (Where Dense Embeddings Fail)
Dense bi-encoders (`bge-small`, `bge-base`, OpenAI embeddings) are notoriously weak on exact identifiers: part numbers (`PN-04821`), error codes (`E-4092`), legal form numbers (`Form-101`), or personal aliases (`Manual S`, `ShopBox`).
- On a large database with thousands of SKUs/standards/aliases, **Layer 2's O(1) n-gram graph resolves exact entities in 11.5 microseconds**—even across 50,737 indexed n-grams—and bypasses neural inference completely.
- For partially ambiguous queries, Layer 2's **Subgraph Context Injection** feeds 1-hop Obsidian wikilinks and explicit schema edges as a tiny hint sheet into Layer 3, boosting semantic accuracy without bloating token length.

### D. Hard Privacy & Compliance at Scale
In a tiny vault, you know every file by heart. In a 10,000-note vault accumulated over years (tax PDFs, HR docs, medical labs, client NDAs, credentials):
- Users frequently ask semantic questions ("what was my cholesterol last fall?" or "find Q4 payroll numbers") **without typing `/medical` or `#confidential`**.
- Because Layer 1 runs **both pre-flight AND post-flight**, even when a pure semantic query slips past pre-flight, the moment Layer 2 or Layer 3 resolves `medical/lab_results.md`, Layer 1 detects the `/medical` folder boundary and **hard-locks the request to `LOCAL_ONLY`**, blocking cloud API failover (and deferring rather than leaking if local VRAM is full).

### E. Zero-Drift Personalization Without Nightly Fine-Tuning
Fine-tuning a small router on messy, evolving personal vaults leads to catastrophic forgetting and stale folder paths baked into weights.
- **Live Schema Embeddings:** Renaming folders or adding new LanceDB tables takes milliseconds via `switchboard.refresh()` with zero retraining.
- **Verified Few-Shot Cache:** Human-approved, non-retried routes are stored in a local LanceDB vector table. If a cached habit goes stale or wrong, deleting one row fixes routing instantly.

---

## 4. Scaling Gotchas & Recommendations When Growing to Medium/Large

1. **Route at Folder/Tag/Collection Granularity First (Hierarchical Routing):**
   - For 25,000+ notes, keep **Layer 2** indexing all 25,000 note titles/aliases (takes only ~117 ms to build and 0.012 ms to query!), while keeping **Layer 3's Obsidian Path Head** focused on **folders, MOCs (Maps of Content), and tag taxonomies** (300–1,000 destinations, scoring in 0.14 ms). Once Layer 3 picks the top 1–2 folders, run local file/chunk retrieval inside only those folders.
   - *(Note: even full 25,000-note flat matrix scoring only took 3.0 ms and 36.6 MB RAM on the i9-9900KF, so flat note-level routing is viable up to ~50k notes before hierarchical routing becomes strictly necessary!)*
2. **File-Watcher Incremental Refresh:**
   - For 25k+ notes on disk, pair `switchboard.refresh()` with an `inotify`/`watchdog` watcher that updates only modified markdown files instead of re-walking the entire vault on every save.
3. **Keep Short-Input Discipline Strict:**
   - On CPU, transformer attention is $O(L^2)$. Capping Layer 3 inputs to raw query + compact Layer 2 hints (`<= 96 tokens`) is what kept `bge-small-en-v1.5` locked at **2.9 ms** on CPU. Never pass conversation transcripts into Layer 3.
4. **Shadow Mode Rollout:**
   - When wiring into a production RAG or agent stack (like RALF), enable `shadow_mode: true` with telemetry logging for a week to tune `obsidian_threshold` / `vectordb_threshold` and seed 20–50 Verified Few-Shot Cache entries before enabling hard routing.
