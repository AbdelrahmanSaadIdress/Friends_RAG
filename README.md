<div align="center">

# Friends-RAG

### Multimodal GraphRAG for long-form video

Ask questions about TV episodes and get answers grounded in **scenes, characters and timestamps**, not in a guess.

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/packaging-uv-DE5FE9)
![LangChain](https://img.shields.io/badge/LangChain-OpenAI%20%7C%20Cohere-1C3C3C)
![Neo4j](https://img.shields.io/badge/graph-Neo4j-008CC1?logo=neo4j&logoColor=white)
![Qdrant](https://img.shields.io/badge/vectors-Qdrant%20%7C%20pgvector-DC244C)
![vLLM](https://img.shields.io/badge/VLM-Qwen3--VL%20on%20vLLM-4B8BBE)

</div>

---

## Table of contents

1. [Overview](#1-overview)
2. [Why this project matters](#2-why-this-project-matters)
3. [Project status](#3-project-status)
4. [How it works](#4-how-it-works)
5. [Tech stack](#5-tech-stack)
6. [Project structure](#6-project-structure)
7. [Getting started](#7-getting-started)
8. [Usage](#8-usage)
9. [Configuration](#9-configuration)
10. [Data formats](#10-data-formats)
11. [Design decisions](#11-design-decisions)
12. [Observability with LangSmith](#12-observability-with-langsmith)
13. [Testing](#13-testing)
14. [Known limitations](#14-known-limitations)
15. [Roadmap](#15-roadmap)
16. [Data and legal note](#16-data-and-legal-note)
17. [Acknowledgements](#17-acknowledgements)

---

## 1. Overview

Friends-RAG turns hours of video into a **queryable knowledge base**. It combines three kinds of evidence that no single model captures well on its own:

| Evidence | Source | What it contributes |
|---|---|---|
| **What is seen** | A vision-language model (Qwen3-VL) watches every one-minute clip | Scene, characters, actions, objects, expressions |
| **What is said** | Speech recognition (faster-whisper), aligned to each clip | Dialogue, topics, tone |
| **How it connects** | An LLM extracts entities and relations into a knowledge graph | Who did what, with whom, where, and when |

The result is stored twice, on purpose: as a **Neo4j knowledge graph** for precise, relational questions, and in a **vector database** for semantic search. A hybrid query engine uses the graph first and falls back to vector search, so answers come back with the **episode and time range** they were drawn from.

Characters are **person-grounded**: reference images of the main cast are given to the vision-language model together with each clip, so captions use real character names instead of "a man in a blue shirt".

**Key capabilities**

- End-to-end, resumable ingestion: split, transcribe, align, caption, summarise, extract, index.
- Person-grounded captions from reference images (the cast is whatever images you put in `META_DIR`).
- Hybrid retrieval design: knowledge graph first, vector search as fallback, with answer validation.
- Provider-agnostic stores behind interfaces and factories: swap OpenAI for Cohere, Qdrant for pgvector, without touching the controllers.
- Every record keeps its provenance (episode, group, chunk, `time_steps`), so any answer can be traced back to a moment in a video.
- Fully configurable through one `.env` file, a `Makefile` for every workflow, and a test suite that needs no GPU, database or API key.

---

## 2. Why this project matters

### The problem

Video is the largest and least searchable kind of data most organisations hold. A one-hour episode is roughly 3,600 seconds of pixels and audio, yet the only handles people have on it are a title and a few tags. Typical questions are out of reach:

- *"Show me all scenes where Chandler is using a laptop."*
- *"Did Rachel change her hairstyle?"*
- *"What location was Ross in when he had a dinosaur bone?"*
- *"In which episodes did we see Gunther at Central Perk?"*

Answering them by hand means rewatching the footage.

### Why plain RAG is not enough

The standard recipe (embed the transcript, retrieve the nearest passages, ask an LLM) fails on video for three reasons:

1. **The transcript is only half the story.** Much of what happens on screen is never spoken: who is in the room, what they hold, where they are, what they do.
2. **Similarity search has no notion of structure.** "Which scenes combine *this character*, *this object* and *this place*?" is a relational question. Nearest-neighbour search retrieves passages that *sound* related, not ones that satisfy all three conditions.
3. **Answers need provenance.** Without an episode and a timestamp, an answer cannot be checked and is of little use to anyone who wants to *watch* the moment.

### What this project does differently

| Challenge | Approach |
|---|---|
| Visual content is unsearchable | A VLM writes a structured, person-grounded description of every clip |
| Spoken content lacks context | Subtitles are aligned to the same clip boundaries as the captions |
| Relational questions | Entities and relations are extracted into a Neo4j graph, with `video_name` and `time_steps` on every relationship |
| Fuzzy, semantic questions | Captions, subtitles and group summaries are embedded in a vector index |
| Unreliable answers | Every candidate answer is validated before it is returned |
| Gaps in the graph | Verified answers found through vector search are written back to the graph, so the system improves with use |
| Provenance | Every record carries its episode, group, chunk index and time range |

### Who it is for

The same pattern applies wherever long recordings need to become answerable: media and entertainment archives, lecture and training libraries, meeting and interview recordings, surveillance and broadcast review, and content-moderation or accessibility tooling. TV episodes are used here because they are a demanding test case: recurring characters, many locations, fast dialogue and rich visual detail.

---

## 3. Project status

| Component | Status | Notes |
|---|---|---|
| Video splitting, transcription, subtitle alignment | Implemented | Resumable, atomic writes, covered by tests |
| Person-grounded VLM captioning | Implemented | Qwen3-VL on vLLM, prompt in `stores/vlm/templates` |
| LLM store (OpenAI, Cohere via LangChain) | Implemented | Generation and embeddings, sync and async |
| Vector store (Qdrant, pgvector) | Implemented | Async interface, deterministic record ids |
| Graph store (Neo4j via LangChain) | Implemented | |
| Knowledge-graph and vector indexing (`scripts/indexing.py`) | Implemented | Summaries, entity extraction, embeddings |
| Query engine: `naive_query` and hybrid `query` | In progress | Design documented in [section 4.4](#44-query-engine) |
| Evaluation harness, API service, demo UI | Planned | See the [roadmap](#15-roadmap) |

---

## 4. How it works

### 4.1 End-to-end architecture

```mermaid
flowchart TD
    V["Episode videos (.mp4)"] --> S["Split into 60 s chunks<br/>FFmpeg"]
    V --> T["Transcribe<br/>faster-whisper"]
    T --> A["Align subtitles to chunks"]
    R["Character reference images"] --> C
    S --> C["Caption every chunk<br/>Qwen3-VL on vLLM"]
    A --> C
    C --> G["Group 5 chunks and summarise<br/>captions and subtitles separately"]
    A --> G
    G --> X["Extract entities and relations<br/>LLMGraphTransformer"]
    C --> X
    A --> X
    X --> N[("Neo4j<br/>knowledge graph")]
    G --> E["Embed<br/>Cohere or OpenAI"]
    C --> E
    A --> E
    E --> Q[("Qdrant or pgvector<br/>vector index")]
```

### 4.2 Video preprocessing

Handled by `VideoController`, `SubtitleController` and `PipelineController`.

1. **Splitting.** Each episode is cut into fixed one-minute clips with FFmpeg. By default clips are stream-copied (no re-encoding, so it is fast and lossless); set `REENCODE_CHUNKS=true` for frame-accurate cuts.
2. **Transcription.** The full episode is transcribed once with faster-whisper and cached as `transcript.json`.
3. **Alignment.** Every transcript segment that overlaps a clip's time range is attached to that clip (`subtitles.json`). A sentence that straddles a boundary appears in both clips, so no dialogue is lost.

Every stage is resumable: finished clips, transcripts and captions are reused (`SKIP_EXISTING`), clips are written atomically, and one failing chunk is logged and counted without stopping the episode.

### 4.3 Person-grounded captioning and knowledge construction

**Captioning.** For each clip, `CaptionController` builds one multimodal prompt: the reference images of the cast, the clip itself (sampled at 1 fps, resized to 448x448), and the aligned subtitles as context only. The prompt enforces explicit rules:

- an **uncertainty protocol** (write `unclear` instead of guessing colours or objects);
- **zero redundancy** (describe each character and action once);
- **name integrity** (use only the names from the reference images, otherwise `Unidentified person`);
- **subtitle-visual separation** (subtitles say what is said, the video says what is seen).

The output follows a fixed structure: scene setting, characters present, actions and interactions, objects and props, dialogue context, temporal notes.

**Knowledge construction.** `scripts/indexing.py` and `KnowledgeGraph` then process each episode:

1. **Group and summarise.** Every 5 consecutive chunks are merged; captions and subtitles are summarised separately by an LLM, which removes redundancy and keeps the narrative.
2. **Split.** Summaries, individual captions and individual subtitles are cut into overlapping pieces (recursive splitter, 512 characters, 256 overlap).
3. **Graph.** `LLMGraphTransformer` extracts entities and relationships from each piece. Every relationship is stamped with `video_name`, `time_steps`, `type` and `chunk_index`, and the source text is stored as a `Document` node linked to its entities.
4. **Vectors.** `VectorIndexController` embeds the same pieces and upserts them with their metadata. Record ids are built from position (episode, type, group, chunk, piece), so re-running the indexer **updates records instead of duplicating them**.

### 4.4 Query engine

> Status: in progress. This section documents the design the engine is being built to.

Two entry points on `KnowledgeGraph`:

- **`naive_query(question)`**: a single-shot baseline. A `GraphCypherQAChain` turns the question into Cypher using the restricted prompt, runs it on Neo4j and returns the answer with the intermediate steps. It is the reference point for evaluating the hybrid engine.
- **`query(question)`**: the hybrid engine below.

```mermaid
flowchart TD
    Q["User question"] --> RW["Rewrite<br/>schema-aligned candidates plus a refined query"]
    RW --> GR{"Graph answer valid?<br/>Cypher chain, then restricted Cypher chain"}
    GR -- yes --> A1["Answer with episode and time steps"]
    GR -- no --> VS["Vector search<br/>captions, subtitles and summaries"]
    VS --> RV{"Revisit top clips with a video-capable model<br/>valid answer?"}
    RV -- yes --> A2["Answer"]
    RV -- no --> RG["Answer from the retrieved text"]
    RG --> VL{"Valid?"}
    VL -- yes --> A3["Answer"]
    VL -- no --> NO["I don't know"]
    A2 --> LR["Write verified facts back to Neo4j"]
    A3 --> LR
```

1. **Rewrite.** An LLM turns the question into several candidate queries aligned with the live graph schema, plus one refined natural-language query (`USER_QUERY_REWRITE_PROMPT`).
2. **Graph first.** Each candidate is tried with a free Cypher chain and then with the restricted chain (`CYPHER_GENERATION_RESTRICTED_PROMPT`). The restricted prompt encodes the data model: metadata lives on relationships, every query starts from `Document -[:MENTIONS]->`, matching is fuzzy and case-insensitive, results are de-duplicated.
3. **Validate.** `Answer_Validity_Prompt` makes an LLM judge whether an answer really addresses the question. Only a `VALID` answer is returned.
4. **Vector fallback.** If the graph cannot answer, the refined query is embedded and the nearest captions, subtitles and summaries are retrieved with their episode and time range.
5. **Revisit (optional).** For the top hits, the original clip and the character references can be sent to a video-capable model to regenerate a caption focused on the question. This needs a model that accepts video input.
6. **Graph learning.** A validated answer that came from a fallback is converted into entities and relationships and written back to Neo4j (marked as learned from a question), so the same question is answered by the graph next time.

**Example questions** the graph is designed for:

```text
Show me all scenes where Chandler is using a laptop.
Did Rachel change her hairstyle?
What location was Ross in when he had a dinosaur bone?
In which episodes did we see Gunther at Central Perk?
```

---

## 5. Tech stack

| Layer | Technology |
|---|---|
| Video processing | FFmpeg / ffprobe |
| Speech recognition | faster-whisper |
| Vision-language model | Qwen3-VL-4B-Instruct served in-process by vLLM, `qwen-vl-utils` |
| LLM orchestration | LangChain (`langchain-openai`, `langchain-cohere`, `langchain-experimental`, `langchain-neo4j`) |
| Generation and embeddings | OpenAI (or any OpenAI-compatible endpoint) and Cohere, selectable independently |
| Graph database | Neo4j 5 with APOC |
| Vector database | Qdrant (local or server) or PostgreSQL with pgvector, behind one async interface |
| Configuration | pydantic-settings, `.env` |
| Packaging and tooling | uv, Make, Docker (for local services) |
| Testing | pytest |
| Tracing | LangSmith (optional) |

---

## 6. Project structure

```text
.
├── Makefile                     # every workflow as a one-line command
├── pyproject.toml
├── uv.lock
├── src/
│   ├── .env.example             # all settings, documented
│   ├── controllers/             # business logic
│   │   ├── BaseController.py
│   │   ├── VideoController.py        # discover, probe, split (FFmpeg)
│   │   ├── SubtitleController.py     # align transcript to chunks, cache transcript
│   │   ├── CaptionController.py      # build the multimodal prompt, run the VLM
│   │   ├── PipelineController.py     # split -> transcribe -> caption, resumable
│   │   └── VectorIndexController.py  # embed and upsert, deterministic ids
│   ├── stores/                  # provider layer: interface + factory + providers
│   │   ├── transcription/            # faster-whisper
│   │   ├── vlm/                      # Qwen3-VL on vLLM, prompt templates (locales/en)
│   │   ├── llm/                      # OpenAI and Cohere through LangChain
│   │   ├── vectordb/                 # Qdrant and pgvector, async
│   │   └── graphdb/                  # Neo4j through LangChain
│   ├── models/                  # enums and dataclass schemas
│   ├── helpers/                 # typed settings (pydantic-settings)
│   ├── utils/                   # logging, runtime patches, text helpers
│   └── scripts/                 # entry points
│       ├── process_videos.py         # split / transcribe / caption CLI
│       ├── indexing.py               # build the graph and the vector index
│       ├── knowlegeGraph.py          # KnowledgeGraph: indexing and query engine
│       ├── prompts.py                # summary, validity, rewrite and Cypher prompts
│       └── check_connections.py      # smoke-test LLM, vector DB and Neo4j
└── tests/                       # pytest, no GPU, database or API key required
```

The `stores` layer follows one pattern everywhere: an **interface** (the contract), a **factory** (chooses a provider from settings) and **providers** (the implementations). Adding a backend means one new class and one enum value.

---

## 7. Getting started

### Prerequisites

| Requirement | Needed for |
|---|---|
| Python 3.10 or newer | everything |
| [uv](https://docs.astral.sh/uv/) | dependency management |
| FFmpeg and ffprobe on `PATH` | splitting and probing videos |
| NVIDIA GPU with CUDA | the captioning stage only (vLLM) |
| Docker | optional local Neo4j, Qdrant and pgvector |
| OpenAI and/or Cohere API key | summaries, graph extraction, embeddings |

On Windows, use WSL2.

### Install

```bash
git clone <your-repository-url>
cd Friends_RAG
make install          # uv sync
make env              # creates src/.env from src/.env.example (never overwrites)
```

### Start the backing services

Neo4j is required. Qdrant has a zero-setup local mode, so a server is optional; pgvector is an alternative.

```bash
make neo4j-up NEO4J_PASSWORD='choose-a-password'   # Neo4j 5 + APOC on :7474 / :7687
make qdrant-up                                      # optional, Qdrant server on :6333
make pgvector-up                                    # optional, instead of Qdrant
```

### Configure

Edit `src/.env`:

1. Put the API keys in `OPENAI_API_KEY` and/or `COHERE_API_KEY`.
2. Set `NEO4J_PASSWORD` to the password you chose.
3. Point `VIDEOS_DIR`, `OUTPUT_DIR` and `META_DIR` at your folders.
4. Put one image per character in `META_DIR`, named after the character (for example `Monica Geller.png`). The file name becomes the name used in the prompt.
5. To use Qdrant server mode, set `VECTOR_DB_URL=http://localhost:6333`.

### Verify

```bash
make check            # LLM, vector DB and Neo4j
```

`make check-llm`, `make check-vectordb` and `make check-graphdb` test one backend at a time. The LLM check also confirms that `EMBEDDING_MODEL_SIZE` matches what the embedding model returns.

---

## 8. Usage

### Run the ingestion pipeline

```bash
make pipeline VIDEOS_DIR=/data/episodes META_DIR=/data/meta LIMIT=1   # try one video first
```

The three stages can be run separately, which lets you transcribe on a CPU machine and caption later on a GPU machine:

```bash
make split        # FFmpeg, CPU
make transcribe   # faster-whisper, aligns subtitles to chunks
make caption      # Qwen3-VL on vLLM, needs a GPU and the two stages above
make rerun        # recompute everything, ignoring results already on disk
```

Re-running any command resumes where it stopped.

### Build the knowledge graph and the vector index

```bash
make index        # python -m scripts.indexing
```

### All commands

Run `make help` for the list. Highlights:

| Command | What it does |
|---|---|
| `make install` / `make env` | Install dependencies / create `src/.env` |
| `make pipeline` | Split, transcribe and caption (accepts `VIDEOS_DIR`, `OUTPUT_DIR`, `META_DIR`, `CHUNK_DURATION`, `LIMIT`, `LOG_LEVEL`, `ARGS`) |
| `make split` / `transcribe` / `caption` / `rerun` | Run one stage, or recompute everything |
| `make index` | Build the graph and the vector index |
| `make check`, `check-llm`, `check-vectordb`, `check-graphdb` | Connection checks |
| `make test`, `test-unit`, `test-qdrant`, `test-pgvector`, `test-llm`, `test-graphdb`, `test-live` | Test suites |
| `make qdrant-up` / `pgvector-up` / `neo4j-up` | Start a local service in Docker |
| `make qdrant-down` / `pgvector-down` / `neo4j-down` / `services-down` | Stop services (data volumes are kept) |
| `make clean` | Remove caches and logs, never your data |

### Browse the graph

Open Neo4j Browser at <http://localhost:7474> and try:

```cypher
MATCH (d:Document)-[r:MENTIONS]->(p:Person)
WHERE toLower(p.id) CONTAINS "chandler"
RETURN DISTINCT r.video_name, r.time_steps, d.text AS document_context
```

---

## 9. Configuration

All settings live in `src/.env` (see `src/.env.example`) and are read by `helpers/config.py`. Paths may be absolute or relative to `src/`.

**Paths and ingestion**

| Variable | Default | Description |
|---|---|---|
| `VIDEOS_DIR` | `assets/videos` | Source videos |
| `OUTPUT_DIR` | `assets/output` | Chunks, transcripts and captions |
| `META_DIR` | `assets/meta` | Character reference images, `<Name>.png` |
| `CHUNK_DURATION` | `60` | Chunk length in seconds |
| `REENCODE_CHUNKS` | `false` | `true` for frame-accurate cuts (slower) |
| `SKIP_EXISTING` | `true` | Resume: reuse work already on disk |
| `VIDEO_EXTENSIONS` | `.mp4` | Comma-separated list |

**Transcription**

| Variable | Default | Description |
|---|---|---|
| `WHISPER_MODEL` | `base` | faster-whisper model size |
| `WHISPER_DEVICE` | `cpu` | `cpu` or `cuda` |
| `WHISPER_COMPUTE_TYPE` | `int8` | `int8`, `float16`, ... |
| `WHISPER_BEAM_SIZE` | `5` | Beam size |

**Vision-language model**

| Variable | Default | Description |
|---|---|---|
| `VLM_MODEL_ID` | `Qwen/Qwen3-VL-4B-Instruct` | Hugging Face model id |
| `VLM_DTYPE` | `half` | vLLM dtype |
| `VLM_MAX_MODEL_LEN` | `10000` | Context length |
| `VLM_GPU_MEMORY_UTILIZATION` | `0.90` | Fraction of GPU memory vLLM may use |
| `VLM_TEMPERATURE` / `VLM_TOP_P` / `VLM_TOP_K` / `VLM_MAX_TOKENS` | `0.2` / `0.95` / `50` / `1200` | Sampling |
| `VLM_VIDEO_FPS` / `VLM_VIDEO_FRAME_SIZE` | `1.0` / `448` | Frames sampled per second, frame size |

**LLM (generation and embeddings are chosen independently)**

| Variable | Default | Description |
|---|---|---|
| `GENERATION_BACKEND` | `OPENAI` | `OPENAI` or `COHERE` |
| `EMBEDDING_BACKEND` | `COHERE` | `OPENAI` or `COHERE` |
| `OPENAI_API_KEY` / `OPENAI_API_URL` | empty | Key; optional base URL for OpenAI-compatible servers |
| `COHERE_API_KEY` | empty | Key |
| `GENERATION_MODEL_ID` | `gpt-4o-mini` | Chat model |
| `EMBEDDING_MODEL_ID` | `embed-multilingual-light-v3.0` | Embedding model |
| `EMBEDDING_MODEL_SIZE` | `384` | **Must equal the embedding model's output size** |
| `EMBEDDING_BATCH_SIZE` | `32` | Texts per embedding request |
| `GENERATION_DEFAULT_MAX_TOKENS` / `GENERATION_DEFAULT_TEMPERATURE` | `512` / `0.1` | Generation defaults |

**Vector database**

| Variable | Default | Description |
|---|---|---|
| `VECTOR_DB_BACKEND` | `QDRANT` | `QDRANT` or `PGVECTOR` |
| `VECTOR_DB_COLLECTION` | `video_chunks` | Collection (table) name |
| `VECTOR_DB_DISTANCE_METHOD` | `cosine` | `cosine` or `dot` |
| `VECTOR_DB_URL` / `VECTOR_DB_API_KEY` | empty | Qdrant server; empty URL means local mode |
| `VECTOR_DB_PATH` | `assets/vectordb` | Local Qdrant folder |
| `VECTOR_DB_INDEX_METHOD` | `hnsw` | pgvector index: `hnsw` or `ivfflat` |
| `VECTOR_DB_PGVEC_INDEX_THRESHOLD` | `100` | Rows before the pgvector index is built |
| `POSTGRES_HOST` / `PORT` / `USER` / `PASSWORD` / `DB` | `localhost` / `5432` / empty | pgvector connection |

**Graph database**

| Variable | Default | Description |
|---|---|---|
| `NEO4J_URI` | `bolt://localhost:7687` | Bolt URI |
| `NEO4J_USER` / `NEO4J_PASSWORD` | `neo4j` / empty | Credentials |
| `NEO4J_DATABASE` | `neo4j` | Database name |

**Runtime**

| Variable | Default | Description |
|---|---|---|
| `LOG_LEVEL` / `LOG_FILE` | `INFO` / `video_processing.log` | Logging |
| `VLLM_DISABLE_MULTIPROCESSING` | `true` | Keep vLLM in-process so errors are visible |
| `TEMPLATE_LANGUAGE` | `en` | Prompt template language |

---

## 10. Data formats

### Pipeline output

```text
<OUTPUT_DIR>/<episode>/
├── transcript.json            # full-episode transcript (cached)
├── all_captions.json          # every chunk's caption, subtitles and time range
└── chunk_00001/
    ├── 00001.mp4
    ├── subtitles.json         # segments overlapping this chunk
    ├── caption.json
    └── structured_caption.txt # human-readable caption
```

`caption.json` (values are illustrative):

```json
{
  "episode": "1x01 - The One Where Monica Gets A Roommate",
  "chunk_name": "chunk_00001",
  "chunk_index": 1,
  "start": 0.0,
  "end": 60.0,
  "video_path": ".../chunk_00001/00001.mp4",
  "subtitles": "...",
  "caption": "SCENE SETTING: ...",
  "model_id": "Qwen/Qwen3-VL-4B-Instruct"
}
```

### Graph model (Neo4j)

- **Entity nodes** extracted by the LLM (typically people, objects and locations).
- **`Document` nodes** holding the source text, linked to the entities they mention by `MENTIONS`.
- **Relationship properties:** `video_name`, `time_steps`, `type` (`caption`, `subtitles`, `caption_summary`, `subtitle_summary`) and `chunk_index` when the text comes from a single chunk. Keeping the provenance on the relationship is what lets a graph answer name the episode and the moment.

### Vector record

| Field | Content |
|---|---|
| `chunk_id` | Deterministic string, for example `<episode>/caption/g0/c3/p0` (episode, type, group, chunk, piece) |
| `text` | The embedded piece of text |
| `metadata` | `video_name`, `type`, `group_index`, `chunk_index`, `time_steps`, piece index, size and chunking method |
| `vector` | `EMBEDDING_MODEL_SIZE` floats |

---

## 11. Design decisions

- **Hybrid on purpose.** Graph retrieval is precise for relational questions but only knows what extraction captured; vector retrieval is forgiving but structure-blind. Using the graph first and the vector index as a fallback, and learning from the fallback, covers both.
- **Provider abstraction.** Interfaces, factories and providers keep controllers independent of vendors. The same code runs against OpenAI or Cohere, and against Qdrant or pgvector.
- **Idempotent indexing.** Record ids derive from *position*, never from content. LLM summaries differ on every run, so a content hash would create a new record each time; positional ids make re-runs overwrite.
- **Async stores, synchronous callers.** The vector providers are async. `VectorIndexController` runs them on one private event loop so scripts and notebooks can call a plain `index_chunks(...)`, and the database client always sees the same loop.
- **Prompt-based graph extraction.** `LLMGraphTransformer` runs with `ignore_tool_usage=True` (it parses JSON from plain model output). Not every chat model supports structured output the way the tool-calling path expects; for example `ChatCohere` ignores `include_raw`. This keeps extraction model-agnostic.
- **Fail loudly.** Rejected upserts, wrong embedding sizes, duplicate ids and length mismatches raise errors instead of silently dropping data.
- **Safe by construction.** FFmpeg is invoked with argument lists, never shell strings, so paths with spaces or quotes are fine. SQL identifiers are validated before they are interpolated.
- **Testable without infrastructure.** Providers are tested with fakes, so the suite runs anywhere; live tests are opt-in.

---

## 12. Observability with LangSmith

Tracing is optional. Add these to `src/.env`:

```bash
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=<your key>
LANGSMITH_PROJECT=Friends_RAG
LANGSMITH_ENDPOINT=https://api.smith.langchain.com   # EU workspaces: https://eu.api.smith.langchain.com
```

Three details matter, because tracing otherwise stays off without any error:

1. LangChain reads **`os.environ`**, not the pydantic settings object. Call `load_dotenv()` (the entry scripts do) **before the first LangChain call**; values set afterwards are ignored.
2. The flag must be exactly lowercase **`true`**. `True` and `1` do not enable tracing.
3. The API key and project must be present in the same process that makes the call.

Traces send prompts, captions and transcripts to LangSmith, so enable tracing deliberately.

---

## 13. Testing

```bash
make test           # whole suite
make test-live      # also lists why live tests were skipped
```

The suite needs no GPU, database or API key. It covers:

- video chunk planning and subtitle alignment;
- the caption prompt (reference images, video part, subtitles, cast names);
- the Qdrant provider on in-memory Qdrant: search order, score threshold, upsert, delete;
- the pgvector provider against a fake session: generated SQL, parameters, batching, index creation, name validation;
- the LLM providers with fake LangChain models: history conversion, defaults, caching, embedding batching, document versus query embeddings, plus real LangChain objects built with dummy keys to catch wiring errors;
- the Neo4j store against a fake graph;
- `VectorIndexController`: deterministic ids, idempotent re-indexing, blank-text handling, loud failures, lifecycle.

Optional live tests run only when their environment is set:

| Test | Set |
|---|---|
| pgvector on a real database | `PGVECTOR_TEST_URL=postgresql+asyncpg://user:pass@host:5432/db` |
| OpenAI | `OPENAI_API_KEY` |
| Cohere embeddings | `COHERE_API_KEY` |
| Neo4j | `NEO4J_PASSWORD` (and optionally `NEO4J_URI`) |

---

## 14. Known limitations

- **Identity comes from the VLM.** Characters are matched to reference images by the model and can be wrong; the prompt tells it to answer `Unidentified person` when unsure, but there is no separate face-recognition step yet.
- **Fixed one-minute chunks.** Scenes do not align with minute boundaries. With stream copy, cuts also land on keyframes rather than exact frames (`REENCODE_CHUNKS=true` fixes the latter).
- **ASR quality.** Whisper `base` is fast, not perfect, and does not label speakers.
- **Extraction depends on the LLM.** Graph quality follows the model and the prompt. Entity types are unrestricted, so naming can vary between runs.
- **Cost scales with the library.** Each group of five chunks needs two summaries plus entity extraction per text piece. Use `LIMIT` to try one episode first.
- **Local Qdrant is single-process.** Use a Qdrant server (`make qdrant-up`) for concurrent access.
- **The query engine is still being built** (see [section 3](#3-project-status)).

---

## 15. Roadmap

- [ ] Finish `naive_query` and hybrid `query` with provenance in every answer
- [ ] Evaluation harness: retrieval recall@k, answer faithfulness, character-identification accuracy, and `naive_query` versus hybrid `query`
- [ ] Face detection and clustering (for example InsightFace) feeding identities to the VLM
- [ ] Scene-boundary chunking instead of fixed windows
- [ ] Structured JSON captions through guided decoding, so characters, locations and objects become filterable metadata
- [ ] Hybrid lexical plus dense retrieval with a reranker
- [ ] FastAPI service, Dockerfile and CI running the test suite
- [ ] Demo UI that plays the video at the cited timestamp

---

## 16. Data and legal note

This repository contains **code only**. No video, subtitle or image data is distributed, and the example questions refer to a TV series purely as a demonstration domain. You must supply your own footage and character images and are responsible for having the right to process them. The project is intended for research and educational use; respect the copyright of any material you index.

---

## 17. Acknowledgements

The overall approach (a person-grounded VLM captioning step, a knowledge graph built with `LLMGraphTransformer`, and a graph-first hybrid query with vector fallback and graph backfilling) is inspired by the open-source **Multimodal-GraphRAG** project. This repository is an independent implementation with its own provider architecture, resumable pipeline and test suite.

Built by [AbdelrahmanSaadIdress](https://github.com/AbdelrahmanSaadIdress).