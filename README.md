# Contextual ads

Pipeline for extracting **visual** and **audio** context from TV/movie clips with Google Gemini (Vertex AI), storing structured features in PostgreSQL and Milvus, and running similarity search for contextual advertising workflows.

## What this repo does

- **Frame path (`GeminiInfer`)**: Samples one PNG frame per second for each chunk of video (default chunk size: 5 seconds), runs prompts 1–2 from `prompts/`, writes JSON under `{chunk_size}_frames/`, and can merge results to Excel (`process_to_excel`).
- **Audio path (`GeminiAudioInfer`)**: Splits the same media into fixed-length WAV chunks (default 5 s), runs prompts 3–4 from `prompts/`, writes JSON under `{chunk_size}_audio/`, and merges to Excel (`process_audio_to_excel`).
- **Orchestration**: PostgreSQL-backed job queue (`pipeline_audio_jobs`) drives download → **audio inference** → DB insertion. The queued worker (`inference_stage.py`) runs **audio** inference only. Frame inference is run separately via `python -m utils.inference`, `utils/inference/gemini_frames.py`, or tools like `correct_outputs.py`.

### Architecture (conceptual)

```text
Media files → [Download] → [Gemini: frames + audio prompts] → JSON / Excel
                                                      ↓
                              PostgreSQL (structured rows) + Milvus (embeddings)
                                                      ↓
                              basic_search / advanced_search (semantic + features)
```

- **Postgres** holds tabular features and metadata keyed by asset IDs (e.g. audio chunk IDs).
- **Milvus** holds dense embeddings for semantic search and per-feature vector search; collection names follow patterns described under [Search](#search).

## Pipeline (batch / production)

Order used in production scripts (see `FLOW.txt`):

| Step | Script | Purpose |
|------|--------|---------|
| 1 | `create_job_list.py` | Build job list from config; create Postgres tables (including audio features table). |
| 2 | `enqueue_jobs.py` | Insert rows into `pipeline_audio_jobs` with S3 keys / filenames. |
| 3 | `download_stage.py` | Resolve each job’s `local_path` (S3 or local mirror). |
| 4 | `inference_stage.py` | Run `GeminiAudioInfer`: prompts 3–4, JSON under `{chunk_size}_audio/`, optional Excel. |
| 5 | `db_insertion_stage.py` | Read processed Excel; insert into Postgres + Milvus; optional feature collections. |

**Job queue**: `utils/job_queue.py` uses table `pipeline_audio_jobs` with stages such as `download`, `inference`, `db_insertion`.

## Prerequisites

- **Python** 3.10+ (3.11 tested)
- **ffmpeg** and **ffprobe** on `PATH` (frame extraction and probes)
- **Tesseract** OCR if you use bottom-of-frame timecode extraction in `utils/video_metadata.py` (`extract_timecode`)
- **Google Cloud / Vertex AI**: `google-genai` with Vertex enabled; application default credentials or a service account with Vertex access; project/location must match `GeminiInfer` / `GeminiAudioInfer` (defaults are in `utils/inference/` modules).
- **PostgreSQL** and **Milvus** for ingestion and search (see [Environment variables](#environment-variables)).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Copy and fill **`.env`** for database and cloud credentials. Do not commit `.env` (see `.gitignore`).

Point YAML configs in **`configs/`** at your bucket/prefixes and paths (`download_dir`, `network`, `media_type`, `language`, `channel`, etc.). Example: `configs/movies_hindi.yaml`.

## Environment variables

Used by `utils/db.py`, `basic_search_v1.py`, and `advanced_search_v1.py` (load via `python-dotenv`):

| Variable | Purpose |
|----------|---------|
| `DB_NAME` | PostgreSQL database name |
| `DB_USER` | PostgreSQL user |
| `PASSWORD` | PostgreSQL password |
| `HOST` | PostgreSQL host |
| `PORT` | PostgreSQL port |
| `MILVUS_HOST` | Milvus gRPC host |
| `MILVUS_PORT` | Milvus gRPC port (often `19530`) |

Vertex / Google auth typically uses **Application Default Credentials** (e.g. `gcloud auth application-default login`) or **`GOOGLE_APPLICATION_CREDENTIALS`** pointing to a service account JSON file. Align the GCP project with the `project=` argument passed to `genai.Client` in `utils/inference/`.

## Inference details

| Aspect | Frames (`GeminiInfer`) | Audio (`GeminiAudioInfer`) |
|--------|------------------------|----------------------------|
| Prompts | `prompt1.txt`, `prompt2.txt` | `prompt3.txt`, `prompt4.txt` (see `infer_all_audio` using last two prompts) |
| Output dirs | `{chunk_size}_frames/` | `{chunk_size}_audio/` |
| Excel merge | `process_to_excel` | `process_audio_to_excel` |

- **Chunk size** defaults to 5 seconds; configurable on the infer classes.
- **Raw JSON** is written under `raw_json_outputs/<network>/<media_type>/<language>/…` (ignored by git via `.gitignore`).
- **Processed Excel** is written under `processed_outputs/…`.

Local smoke test (no Gemini): ffmpeg can generate a short MP4; `extract_frames_as_bytes` and `GeminiAudioInfer.read_audio_chunk` validate media handling.

## Search

### `basic_search_v1.py` (audio / semantic)

- Embeds **semantic_queries** with SentenceTransformer (`all-mpnet-base-v2`).
- Searches Milvus using a collection name shaped as  
  `{network}_{media_type}_{language}[_{channel}]_audio`  
  (see `basic_search()` in `basic_search_v1.py`).
- Fetches matching rows from **Postgres** (table name aligned with that collection) and applies rolling-window aggregation from `utils/search_aggregation.py`.

Connections to Milvus and Postgres are created **lazily** on first search (so imports do not require a live server until you run a query).

### `advanced_search_v1.py` (description + features)

- Combines optional **description** search (`raw_basic_search`) with **feature** queries.
- **Feature** search uses Milvus collections named by **feature** (e.g. objects), plus SQL against Postgres for array-style feature fields—see `feature_search()` and `raw_feature_search()` in the code.
- Query strings can use **comma** for OR-style expansion and **+** for AND-style expansion inside `feature_search()`.

### Query file: `queries/search_queries.yaml`

| Section | Keys (typical) | Role |
|---------|----------------|------|
| Top level | `pipeline_config` | Path to a dataset YAML under `configs/` (network, media_type, language, etc.). |
| `basic_search` | `movies`, `semantic_queries`, `threshold`, `wsize`, `output_excel` | Drives `python basic_search_v1.py`. |
| `advanced_search` | `movies`, `desc_query`, `feature_query`, `sim_threshold`, `wsize`, `network`, `media_type`, `language`, `channel` | Drives `python advanced_search_v1.py`. |

Run from repo root:

- `python basic_search_v1.py` — reads `basic_search` block; writes `output_excel`.
- `python advanced_search_v1.py` — reads `advanced_search` block.

To load a different YAML: `utils.query_config.load_search_queries("/path/to/file.yaml")` (adjust the scripts if you want a CLI flag).

## End-to-end runner (LangGraph)

`run_e2e_langgraph.py` runs a small **LangGraph** workflow: load query YAML and pipeline config → run basic search → run advanced search → write Excel + a text report.

```bash
python run_e2e_langgraph.py --mode auto --output-dir outputs/e2e
```

| Mode | Behavior |
|------|----------|
| `live` | Real Milvus + Postgres only; fails fast if unreachable. |
| `mock` | Synthetic DataFrames only (no external services). |
| `auto` | Attempt `live`; on failure, fall back to `mock` and record the error in `run_report.txt`. |

**Outputs** in `--output-dir`:

- `basic_search_results.xlsx`
- `advanced_search_results.xlsx`
- `run_report.txt` (logs, errors, fallback reason)

Dependencies: `langgraph`, `langchain-core` (see `requirements.txt`).

## Verification (local, no API calls)

Frame extraction and audio chunking were validated with a short synthetic MP4 (ffmpeg test source + sine audio):

- **`extract_frames_as_bytes`** — PNG bytes per timestamp via ffmpeg.
- **`GeminiAudioInfer.read_audio_chunk`** / **`check_audio`** — pydub exports WAV chunks with valid headers.

Gemini **API** calls require valid Vertex/GCP auth and are not part of that smoke test.

## Troubleshooting

| Symptom | What to check |
|---------|----------------|
| `Fail connecting to server on …:19530` | Milvus not running or wrong `MILVUS_HOST` / `MILVUS_PORT`. |
| Postgres connection errors | `HOST`, `PORT`, `DB_NAME`, `DB_USER`, `PASSWORD` in `.env`; network access to the DB. |
| Empty search results | Collection/table names vs `network` / `media_type` / `language` / `channel`; threshold too high; no ingested data for those movies. |
| `auto` mode always mock | Expected when Milvus/Postgres are down; read `run_report.txt` for the captured exception. |
| Vertex / Gemini errors | GCP project, IAM, billing, and region (`location`) for the GenAI client. |

## Code layout

**Inference (`utils/inference/` package)** — stable import: `from utils.inference import GeminiInfer, GeminiAudioInfer`.

| Module | Role |
|--------|------|
| `gemini_frames.py` | `Infer`, `GeminiInfer`, ffmpeg frame extraction, frame Excel merge |
| `gemini_audio.py` | `GeminiAudioInfer`, WAV chunks, audio Excel merge |
| `json_utils.py` | JSON flattening / frame column expansion |
| `parallel.py` | `parallelize()` for chunk workers |
| `logging_utils.py` | Thread-safe `log()` and `restore_terminal()` |

Run a local frame metadata check: `python -m utils.inference` (paths are defined in `gemini_frames._cli_main`).

**Search** — rolling-window helpers: `utils/search_aggregation.py`.

**Query loading** — `utils/query_config.py` (`load_search_queries`, `repo_root`).

**Orchestration** — `run_e2e_langgraph.py` (LangGraph).

## Project layout (selected)

| Path | Role |
|------|------|
| `utils/inference/` | Gemini frame + audio inference |
| `utils/video_metadata.py` | ffprobe metadata, audio-stream check, optional OCR timecode |
| `utils/db.py` | Postgres + Milvus helpers |
| `utils/job_queue.py` | Job fetch/update for `pipeline_audio_jobs` |
| `prompts/prompt*.txt` | Prompt templates (`{num_frames}`, etc.) |
| `configs/*.yaml` | Dataset / network configuration |
| `queries/search_queries.yaml` | Search inputs for basic/advanced scripts |
| `basic_search_v1.py` / `advanced_search_v1.py` | Retrieval over embeddings + metadata |
| `run_e2e_langgraph.py` | LangGraph end-to-end runner |
| `*_stage.py` | Long-running workers for download / inference / DB insertion |

## Raw outputs

- **JSON**: `raw_json_outputs/<network>/<media_type>/<language>/…/{N}_frames/` or `{N}_audio/` (generated at inference time; listed in `.gitignore`).
- **Processed Excel**: `processed_outputs/…`
- **E2E runner**: `outputs/` (or your `--output-dir`) for LangGraph exports.

## License / ops

Internal pipeline; adjust credentials, quotas, and retention to your org’s policies.
