# AMD AI Data Hygiene Engine

The AMD AI Data Hygiene Engine is a modular Python backend for profiling and improving the quality of processor benchmark data for downstream tools such as the Mango AI Assistant. It includes a reproducible synthetic EPWD 3.0 dataset generator, read-only profiling and ML anomaly ranking, and a conservative hygiene pipeline. It does not include a frontend or Groq integration.

## Project structure

```text
amd-ai-data-hygiene/
  backend/
    app/
      main.py              # FastAPI application, health endpoints, and UI
      config.py            # Environment-based settings
      database/
        mongodb.py         # Reusable, lazy MongoDB connection helpers
      hygiene/
        pipeline.py        # Safe corrections, review routing, and output persistence
      synthetic_data/      # Deterministic generation and schema validation
      profiling/           # Reserved for future profiling components
      validation/          # Reserved for future validation components
      ml_engine/           # Reserved for future AI/ML components
      correction/          # Reserved for future correction components
      quality_metrics/     # Reserved for future data-quality metrics
    requirements.txt
    .env.example
    run_hygiene.py         # Reads EPWD input and writes hygiene output
  tests/
    test_health.py
  frontend/
    index.html             # CPU Run Desk sample UI
  sample_data/             # EPWD reference schemas and data dictionary
  README.md
  .gitignore
```

## Requirements and installation

- Python 3.10 or newer
- A local MongoDB server for the database health endpoint

From the project root, create and activate a virtual environment, then install the backend dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r backend\requirements.txt
```

## MongoDB configuration

The database health check uses environment variables. Copy the example file and adjust the values if needed:

```powershell
Copy-Item backend\.env.example backend\.env
```

`backend\.env` is ignored by Git. The defaults connect to a MongoDB server at `mongodb://localhost:27017` and select the configurable database name `amd_ai_data_hygiene`.

| Variable | Purpose | Default |
|---|---|---|
| `MONGODB_URI` | MongoDB connection URI | `mongodb://localhost:27017` |
| `MONGODB_DATABASE` | Database selected by the application | `amd_ai_data_hygiene` |
| `MONGODB_SOURCE_DATABASE` | Read-only input database for the hygiene pipeline | `compute_benchmark_dw_synthetic` |
| `MONGODB_HYGIENE_DATABASE` | Output database for cleaned data and review items | `compute_benchmark_hygiene_synthetic` |
| `MASTERLIST_PATH` | Local read-only MasterList reference workbook | `sample_data/MasterList_v3.xlsx` |
| `MONGODB_SERVER_SELECTION_TIMEOUT_MS` | Connection selection timeout in milliseconds | `5000` |

On Windows, ensure the MongoDB Server service is running (for example, in the Services app). The application does not create collections or write data. MongoDB databases and collections are created by MongoDB only when data is first written.

## Run the application

From the project root with the virtual environment active:

```powershell
uvicorn backend.app.main:app --reload --env-file backend\.env
```

If configuring values directly in the shell instead, set the environment variables and omit `--env-file`. The interactive API documentation is available at `http://127.0.0.1:8000/docs`.
The teammate's CPU Run Desk sample is served at `http://127.0.0.1:8000/ui/`. It currently runs as a standalone browser demo and stores its sample runs in browser local storage; it is not connected to the MongoDB hygiene pipeline. Avoid entering sensitive production data in this demo. CSV parsing uses the PapaParse CDN script, so file import requires internet access.

## Health endpoints

- `GET /health` checks that the API process is responding.
- `GET /health/db` sends a MongoDB `ping` command to the configured database. It returns HTTP 503 if MongoDB is unavailable.

## Generate and seed synthetic EPWD 3.0 data

The supplied references are stored in `sample_data/`: schemas for executions, iterations, and platform profiles, plus the Excel data dictionary (which is the only supplied processor-catalog reference). Run the tests before seeding:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Seed the fixed initial dataset with the default reproducible seed (`20261216`), or provide another seed:

```powershell
.\.venv\Scripts\python.exe -m backend.seed_synthetic_data
.\.venv\Scripts\python.exe -m backend.seed_synthetic_data --seed 12345
```

The seeder uses `MONGODB_URI` from `backend\.env` (or the default local URI), and always selects **only** `compute_benchmark_dw_synthetic`; it does not use `MONGODB_DATABASE`. Before generation or writes it checks that the four requested collections and `synthetic_defect_ground_truth` contain no documents. If any contains data, it stops. It never drops or clears a collection. All documents and relationships are generated and validated in memory before inserts; writes target only those five collections in the target database. If a connection or insert fails after inserts start, the seeder does not attempt destructive cleanup; inspect the target before any retry, which will refuse to proceed if data exists.

The seed creates 100 executions, 300 iterations, 100 platform profiles, 20 processor-catalog records, and a separate `synthetic_defect_ground_truth` collection. The fixed default seed produces stable IDs, dates, values, and labels. It injects missing optional data, a duplicate catalog identity, a case-only naming inconsistency, one invalid iteration-index type, a run/config mismatch, an extreme metric, a declared-but-absent iteration, and a dangling platform-profile parent reference. Ground-truth labels identify each defect. The invalid type is an intentional JSON Schema violation; the other defects are validated separately as data-quality or relationship issues. Execution aggregates are checked against their child iteration metrics.

Native MongoDB ObjectIds and timezone-aware Python datetimes are stored. Validation adapts these to the Extended JSON wrappers used by the three supplied schemas. The Excel dictionary is parsed for processor-catalog fields and required flags; because it does not provide a processor JSON Schema and its data-type column is inconsistent, processor types are checked against an explicit assumed type profile in code. The required flags are treated as presence requirements, while nullable fields remain nullable. The processor profile and exact allowed-value rules should be revisited if an authoritative schema becomes available.

After a successful seed, the command prints all five collection counts, the intentional schema-violation report, and one sample document from each requested collection. The seed operation is not idempotent by design: it stops rather than appending to an already-populated target.

## Profile and validate the synthetic dataset

Run the read-only profiling and rule-validation MVP:

```powershell
.\.venv\Scripts\python.exe -m backend.profile_synthetic_data
```

It reads only `compute_benchmark_dw_synthetic` and reports nested field/type/missingness profiles, schema and relationship violations, duplicate processor identities, configuration/name issues, IQR performance outliers, and aggregate mismatches. It also ranks iteration metrics with an unsupervised Isolation Forest fitted separately per metric, using a 2% candidate rate per metric as an initial assumption; labels are used only to evaluate rankings, not to fit the model. Scores are relative, not probabilities. Findings without ground-truth labels are reported separately. Use `--output reports\synthetic-data-quality.json` to save the full report locally. It does not update MongoDB or auto-correct records.

## Run the hygiene pipeline

After the source database contains the four EPWD collections, run:

```powershell
.\.venv\Scripts\python.exe -m backend.run_hygiene
```

The pipeline reads only `MONGODB_SOURCE_DATABASE` and writes only to the distinct `MONGODB_HYGIENE_DATABASE`. It validates the cleaned documents against the reference schemas and verifies parent/child links and execution aggregates before writing. It applies low-risk, deterministic corrections: canonical benchmark-name casing, integer parsing for numeric-string `iteration_index` values, removal of exact duplicate processor records, and unique exact/alias matches from the MasterList. Reference-driven normalization covers benchmark/category names, SUT type and instance type, cloud provider, CPU family/model/vendor, server OEM/model, and listed BIOS enum fields. It does not fuzzy-match or rewrite unknown values; ambiguous and unmapped values stay unchanged and are routed for review. Dynamic and nested fields are preserved.

Before running, place the provided `MasterList_v3.xlsx` at `sample_data\MasterList_v3.xlsx` or set `MASTERLIST_PATH` in `backend\.env`. The workbook is loaded read-only and intentionally is not tracked in the public repository. The parser reports duplicate, conflicting, and invalid instance-type alias rows; conflicting or invalid aliases are not used to auto-correct records.

Records with unresolved rule findings or ML anomaly candidates are not silently changed: their execution group is placed in `hygiene_review_queue` for human review. Cleaned records are written to the four matching collections; `hygiene_runs` records counts and run metadata, including standardization corrections and reference-list issues. The target collections must be empty before a run; the command refuses to overwrite or append to existing data and never drops collections. If a write is interrupted, inspect the hygiene database before retrying. MongoDB creates the hygiene database on its first successful insert. The pipeline does not use or store synthetic defect ground truth and does not call an LLM; ambiguous corrections remain for human review.

## Run tests

From the project root:

```powershell
py -m pytest
```

The health endpoint test does not require MongoDB. Testing `/health/db` against a live server requires MongoDB to be running and configured.

GitHub Actions runs this test suite on pushes to `main` and pull requests targeting `main`. This is a CI check only; it does not deploy the application. No production hosting target or deployment credentials are configured in this repository.

## Pull request approvals

Changes to `main` require at least one approval, including approval from the code owner listed in `.github/CODEOWNERS`. Stale approvals are dismissed when new commits are pushed. GitHub does not allow an author to approve their own pull request.
