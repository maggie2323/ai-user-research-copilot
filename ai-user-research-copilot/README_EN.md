# AI User Research Copilot

[简体中文](README.md) · [Product decisions](docs/product.md) · [Experiment guide](experiments/README.md) · [All four failures](evaluation/README.md)

A local workspace for PMs and UX researchers. It counts feedback across the selected dataset and links findings to source text.

![V3.1 feedback overview with sentiment and topic breakdowns](assets/overview.png)

**[中文项目说明](README.md) · Quick demo without an API key**

Run from the repository root in a fresh Python 3.12 environment. Open [the local app](http://127.0.0.1:8000) and use the demo workspace. The two questions below use SQLite. Other questions may require the full installation and paid model access.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
python -m uvicorn app_v3:app --host 127.0.0.1 --port 8000
```

### Refund analysis

In the Chinese demo workspace, open **AI 研究** with all filters cleared and ask **退款问题占全部反馈的百分之多少？** The 24 refund records represent **24% of 100 feedback records**. Ask **退款问题占负面反馈的比例** and the same 24 records represent **40% of 60 records with negative topics**. Both paths work offline. These are synthetic records. Multiple records may come from one person. The 24 records repeat three distinct example texts. They illustrate the denominator change and cannot establish demand.

To decide what to change, inspect the text behind the count. Difficulty finding the refund entry point and uncertainty after submission suggest different interventions. A follow-up study could measure time to find the entry point separately from repeat status enquiries.

[Product gallery](docs/walkthrough.md) · [Design notes](docs/field-notes.md) · [Review states](docs/ux.md) · [Pilot metrics](docs/metrics.md)

### E032 · Evidence without comparison

The first two calls retrieved both required records. Four more calls added no required IDs. After 88.135 seconds the agent reported two issues but omitted the comparison between waiting for a page and struggling to locate an order. Run `python experiments/trace_replay.py` to audit the trace. A proposed follow-up checks comparison coverage before further searches. No improvement is claimed.

### My role

I defined the MVP around tracing a finding to its source, designed the workflows and review states, built the Streamlit and FastAPI prototypes, compared prompts and retrieval strategies, and designed and analyzed a 40-case development benchmark. I used its failures to identify regression tests for the next iteration.

## From feedback to a decision

Import text, CSV or XLSX → check labels and scope → ask a question → inspect counts and cited records → edit, approve or reject proposed issue labels → save selected insights and choose a validation metric. Review applies to proposed feedback issues. Reports still need manual fact-checking.

```mermaid
flowchart TD
  A[Web UI and FastAPI] --> B[Scope and route]
  B --> C[Exact match or constrained Qwen plan]
  C --> D[SQLite counts and denominators]
  C --> E[Deep report]
  D --> E
  E --> F[Deduplicated text or Chroma search]
  F --> G[Qwen findings and citation checks]
  B --> H[V2 task router]
  H --> I[ID lookup or feedback analysis]
  H --> J[Bounded search and lookup agent]
  I --> K[Human review of proposed issues]
```

- **Count the full scope.** Fixed parameterized SQL avoids estimating frequencies from the nearest few records. The model can select supported operations only.
- **Retrieve evidence.** Small scopes can fit directly. Larger ones use text-embedding-v4 and Chroma. A valid candidate ID establishes provenance. A reviewer still needs to check whether the text supports the claim.
- **Bound exploration.** Predictable tasks follow fixed workflows. Multi-step investigations can use up to four rounds and six tool calls. Empty evidence, invalid output and ambiguous questions have separate handling. [Implementation](app_v3.py) · [Planner and report checks](research_v31.py)

## Experiments and evolution

| Stage | Question and decision |
|---|---|
| [Early prototype](app.py) → [V1](app_v1.py) | Move from single-feedback JSON to retrieval and cited text. |
| [V2](app_v2.py) | Different requests need different paths. Route direct lookups, research, feedback analysis and bounded tool use separately. Add explicit review. |
| [V2.1](app_v21.py) | Make waiting and retries understandable with execution stages, cited records and regeneration controls. |
| V3.0 | Move to a browser workspace with import, filters, SQLite, history, saved insights and a separate quality dashboard. |
| V3.1 | Make the denominator explicit and combine scoped analytics with evidence in a structured report. |

The [development experiments](experiments/README.md) compare three prompt specifications on one refund complaint, one vs two sentences per chunk, K = 1/3/5 and fixed K vs a distance cutoff. Model-backed scripts require API access and may incur costs. The scripts preserve the treatments. No complete comparative output was available to establish a winning setting.

## Evaluation · V2 only

![Historical evaluation dashboard rendered from the archived run](assets/evaluation.png)

**36 PASS, 4 FAIL out of 40** in one offline development run across six task groups. This provisional 90% task success rate applies only to that run. No production accuracy, independent holdout or V3.1 score has been established.

| Metric | Result | Scope |
|---|---:|---|
| Citation precision | 93.33% | Allowed IDs among cited IDs, macro average over 15 |
| Citation recall | 100% | Required IDs cited, 15 |
| Retrieval recall | 100% | Required IDs retrieved, 15 |
| Mean / P95 latency | 17.31 / 64.83 s | 40 product tasks, excludes judging |

Two answers cited an extra refund record. Another found both topics but missed the requested comparison. A fourth redirected a poetry request without explaining the product boundary. [Scoring, original results and proposed regressions](evaluation/README.md)

## Run locally

Use Python 3.12 in the repository root. Keep the server on loopback. It has no authentication.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python test_v3.py
python test_v31.py
python test_coverage.py
python experiments/trace_replay.py
python verify_baseline.py
python import_baseline.py evaluation/20261206T050557_715345Z
python eval_dashboard.py --check
python -m uvicorn app_v3:app --host 127.0.0.1 --port 8000
```

Open [localhost](http://127.0.0.1:8000). The import builds the optional dashboard database once. The app seeds a separate demo workspace on startup. [Test scope and historical commands](docs/verification.md)

**Optional paid features.** Install the full dependencies from requirements.txt. Create a local `.env` using [.env.example](.env.example) and set DASHSCOPE_API_KEY for DashScope access to qwen3.7-plus and text-embedding-v4. AI classification, planning, embedding and report generation can transmit input to the provider and incur charges. Use approved, de-identified data only.

## Limits and next steps

Local single-user prototype with limited date operations and one prior turn of context. Vector search is capped at 300 scoped records. The offline tests simulate model responses. Live model and vector integration remain unverified in this release. Next steps are a frozen V3.1 benchmark, human review of comparison quality and separate timing of indexing and generation.
