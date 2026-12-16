# Verification and version guide

Run commands from the repository root after activating the environment in the README. The release check used macOS, Python 3.9.6, FastAPI 0.128.8, Streamlit 1.50.0 and Chrome. The dependency ranges in requirements.txt allow other versions.

| Offline command | What it checks |
|---|---|
| `python app_v2.py --self-test` | Simulated routing, tools, limits, output handling and explicit approval |
| `python app_v21.py --self-test` | Six UX state checks |
| `python reliability.py` | Choose 2–5 for simulated failures. Option 1 makes paid requests. |
| `python eval_dataset.py` | IDs, schema and reference labels |
| `python eval_runner.py --self-test` | Judge timeout isolation |
| `python verify_baseline.py` | Recompute aggregates from recorded scores and verify the complete failure list |
| `python test_v3.py` | Temporary SQLite workspace, import, filtering, evidence, history and insight operations |
| `python test_v31.py` | SQL denominators, dates, empty scope, history, invalid citations and reports with mocked model responses |

The README screenshots were captured from the local HTTP app using its synthetic demo and a database rebuilt from the archived run. The offline suite passed. Neither screenshot establishes live AI quality. Local historical records included successful deep reports but lack independent provider traces for a full end-to-end check.

## Historical interfaces

Run one command at a time. V3.1 incorporates V3.0 in app_v3.py. The V2.1 filename identifies the Streamlit UX iteration.

```bash
python -m streamlit run app.py
python -m streamlit run app_v1.py
python -m streamlit run app_v2.py
python -m streamlit run app_v21.py
python -m streamlit run eval_dashboard.py
```

The dashboard needs the baseline import. Older AI interfaces require a local key for AI functions. For the shared V1/V2 collection, follow the [seed instructions](../experiments/README.md). Run `python eval_dataset.py --check-kb` and confirm an exact match before a paid benchmark. The benchmark requires the seven reference records with no extras. Seed metadata for the additional feedback is reconstructed. The original vector index is excluded.

**Paid and unverified here.** With the correct credentials and a matching collection, `python eval_runner.py --case E001` runs one case. The `--all` option runs the full development set. Generated reports go to ignored eval_runs/. Model availability, costs, generated content and timings may vary.

### Historical checks on the earlier package

A clean export of the Git index passed Python compilation, JavaScript syntax checks, dependency checks and the nine non-interactive commands above and in the README (excluding server startup). Chrome rendered both the dashboard and overview, and the CSV header was fetched over HTTP. The two Mermaid charts rendered locally.

Streamlit AppTest opened all five historical interfaces. V1, V2 and V2.1 showed the expected configuration warning without a key and opened with a simulated provider. The seed and chunking scripts ran against local Chroma with dummy vectors, and all seven reference texts matched. This exercises storage and control flow only. Other paid experiment paths were reviewed statically.

## Current regression checks

Use Python 3.12 and `requirements-demo.txt`. Run `python test_coverage.py` to import three synthetic records, label them incrementally and verify the answers with the model service disabled. Run `python experiments/trace_replay.py` to count requested and executed tools from archived events. This replay never invokes the agent. [CI commands](../.github/workflows/check.yml) use the lightweight dependencies. The historical browser checks above predate this revision.
