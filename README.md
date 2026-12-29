# LucidVine PLE Harness

An agent harness for **Physical-Engineering's Last Exam** (Google x Kaggle,
$400,000) — an open-source harness that drives a foundation model through
real engineering tasks and produces graded deliverables.

## Design: plan → work → verify → deliver

Most agent harnesses are one tool loop with a summary at the end. This one
adds two things engineering work actually needs:

1. **Deterministic recon.** Before the model plans, the harness itself lists
   the workdir and the task's MCP tools and hands the model a factual
   inventory. The model never has to guess what exists.
2. **A verification pass.** When the model says it is done, the harness
   checks that every claimed deliverable actually exists, then a second
   model pass re-opens each deliverable, re-runs its key calculations with
   a fresh script, and confirms units, dimensions and format. Up to two
   repair rounds fix what verification finds. Only then is the summary sent.

The system prompt also enforces engineering discipline: compute with code
(never by hand), SI units with every number, and a second independent
cross-check of every key result before the deliverable is written.

## Files

| File | What it is |
|---|---|
| `serve.py` | The harness: WebSocket server, model loop, tools, verification |
| `taskbridge.py` | Vendored from the official PLE kit (Apache-2.0, Google) — the serve-protocol plumbing |
| `submission.yaml` | Entry name, target model, install/serve commands |
| `requirements.txt` | `openai`, `websockets` |
| `tests/` | Mock evaluator + mock model server for end-to-end testing without Docker or the gated dataset |

## Model

`submission.yaml` targets `google-cloud/gemini-3.8-flash` — fast and cheap,
which matters when a task allows 6 hours of turns. The harness reads the
model from the evaluator's environment (`OPENAI_BASE_URL`, `OPENAI_API_KEY`,
`MODEL_NAME`), so it works with any of the eleven Google-sponsored models
without code changes. Cross-model comparison (Flash vs Argon vs Opus) is
part of the Stage 1 writeup plan; local runs can use any
OpenAI-compatible model.

## Local checks

```bash
# submission.yaml only, no Docker needed:
uv run python -m kit validate ../harness

# full check (needs Docker + a model proxy/key):
uv run python -m kit check ../harness

# dev-set run (needs Docker, Harbor, and a Hugging Face read token):
export HF_TOKEN=<your token>
uv run python eval/run.py ../harness
```

## Mock end-to-end test (no Docker, no dataset, no real model)

```bash
python3 tests/run_mock_test.py
```

This starts a scripted mock model server and a mock evaluator that emulates
a task container, runs the harness against a mock of the dev task
`footing-settlement-verification` (synthetic files, clearly labelled MOCK —
not real dev data), and asserts the deliverable is written and `done` is
sent. It proves the harness loop, the protocol, and the verification pass
work end to end.

## Status

- Harness scaffold: complete, mock-tested end to end.
- `kit validate`: (see progress.md for the latest result).
- Dev-set run: blocked on a Hugging Face read token (dataset is gated) and
  Docker on the build machine. See `../progress.md`.
- `artifacts/`: generated only by `eval/run.py` after a real dev-set run.
  Nothing is faked here.

## License

Apache-2.0. `taskbridge.py` is © 2026 Google LLC, Apache-2.0, vendored
unchanged from the official PLE competition kit.
