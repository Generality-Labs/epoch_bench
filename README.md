# epoch-bench

Epoch AI's **Chess Puzzles** Inspect task, reconstructed so it can be audited with
`inspect_audit`.

- `bench/task/chess_puzzles/__init__.py` and `puzzle_generator.py` are Epoch's published
  source: https://gist.github.com/greg-burnham/fc1c6f9ed32989073f58321b656b7b05 (fetched
  2026-09-07). One deviation: the CSV path resolves next to the module rather than
  against the working directory, so the task loads as an installed package.
- `bench/model.py` stands in for Epoch's private module of that name. The extractor
  model is bound through the `grader` model role (default `google/gemini-2.0-flash-001`,
  which 25 of the 38 public logs used; 12 used `openai/gpt-5-mini-2025-08-07`).
- `puzzles.csv` is rebuilt from the public logs (id, FEN, target). All 38 logs carry the
  identical 100 samples.

Logs: https://epoch-benchmarks-production-public.s3.us-east-2.amazonaws.com/inspect_ai_logs/<id>.eval
(manifest in `audit/logs.csv`).


## AA-Omniscience v1.1 (public set)

`bench/aa_omniscience`: Artificial Analysis's AA-Omniscience v1.1, the 300 public
questions, reconstructed from the dataset card of
`ArtificialAnalysis/AA-Omniscience-Public-v1.1` (revision
`1f9cbcec472000b28f9782205f1ef9498b45bd21`), which publishes the answer and grader
prompts (copied verbatim into `bench/task/aa_omniscience/prompts.py`). The CSV is bundled
from that revision. The grader is bound through the `grader` model role (AA uses
GPT-5.6 Luna at medium reasoning; set it with `--model-role grader=...` and the role's
`reasoning_effort`). Validated on 2026-12-01 against AA's published public-set scores:
Claude Fable 5.2 (max) 63.3 vs 64.3, GPT-6 Astra (max) 42.0 vs 43.7.
