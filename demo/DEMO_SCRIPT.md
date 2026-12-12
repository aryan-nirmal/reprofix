# 2-Minute Demo Script: `llm-router` + `reprofix`

> **Reprofix** — a self-verifying coding agent. Reproduce first, fix second, prove it.

Best shipped demo bug: **`humanize-04`** (`natural_list` on general iterables — `12.2s`, `₹0.190906`, `14 passed`).

## Screen-Recordable One-Command Run (End-to-End)

Start `llm-router` in Terminal 1 first:

```bash
cd ../llm-router && .venv/bin/uvicorn main:app --host 127.0.0.1 --port 8000
```

Then run this single command in Terminal 2 from the Reprofix root directory to reset `../humanize` to the buggy commit, print the failing `BEFORE` test, run Reprofix end-to-end, print `git diff` + the green `AFTER` test, and restore `main`:

```bash
(cd ../humanize && git checkout --force ffdf407fdf~1 && git checkout ffdf407fdf -- tests/test_lists.py && echo "=== BEFORE ===" && (.venv/bin/python -m pytest -q tests/test_lists.py || true)) && (PATH="$PWD/.venv/bin:$PATH" .venv/bin/python main.py --repo ../humanize --issue "natural_list fails on general iterables instead of sequences." --router-url http://localhost:8000/v1/chat) && (cd ../humanize && echo "=== DIFF ===" && git diff src/ && echo "=== AFTER ===" && .venv/bin/python -m pytest -q tests/test_lists.py && git checkout --force main)
```

---

## 0:00–0:20 — The Problem & Setup
- **Talk track:** Most coding agents hard-code one expensive frontier model for every step and don't prove a bug exists before editing. Here we have `llm-router` (one gateway routing between `sarvam-105b`, `glm5.3-flash`, and `deepseekv4.1-flash-1017` with exact-match + TF-IDF semantic caching at `0.85` threshold, automatic fallback, and INR cost logging) feeding **Reprofix** (Scout -> Worker -> Verifier + SQLite fix memory).
- **Terminal 1 (start router):**
```bash
cd ../llm-router
.venv/bin/uvicorn main:app --host 127.0.0.1 --port 8000
```

## 0:20–1:00 — Live Run on the Best Shipped Bug (`humanize-04`)
- **Talk track:** Watch Scout run the failing test first, hand the exact file to Worker, and let Verifier gate shipping on green tests + scoped `ruff check`.
- **Terminal 2:** Run the single screen-recordable command above (or run `main.py` directly after resetting `../humanize`).

## 1:00–1:40 — Before / After Tests & Fix Memory
- **Talk track:** Point out `Before tests: FAILED (exit=1)` -> `After tests: 14 passed` -> `Ship: True`, and show the recalled/saved row in `fix_memory` plus `git diff` in the target repo.
```bash
git -C ../humanize diff src/
cd ../humanize && .venv/bin/python -m pytest -q tests/test_lists.py
git -C ../humanize checkout --force main
```

## 1:40–2:00 — Scoreboard & Cost Proof
- **Talk track:** Show the 20-bug real eval scoreboard (`18/20` reproduced, `15/20` valid shipped, `₹0.94` avg per fix, `₹20.96` total) and the live router dashboard.
```bash
.venv/bin/python -c "import json; print(json.dumps(json.load(open('evals/results.json'))['summary'], indent=2))"
curl -s http://localhost:8000/stats
```
- Open `http://localhost:8000/dashboard` in the browser to show per-model share, p95 latency, and INR cost.
