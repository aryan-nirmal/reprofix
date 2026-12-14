# Reprofix

**Reprofix — a self-verifying coding agent. Reproduce first, fix second, prove it.**

Reprofix resolves GitHub issues on local Python repositories using three sequential agents (**Scout -> Worker -> Verifier**) over a custom from-scratch Python tool loop (`read_file`, `write_file`, `run_command`, `run_tests`), routing all LLM calls through [`llm-router`](https://github.com/aryan-nirmal/llm-router).

**No edit without a reproduced bug, no ship without green tests.**

## How It Works

1. **Scout**: Runs `run_tests` or small reproduction scripts, reads only relevant files, locates target symbols (`file:line`), and reproduces the failure. Stops immediately (`not_reproduced`) if the bug cannot be reproduced. Cannot write files.
2. **Worker**: Edits only the files Scout identified with the smallest fix, runs scoped `ruff check --fix` and `run_tests`, and exits cleanly after 2 failed post-edit test attempts (`tests_still_failing: true`) instead of burning the step budget.
3. **Verifier**: Runs `pytest` on affected tests and lints only edited files (`ruff check <edited files>`), reporting before/after test counts and refusing to ship unless both pass.

Every step (`agent`, `prompt`, `model`, tokens, latency in ms, INR cost, `tool_calls`, and `test_result`) logs to SQLite (`app.db`), and `fix_memory` recalls up to 3 past similar fixes locally (keyword + file-stem overlap, zero extra LLM calls) before Scout starts unless `--no-memory` is passed.

## Benchmark & Proof

- **20-bug real benchmark ([`evals/results.json`](evals/results.json)):** Evaluated across 20 historical bugs in `itsdangerous`, `click`, `python-dotenv`, `humanize`, and `packaging`:
  - **Reproduced:** `18 / 20`
  - **Shipped:** `15 / 20`
  - **Tests pass after:** `15 / 20`
  - **Average cost per fix:** `₹0.94` (`₹0.936832` exact)
  - **Total cost (20 runs):** `₹20.96` (`₹20.964363` exact)
  - **Caveat:** A bug counts only if `before_tests` **FAILED**. Two entries (`itsdangerous-02` and `click-01`) passed tests before any edit (`invalid_before_passed`) and are excluded from reproduced/shipped counts (`15 / 18`, or `83.3%`, of valid bugs shipped).
- **`itsdangerous` end-to-end proof ([`proof.md`](proof.md)):** Historical malformed far-future timestamp bug on `TimestampSigner.unsign`:
  - **Before:** `1 failed, 296 passed in 0.32s` (`TestTimestampSigner::test_malformed_future_timestamp`)
  - **After:** `297 passed in 1.67s` + `ruff check .` clean (`All checks passed!`)
  - **Run cost:** `₹1.179820` (`43,998` input / `10,377` output tokens across live Sarvam models via `llm-router`)

## Setup

Reprofix calls a locally running [`llm-router`](https://github.com/aryan-nirmal/llm-router) gateway at `http://localhost:8000/v1/chat`. Start `llm-router` first, then set up Reprofix:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

## CLI Usage

```bash
python main.py \
  --repo /path/to/python-repo \
  --issue "Describe the failing behaviour here" \
  --router-url http://localhost:8000/v1/chat \
  --db app.db \
  --max-steps 10
```

CLI flags:

- `--repo`: Local Python repository path
- `--issue`: Issue description text
- `--router-url`: `llm-router` endpoint (default: `http://localhost:8000/v1/chat`)
- `--db`: SQLite database path for `step_logs` and `fix_memory` (default: `app.db`)
- `--max-steps`: Maximum tool-loop steps per agent (default: `10`)
- `--no-memory`: Disable `fix_memory` recall before Scout runs
- `--runs` / `--view [RUN_ID]` / `--quiet`: List or replay recorded SQLite runs in the step-by-step CLI view, or disable live streaming with `--quiet`

See [`demo/DEMO_SCRIPT.md`](demo/DEMO_SCRIPT.md) for a copy-pasteable 2-minute live walkthrough.

## Tests & Evals

```bash
pytest -v
ruff check .
python evals/run_evals.py
```

Latest verification log ([`benchmarks/2026-12-15-verification.txt`](benchmarks/2026-12-15-verification.txt)): `ruff check .` passed (`All checks passed!`), `pytest -v` passed (`24 passed in 12.10s`), and [`evals/results.json`](evals/results.json) integrity check confirmed `18/20` reproduced, `15/20` shipped (`83.3%` of valid bugs), `₹20.964363` total cost.

## Limitations

- **Python only:** Target repo discovery, `pytest`, and `ruff` checks support Python repositories only.
- **Local trusted repos only:** `run_command` enforces an executable allowlist (`pytest`, `ruff`, `git`, `python`, `ls`, `cat`), but executes via `shell=True` inside the target working directory and is intended only for trusted local codebases.
- **3 unshipped valid bugs:** Out of the 18 valid benchmark bugs, 3 failed to ship (`itsdangerous-01`, `packaging-02`, and `dotenv-04`), each hitting `worker exceeded max_steps (12)`.

## License

[MIT](LICENSE)
