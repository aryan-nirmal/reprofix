# Reprofix Real End-to-End Proof (`pallets/itsdangerous` + Live Sarvam API)

Executed against real repository `../itsdangerous` (historical bug from `pallets/itsdangerous` PR #296: `TimestampSigner.unsign` raising `ValueError` on far-future malformed timestamps) via `llm-router` on `http://127.0.0.1:8000/v1/chat` using the live Sarvam Token Factory key.

## 1. Command & CLI Output

```bash
cd reprofix
PATH="$PWD/.venv/bin:$PATH" .venv/bin/python main.py \
  --repo ../itsdangerous \
  --issue "TimestampSigner.unsign raises ValueError instead of BadTimeSignature('Malformed timestamp', payload=value) when given a token with an out-of-range far-future timestamp like b'value.TgPVoaGhoQ.AGBfQ6G6cr07byTRt0zAdPljHOY'." \
  --router-url http://localhost:8000/v1/chat \
  --max-steps 12
```

```text
Run ID:        35dc3f531aa5
Status:        shipped
Reproduced:    True
Files scouted: src/itsdangerous/timed.py, tests/test_itsdangerous/test_timed.py
Files edited:  src/itsdangerous/timed.py
Before tests:  FAILED (exit=1)
After tests:   Affected test passed (1 passed) and lint passed with all checks passed.
Lint passed:   True
Ship:          True
Usage:         43998 in / 10377 out (₹1.179820)
Summary:       Fix verified and shipped.
```

## 2. Scout's Reproduction Output (from `reprofix/app.db`, `run_id = 35dc3f531aa5`)

**Scout Step 3 (`run_command`):**
```text
exit_code=0
stdout:
ValueError : year must be in 1..9999, not 695863352
```

**Scout Step 5 (`run_tests` on `tests/test_itsdangerous/test_timed.py::TestTimestampSigner::test_malformed_future_timestamp`):**
```text
exit_code=1
stdout:
F                                                                        [100%]
=================================== FAILURES ===================================
_____________ TestTimestampSigner.test_malformed_future_timestamp ______________
...
src/itsdangerous/timed.py:121: in unsign
    ts_dt = self.timestamp_to_datetime(ts_int)
src/itsdangerous/timed.py:43: in timestamp_to_datetime
    return datetime.fromtimestamp(ts, tz=timezone.utc)
...
E           ValueError: year must be in 1..9999, not 695863352
```

## 3. Patch Applied & `pytest` Before / After

**`git diff` in `itsdangerous` (against pre-fix commit `37f09970~1`):**
```diff
diff --git a/src/itsdangerous/timed.py b/src/itsdangerous/timed.py
index 5ea957f..ec0f8a4 100644
--- a/src/itsdangerous/timed.py
+++ b/src/itsdangerous/timed.py
@@ -124,7 +124,12 @@ class TimestampSigner(Signer):
         # split the value and the timestamp.
         if sig_error is not None:
             if ts_int is not None:
-                ts_dt = self.timestamp_to_datetime(ts_int)
+                try:
+                    ts_dt = self.timestamp_to_datetime(ts_int)
+                except (ValueError, OSError, OverflowError) as exc:
+                    raise BadTimeSignature(
+                        "Malformed timestamp", payload=value
+                    ) from exc
 
             raise BadTimeSignature(str(sig_error), payload=value, date_signed=ts_dt)
```

- **Before (`itsdangerous` full suite):** `1 failed, 296 passed in 0.32s` (`TestTimestampSigner::test_malformed_future_timestamp` failed with `ValueError: year must be in 1..9999, not 695863352`)
- **After (`itsdangerous` full suite & lint):** `297 passed in 1.67s` and `ruff check .` -> `All checks passed!`

## 4. Cost & Latency Rows from `app.db`

### `reprofix/app.db` (`step_logs`, `run_id = 35dc3f531aa5`)

| id | agent | step | model | in_tok | out_tok | latency_ms | cost_inr | test_result |
|---:|---|---:|---|---:|---:|---:|---:|---|
| 86 | scout | 1 | `glm5.3-flash` | 376 | 52 | 652.125 | 0.007416 | `not_run` |
| 87 | scout | 2 | `glm5.3-flash` | 544 | 51 | 469.994 | 0.009639 | `not_run` |
| 88 | scout | 3 | `glm5.3-flash` (fallback from `deepseekv4.1-flash-1017`) | 2568 | 283 | 4499.192 | 0.047403 | `not_run` |
| 89 | scout | 4 | `deepseekv4.1-flash-1017` | 2729 | 300 | 2402.950 | 0.054706 | `not_run` |
| 90 | scout | 5 | `deepseekv4.1-flash-1017` | 4000 | 145 | 968.100 | 0.063975 | `failed` |
| 91 | scout | 6 | `deepseekv4.1-flash-1017` | 4581 | 326 | 1726.386 | 0.082064 | `failed` |
| 92 | worker | 1 | `glm5.3-flash` | 547 | 40 | 474.339 | 0.0091845 | `not_run` |
| 93 | worker | 2 | `deepseekv4.1-flash-1017` | 2689 | 241 | 1591.482 | 0.050901 | `not_run` |
| 94 | worker | 3 | `deepseekv4.1-flash-1017` | 2707 | 2427 | 11541.914 | 0.171383 | `not_run` |
| 95 | worker | 4 | `deepseekv4.1-flash-1017` | 3978 | 4658 | 22119.863 | 0.311882 | `not_run` |
| 96 | worker | 5 | `deepseekv4.1-flash-1017` | 4000 | 324 | 2300.957 | 0.073820 | `not_run` |
| 97 | verifier | 1 | `glm5.3-flash` | 378 | 42 | 466.749 | 0.006993 | `not_run` |
| 98 | verifier | 2 | `deepseekv4.1-flash-1017` | 1979 | 258 | 1661.809 | 0.041896 | `not_run` |
| 99 | verifier | 3 | `deepseekv4.1-flash-1017` | 1997 | 97 | 1518.291 | 0.033293 | `passed` |
| 100 | verifier | 4 | `deepseekv4.1-flash-1017` | 2032 | 104 | 872.619 | 0.034168 | `not_run` |
| 101 | verifier | 5 | `deepseekv4.1-flash-1017` | 2190 | 150 | 1844.221 | 0.038910 | `not_run` |
| 102 | verifier | 6 | `deepseekv4.1-flash-1017` | 2208 | 438 | 2847.725 | 0.055002 | `not_run` |
| 103 | verifier | 7 | `deepseekv4.1-flash-1017` | 2227 | 262 | 1941.961 | 0.045588 | `not_run` |
| 104 | verifier | 8 | `deepseekv4.1-flash-1017` | 2268 | 179 | 3011.152 | 0.041597 | `passed` |

### `llm-router` `/stats` (`llm-router/app.db`)

```json
{
  "request_count": 19,
  "p95_latency_ms": 22119.863,
  "total_cost_inr": 1.17982,
  "cache_hit_rate": 0.0,
  "per_model_share": {
    "deepseekv4.1-flash-1017": {"count": 14, "share": 0.7368, "cost_inr": 1.099185},
    "glm5.3-flash": {"count": 5, "share": 0.2632, "cost_inr": 0.080635}
  }
}
```
