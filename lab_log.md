25/12/2026 — BudgetedKVCache vs. Baseline (Llama-3.2-3B-Instruct-4bit, M1 Air)
Peak memory flattened at 2.62 → 2.64 GB (2048 → 4096) vs. baseline climbing 2.62 → 2.84 GB (-0.20 GB saved at 4096).
Decode throughput stayed steady at ~23.6 tok/s past 1024, trailing baseline at shorter lengths due to mx.concatenate copy overhead on every step (likely fixable with chunked pre-allocation or ring-buffer slicing).
Next hypothesis: push context to 8192 or add chunked pre-allocation to close the decode gap.



## 2026-12-26 — 8192-Token Stress Test (`BudgetedKVCache` vs. Baseline)

- **Hardware / Model:** MacBook Air (Apple Silicon), `mlx-community/Llama-3.2-3B-Instruct-4bit`
- **Config:** `max_budget=1024`, `sink_size=4`, `max_tokens=64`
- **Scripts:** `baseline_bench.py`, `budgeted_bench.py`

### Results

| Length | Baseline TTFT | Budgeted TTFT | Baseline Decode | Budgeted Decode | Baseline Peak | Budgeted Peak |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 512 | 2.027s | 1.985s | 30.22 tok/s | 27.75 tok/s | 2.33 GB | 2.31 GB |
| 1024 | 3.466s | 3.536s | 29.37 tok/s | 23.89 tok/s | 2.41 GB | 2.47 GB |
| 2048 | 7.068s | 7.483s | 27.69 tok/s | 24.01 tok/s | 2.62 GB | 2.62 GB |
| 4096 | 14.971s | 14.857s | 25.02 tok/s | 23.94 tok/s | 2.84 GB | 2.64 GB |
| 8192 | 33.322s | 29.634s | 20.65 tok/s | 24.06 tok/s | 3.23 GB | 2.64 GB |

### Key Takeaways
- **Memory ceiling held:** Peak memory remained flat at **2.64 GB** from 4096 → 8192 tokens (**-0.59 GB** vs. 3.23 GB baseline at 8192).
- **Throughput crossover at 8192:** Baseline degraded from 30.22 → 20.65 tok/s, while `BudgetedKVCache` held steady at **~24.0 tok/s** (**+3.41 tok/s** / **+16.5%** faster at 8192).
- **TTFT improvement at 8192:** Prefill time dropped from **33.322s → 29.634s** (**-3.69s**).

### Next Step
- Replace per-step `mx.concatenate` copy overhead with a pre-allocated buffer / chunked update to lift the ~24 tok/s ceiling closer to the baseline's short-context speed (~29 tok/s).