25/12/2026 — BudgetedKVCache vs. Baseline (Llama-3.2-3B-Instruct-4bit, M1 Air)
Peak memory flattened at 2.62 → 2.64 GB (2048 → 4096) vs. baseline climbing 2.62 → 2.84 GB (-0.20 GB saved at 4096).
Decode throughput stayed steady at ~23.6 tok/s past 1024, trailing baseline at shorter lengths due to mx.concatenate copy overhead on every step (likely fixable with chunked pre-allocation or ring-buffer slicing).
Next hypothesis: push context to 8192 or add chunked pre-allocation to close the decode gap.