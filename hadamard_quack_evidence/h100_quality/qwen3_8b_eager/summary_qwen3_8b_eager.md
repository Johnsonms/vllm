# qwen3_8b_eager

## GSM8K test (n=1319), 0-shot CoT chat, temperature 0, exact match on final number

| run | acc | SE | truncated (len) | mean gen tokens |
|---|---|---|---|---|
| base c64 | 91.05% | 0.79 | 10 | 283 |
| cand c64 | 90.98% | 0.79 | 10 | 283 |

| pair (A vs B) | A right/B wrong | B right/A wrong | acc(B)-acc(A) | SE | McNemar exact p | identical text |
|---|---|---|---|---|---|---|
| **cand vs base** (base_c64 vs cand_c64) | 29 | 28 | -0.08 pt | 0.57 | 1.000 | 105/1319 |

## wikitext-2-raw test, teacher-forced NLL, 1024-token windows (BOS + window, all window tokens scored)

| run | windows | tokens | NLL/token (nats) | ppl |
|---|---|---|---|---|
| base c16 | 291 | 297984 | 2.57041 | 13.0712 |
| cand c16 | 291 | 297984 | 2.56854 | 13.0468 |

| pair (A vs B) | mean NLL/token B-A (nats) | SE (paired over windows) | t | windows with B>A |
|---|---|---|---|---|
| **cand vs base** (base_c16 vs cand_c16) | -0.001865 | 0.000499 | -3.74 | 122/291 |
