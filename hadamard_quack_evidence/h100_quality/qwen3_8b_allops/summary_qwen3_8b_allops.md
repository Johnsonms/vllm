# qwen3_8b_allops

## GSM8K test (n=1319), 0-shot CoT chat, temperature 0, exact match on final number

| run | acc | SE | truncated (len) | mean gen tokens |
|---|---|---|---|---|
| base c64 | 90.83% | 0.79 | 7 | 284 |
| cand c64 | 90.98% | 0.79 | 6 | 283 |

| pair (A vs B) | A right/B wrong | B right/A wrong | acc(B)-acc(A) | SE | McNemar exact p | identical text |
|---|---|---|---|---|---|---|
| **cand vs base** (base_c64 vs cand_c64) | 31 | 33 | +0.15 pt | 0.61 | 0.901 | 108/1319 |

## wikitext-2-raw test, teacher-forced NLL, 1024-token windows (BOS + window, all window tokens scored)

| run | windows | tokens | NLL/token (nats) | ppl |
|---|---|---|---|---|
| base c16 | 291 | 297984 | 2.59237 | 13.3614 |
| cand c16 | 291 | 297984 | 2.57205 | 13.0927 |

| pair (A vs B) | mean NLL/token B-A (nats) | SE (paired over windows) | t | windows with B>A |
|---|---|---|---|---|
| **cand vs base** (base_c16 vs cand_c16) | -0.020314 | 0.000711 | -28.59 | 8/291 |
