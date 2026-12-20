# qwen3_8b

## GSM8K test (n=1319), 0-shot CoT chat, temperature 0, exact match on final number

| run | acc | SE | truncated (len) | mean gen tokens |
|---|---|---|---|---|
| base c64 | 91.43% | 0.77 | 11 | 286 |
| base c8 | 91.28% | 0.78 | 12 | 284 |
| cand c64 | 90.75% | 0.80 | 7 | 284 |
| cand c8 | 91.36% | 0.77 | 8 | 284 |

| pair (A vs B) | A right/B wrong | B right/A wrong | acc(B)-acc(A) | SE | McNemar exact p | identical text |
|---|---|---|---|---|---|---|
| **cand vs base** (base_c64 vs cand_c64) | 35 | 26 | -0.68 pt | 0.59 | 0.306 | 101/1319 |
| cand vs base (c8) (base_c8 vs cand_c8) | 31 | 32 | +0.08 pt | 0.60 | 1.000 | 97/1319 |
| noise: base c64 vs c8 (base_c64 vs base_c8) | 28 | 26 | -0.15 pt | 0.56 | 0.892 | 98/1319 |
| noise: cand c64 vs c8 (cand_c64 vs cand_c8) | 24 | 32 | +0.61 pt | 0.57 | 0.350 | 96/1319 |

## wikitext-2-raw test, teacher-forced NLL, 1024-token windows (BOS + window, all window tokens scored)

| run | windows | tokens | NLL/token (nats) | ppl |
|---|---|---|---|---|
| base c16 | 291 | 297984 | 2.53816 | 12.6564 |
| cand c16 | 291 | 297984 | 2.59841 | 13.4424 |

| pair (A vs B) | mean NLL/token B-A (nats) | SE (paired over windows) | t | windows with B>A |
|---|---|---|---|---|
| **cand vs base** (base_c16 vs cand_c16) | +0.060250 | 0.001298 | +46.42 | 286/291 |
