# llama31_8b

## GSM8K test (n=1319), 0-shot CoT chat, temperature 0, exact match on final number

| run | acc | SE | truncated (len) | mean gen tokens |
|---|---|---|---|---|
| base c64 | 83.62% | 1.02 | 23 | 239 |
| base c8 | 83.47% | 1.02 | 15 | 237 |
| cand c64 | 83.32% | 1.03 | 22 | 239 |
| cand c8 | 83.09% | 1.03 | 24 | 239 |

| pair (A vs B) | A right/B wrong | B right/A wrong | acc(B)-acc(A) | SE | McNemar exact p | identical text |
|---|---|---|---|---|---|---|
| **cand vs base** (base_c64 vs cand_c64) | 67 | 63 | -0.30 pt | 0.86 | 0.793 | 131/1319 |
| cand vs base (c8) (base_c8 vs cand_c8) | 73 | 68 | -0.38 pt | 0.90 | 0.736 | 119/1319 |
| noise: base c64 vs c8 (base_c64 vs base_c8) | 77 | 75 | -0.15 pt | 0.93 | 0.935 | 135/1319 |
| noise: cand c64 vs c8 (cand_c64 vs cand_c8) | 70 | 67 | -0.23 pt | 0.89 | 0.864 | 136/1319 |

## wikitext-2-raw test, teacher-forced NLL, 1024-token windows (BOS + window, all window tokens scored)

| run | windows | tokens | NLL/token (nats) | ppl |
|---|---|---|---|---|
| base c16 | 282 | 288768 | 2.17332 | 8.7874 |
| cand c16 | 282 | 288768 | 2.17333 | 8.7875 |

| pair (A vs B) | mean NLL/token B-A (nats) | SE (paired over windows) | t | windows with B>A |
|---|---|---|---|---|
| **cand vs base** (base_c16 vs cand_c16) | +0.000006 | 0.000260 | +0.02 | 150/282 |
