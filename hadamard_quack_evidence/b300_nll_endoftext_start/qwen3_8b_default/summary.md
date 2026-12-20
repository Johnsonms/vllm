## wikitext-2-raw test, teacher-forced NLL, 1024-token windows (BOS + window, all window tokens scored)

| run | windows | tokens | NLL/token (nats) | ppl |
|---|---|---|---|---|
| base c16 | 291 | 297984 | 2.66019 | 14.2990 |
| cand c16 | 291 | 297984 | 2.95825 | 19.2643 |

| pair (A vs B) | mean NLL/token B-A (nats) | SE (paired over windows) | t | windows with B>A |
|---|---|---|---|---|
| **cand vs base** (base_c16 vs cand_c16) | +0.298064 | 0.005496 | +54.23 | 287/291 |
