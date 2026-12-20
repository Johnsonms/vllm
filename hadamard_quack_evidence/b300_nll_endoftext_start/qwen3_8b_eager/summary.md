## wikitext-2-raw test, teacher-forced NLL, 1024-token windows (BOS + window, all window tokens scored)

| run | windows | tokens | NLL/token (nats) | ppl |
|---|---|---|---|---|
| base c16 | 291 | 297984 | 2.96150 | 19.3270 |
| cand c16 | 291 | 297984 | 2.96360 | 19.3676 |

| pair (A vs B) | mean NLL/token B-A (nats) | SE (paired over windows) | t | windows with B>A |
|---|---|---|---|---|
| **cand vs base** (base_c16 vs cand_c16) | +0.002098 | 0.002605 | +0.81 | 155/291 |
