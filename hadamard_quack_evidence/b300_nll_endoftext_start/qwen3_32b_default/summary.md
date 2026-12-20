## wikitext-2-raw test, teacher-forced NLL, 1024-token windows (BOS + window, all window tokens scored)

| run | windows | tokens | NLL/token (nats) | ppl |
|---|---|---|---|---|
| base c16 | 291 | 297984 | 2.73556 | 15.4184 |
| cand c16 | 291 | 297984 | 2.75613 | 15.7389 |

| pair (A vs B) | mean NLL/token B-A (nats) | SE (paired over windows) | t | windows with B>A |
|---|---|---|---|---|
| **cand vs base** (base_c16 vs cand_c16) | +0.020571 | 0.010417 | +1.97 | 135/291 |
