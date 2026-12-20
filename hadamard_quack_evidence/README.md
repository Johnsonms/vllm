Raw output for the PR description (not published; attach as a gist or in <details>). 5.8 MB.

- b200/: the 21 measured `vllm bench serve` result blocks behind the B200 row (b200_bench_serve_raw.txt) and their JSON (bench_json/); pytest logs of commit c1038f673c with QuACK 0.6.5 and with no GPU visible (paths replaced by <vllm>, <venv>, <site-packages>); the run under VLLM_GPU_SYNC_CHECK=error.
- b300_speed/: bench JSON, stdout logs and greedy outputs of the B300 runs (Llama-3.1-8B, Qwen3-32B), Python 3.14.10.
- h100_speed/: bench output of the H100 runs and both pytest logs.
- h100_quality/: GSM8K per-item outputs (gzip) and per-window NLL sums for Llama-3.1-8B and Qwen3-8B (default, custom_ops all, eager, start-token variants), with summaries.
- b300_nll_endoftext_start/: per-window NLL sums of the B300 runs with the `<|endoftext|>` start token, with summaries.
- b200_nll_start_tokens/: per-window NLL sums of the B200 start-token runs (vLLM docs text) and the isolated rounding check (elide.out).
