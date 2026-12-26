# Ollama KV cache benchmarks

How much does a gap between active inference slots cost? This experiment compares separate and capped unified KV caches on an Apple M5 using the llama-server build pinned by Ollama.

[Reproduce the runs](REPRODUCE.md) · [Raw measurements](results/metal/) · [Ollama issue #20398](https://github.com/ollama/ollama/issues/20398) · [Integration PR #20927](https://github.com/ollama/ollama/pull/20927)

**With slots 0, 1 and 3 active, capped sharing improved median throughput by 72–94%.** With slots 1, 2 and 3 active, the median fell by 0.7–8.4%. The difference matters for servers where requests end at different times.

![Throughput change by model and active slots, with approximate 95% intervals](results/throughput.svg)

## Metal results

Median aggregate generated tokens per second, including prompt processing. Each cell shows separate → capped unified KV. All models use Q4_K_M weights.

| Model | Slot gap | Mixed lengths, slot gap | Adjacent slots |
| --- | ---: | ---: | ---: |
| SmolLM2 135M | 501.56 → 973.30 | 406.36 → 584.59 | 1,006.98 → 922.88 |
| SmolLM2 360M | 297.31 → 511.03 | 239.58 → 340.86 | 552.68 → 519.63 |
| Qwen2.5 0.5B | 245.33 → 429.00 | 196.67 → 287.65 | 433.92 → 430.92 |

- **Output consistency.** All 894 paired greedy token sequences matched across cache modes, including the long-context controls. Other prompts and sampling strategies may behave differently.
- **Memory.** KV allocations stayed constant. At 2,048 tokens per slot, Metal compute buffers grew by 11.76–44.88 MiB. [Memory data](results/metal/memory.csv)
- **Long context.** With four nearly full 8,192-token slots, Qwen2.5 fell from 7.06 to 6.56 tokens/s. This stress check covers only three batches per mode. [Full table and intervals](results/metal/summary.csv)
- **CPU control.** In a separate five-run experiment on SmolLM2 135M, gap throughput rose from 461.42 to 582.84 tokens/s. Adjacent throughput went from 584.40 to 581.02. The CPU test used shorter contexts and longer outputs. [CPU runs](results/cpu/runs.txt)

## Verify the numbers

From the repository root, run this with Python 3.12. It uses the standard library and needs no model files or network access.

```sh
python3 scripts/verify.py
```

The verifier checks the batch structure and token counts, recomputes throughput from wall time, compares paired outputs, regenerates both Metal CSVs in a temporary directory and checks the CPU medians.

## What the Ollama patch changes

The speed measurements compare **existing llama-server cache modes** directly. [The patch](ollama-m5.patch) addresses a separate integration problem. With four 1,024-token slots, enabling unified KV alone let one request use all 4,096 tokens. The patch supplies the configured per-slot limit when sharing is enabled and respects explicit overrides. The default remains separate.

[Ollama API checks](results/api.txt) record native slot sizes and response hashes for default, shared, disabled, explicit-limit, uncapped and single-slot runs. [Go test output](results/go.txt) covers the runner and environment packages.

## Scope

One Apple M5, 16 GB unified memory, one pinned runner build and three small models. The fixed-slot trials use synthetic inputs to isolate scheduling effects. These results do not establish an expected gain on CUDA, MLX, larger models or production traffic.
