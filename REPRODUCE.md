# Reproduce the measurements

## Offline verification

Run `python3 scripts/verify.py` at the repository root. To redraw the figure, run `python3 scripts/chart.py`. The [summary](results/metal/summary.csv) is derived from 582 timed batches stored in 38 JSONL files. Each matching log is a filtered extract showing the hardware, offload, buffer sizes, slot count and oversized-request check. The scripts use Python assertions, so run without optimization.

## Fresh benchmark

Use macOS arm64, Python 3.12 and an M5 for the matching hardware checks. The integration build also needs Xcode command-line tools and Go (tested with 1.27.5). Only the API check requires building Ollama. All benchmark servers bind to loopback. Use an idle machine on power and keep other inference workloads stopped.

Run from the repository root. The ignored `run/` directory keeps new results separate from the published data. Start with an empty directory for each experiment.

```sh
mkdir -p run/gpu run/verified
cd run
curl -fL https://github.com/ggml-org/llama.cpp/releases/download/b13665/llama-b13665-bin-macos-arm64.tar.gz -o runner.tgz
echo '14bbc8c4fb70ce519b6c3b6483284b8b55bf2faafe376ef278155960573b4fb7  runner.tgz' | shasum -a 256 -c - && tar -xzf runner.tgz -C verified
curl -fL https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf -o smol.gguf
curl -fL https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/resolve/main/SmolLM2-360M-Instruct-Q4_K_M.gguf -o gpu/360.gguf
curl -fL https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf -o gpu/500.gguf
cd gpu
python3 ../../scripts/metal.py 135 360 500
python3 ../../scripts/metal.py stress
python3 ../../scripts/summarize.py
cd ..
python3 ../scripts/cpu.py > cpu.txt
```

The Metal harness checks all three model SHA-256 digests before loading. Numeric model IDs 135 and 360 refer to SmolLM2 Instruct, 500 to Qwen2.5 Instruct. Full logs and CSVs appear in `run/gpu/`. The CPU control uses four threads, 512 tokens per slot, 24 prompt tokens and 96 generated tokens per request.

## Ollama integration

Continue from `run/`. The patch matches [commit 33d0f01](https://github.com/ollama/ollama/pull/20927/commits/33d0f018a76f4757847881803e95ffcc09e5b880). It uses the existing runner settings. Explicit zero preserves uncapped sharing.

```sh
git clone https://github.com/ollama/ollama.git source
cd source
git checkout 09eb4b80afb0ea8b8cb321362421c0c16d0451f9
git apply ../../ollama-m5.patch
go test -count=1 ./llm ./envconfig
go build -o ../verified/llama-b13665/ollama .
cd ../gpu
python3 ../../scripts/api.py
```

The API harness uses an isolated temporary model store and three natural-language prompts. Compare response hashes within the same slot count. Different concurrency levels can change generated output.

## Experimental design
See results/metal/summary.csv for medians, relative changes, paired token matches and approximate 95% intervals. See results/metal/memory.csv for buffer sizes and maximum post-batch sampled RSS. These memory measures overlap on unified memory hardware and should not be summed. Samples can miss transient peaks. Logs included here are filtered to relevant device and configuration lines.

The direct Metal test pins requests to llama-server slots. Four slots, 2048 tokens each, no prompt caching or context checkpoints, four host threads, greedy decoding. Each mode has six fresh server runs with five randomized rounds per run. Mode order alternates across blocks. Times include prompt processing, local HTTP and decoding. Throughput is total generated tokens divided by elapsed wall time across the concurrent requests. Percent change is the ratio of medians minus one. Intervals resample six paired blocks with replacement 2000 times. The small number of blocks and single device limit generalization.

- gap uses slots 0,1,3 and adj uses 1,2,3. Identical 24-token inputs and 32 generated tokens.
- mixed uses 0,1,3 with distinct synthetic inputs of 48,125,74 tokens and outputs of 12,40,26 tokens.
- long uses all four slots once per block with prompts of 1940 to 1985 tokens and 16 generated tokens each. Stress-500 increases the slot limit to 8192 and uses three successive batches per mode. No interval for this single-block stress run.
- Each fresh server rejects a prompt two tokens over the cap and then serves a short request. The token comparison checks exact greedy output sequences across modes for matched workloads. This cannot establish correctness on arbitrary prompts.
