# Earlier experiments

These files preserve the exploratory runs for [issue #20398](https://github.com/ollama/ollama/issues/20398). They are excluded from the headline results.

- `pilot.py` and `pilot.txt` used [stories15M](https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories15M-q4_0.gguf) as `tiny.gguf`. Its 128-token context ceiling masked the difference between capped and uncapped sharing. The CPU harness switched to SmolLM2 for the published comparison.
- `initial.patch`, `initial_api.py` and `initial_api.txt` document the superseded prototype with a dedicated Ollama switch. It used the same base commit as the current patch. Apply only one patch per checkout. Run these scripts from a disposable copy of the run directory in the [reproduction guide](../REPRODUCE.md). The early API script creates a Modelfile and a local sandbox directory.
