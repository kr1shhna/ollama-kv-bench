import concurrent.futures as cf
import hashlib
import json
import os
import re
import socket
import subprocess as sp
import tempfile
import time
import urllib.request as http
from pathlib import Path

exe = "../verified/llama-b13665/ollama"
prompts = [
    ("Return just the result of 29 plus 18.", 12),
    ("Explain in a short paragraph how a transformer uses an attention mask.", 64),
    (
        "Write a Python function that returns the minimum value in a list of integers.",
        44,
    ),
]


def test(root, mode, opts, expect, slots=4):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        host = "127.0.0.1:" + str(s.getsockname()[1])
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("OLLAMA_", "LLAMA_ARG_"))
    }
    env.update(
        HOME=str(root),
        OLLAMA_HOST=host,
        OLLAMA_MODELS=str(root / "models"),
        OLLAMA_NUM_PARALLEL=str(slots),
        OLLAMA_DEBUG="1",
        OLLAMA_NO_CLOUD="1",
        **opts,
    )
    log = Path(f"api-{mode}.log")
    with log.open("w") as f:
        p = sp.Popen([exe, "serve"], env=env, stdout=f, stderr=f)
        try:
            for _ in range(200):
                try:
                    with http.urlopen("http://" + host + "/api/version", timeout=2):
                        break
                except OSError:
                    time.sleep(0.1)
            if mode == "base":
                mf = root / "Modelfile"
                mf.write_text("FROM " + str(Path("500.gguf").resolve()) + "\n")
                sp.run(
                    [exe, "create", "localbench", "-f", str(mf)],
                    env=env,
                    check=True,
                    stdout=f,
                    stderr=f,
                    timeout=60,
                )

            def gen(item):
                prompt, k = item
                params = dict(
                    model="localbench",
                    prompt=prompt,
                    stream=False,
                    raw=True,
                    options=dict(num_ctx=1024, num_predict=k, seed=123, temperature=0),
                )
                with http.urlopen(
                    "http://" + host + "/api/generate",
                    json.dumps(params).encode(),
                    timeout=60,
                ) as r:
                    data = json.load(r)
                    assert data["done"] and data["eval_count"] > 0
                    return hashlib.sha256(data["response"].encode()).hexdigest()

            gen(("Hello", 4))
            with cf.ThreadPoolExecutor(3) as pool:
                out = list(pool.map(gen, prompts))
            lines = re.findall(
                "initializing, n_slots = (\\d+), n_ctx_slot = (\\d+), kv_unified = '(\\w+)'",
                log.read_text(),
            )
            print(mode, lines, out, flush=True)
            assert lines[-1] == (str(slots), *expect), lines
            return out
        finally:
            p.terminate()
            try:
                p.wait(10)
            except sp.TimeoutExpired:
                p.kill()
                p.wait()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        on = {"LLAMA_ARG_KV_UNIFIED": "1"}
        base = test(root, "base", {}, ("1024", "false"))
        for m, opts, expected in [
            ("shared", on, ("1024", "true")),
            (
                "override",
                dict(on, LLAMA_ARG_KV_UNIFIED_PER_SLOT="768"),
                ("768", "true"),
            ),
            ("uncapped", dict(on, LLAMA_ARG_KV_UNIFIED_PER_SLOT="0"), ("4096", "true")),
            ("disabled", {"LLAMA_ARG_KV_UNIFIED": "0"}, ("1024", "false")),
        ]:
            res = test(root, m, opts, expected)
            print(
                "matching responses", sum(a == b for a, b in zip(base, res)), flush=True
            )
        single = test(root, "single", on, ("1024", "true"), 1)
        control = test(root, "singlecontrol", {}, ("1024", "false"), 1)
        print(
            "single matching responses",
            sum(a == b for a, b in zip(single, control)),
            flush=True,
        )
