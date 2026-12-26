import concurrent.futures as cf
import json
import os
import socket
import subprocess as sp
import time
import urllib.request as http
from pathlib import Path

exe = "verified/llama-b13665/ollama"
root = Path("sandbox").resolve()
root.mkdir(exist_ok=True)
Path("Modelfile").write_text("FROM ./smol.gguf\n")
for mode in ("0", "1"):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        host = "127.0.0.1:" + str(s.getsockname()[1])
    env = dict(
        os.environ,
        HOME=str(root),
        OLLAMA_HOST=host,
        OLLAMA_MODELS=str(root / "models"),
        OLLAMA_NUM_PARALLEL="4",
        OLLAMA_DEBUG="1",
        OLLAMA_NO_CLOUD="1",
        OLLAMA_KV_UNIFIED=mode,
    )
    log = open("api" + mode + ".log", "w")
    p = sp.Popen([exe, "serve"], env=env, stdout=log, stderr=log)
    try:
        for _ in range(120):
            try:
                with http.urlopen("http://" + host + "/api/version", timeout=2):
                    break
            except OSError:
                time.sleep(0.1)
        if mode == "0":
            sp.run(
                [exe, "create", "localbench", "-f", "Modelfile"],
                env=env,
                check=True,
                stdout=log,
                stderr=log,
                timeout=40,
            )

        def generate(i):
            params = dict(
                model="localbench",
                prompt="Write a short story about " + i,
                stream=False,
                raw=True,
                options=dict(num_ctx=512, num_predict=16, num_gpu=0, temperature=0),
            )
            with http.urlopen(
                "http://" + host + "/api/generate",
                json.dumps(params).encode(),
                timeout=60,
            ) as r:
                data = json.load(r)
                assert data["done"] and data["eval_count"] > 0
                return data["eval_count"]

        print(mode, generate("houses"), flush=True)
        with cf.ThreadPoolExecutor(3) as pool:
            print(mode, list(pool.map(generate, ["fish", "cars", "trees"])), flush=True)
    finally:
        p.terminate()
        try:
            p.wait(10)
        except sp.TimeoutExpired:
            p.kill()
            p.wait()
        log.close()
