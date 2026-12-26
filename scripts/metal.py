import concurrent.futures as cf
import hashlib
import json
import os
import random
import socket
import subprocess as sp
import sys
import threading
import time
import urllib.error
import urllib.request as http
from pathlib import Path

models = {
    "135": (
        "../smol.gguf",
        "2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d",
    ),
    "360": (
        "360.gguf",
        "2fa3f013dcdd7b99f9b237717fa0b12d75bbb89984cc1274be1471a465bac9c2",
    ),
    "500": (
        "500.gguf",
        "6eb923e7d26e9cea28811e1a8e852009b21242fb157b26149d3b188f3a8c8653",
    ),
}


def run(model, mode, block, count, stress=False):
    path, digest = models[model]
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}/"
    cap = 8192 if stress else 2048
    name = ("stress-" if stress else "") + f"{model}-{mode}-{block}"
    log = Path(name + ".log")
    cmd = [
        "../verified/llama-b13665/llama-server",
        "-m",
        path,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-np",
        "4",
        "-c",
        str(4 * cap),
        "-ngl",
        "99",
        "-t",
        "4",
        "--no-webui",
        "--offline",
        "-cram",
        "0",
        "-ctxcp",
        "0",
        "-lv",
        "4",
        "--device",
        "MTL0",
    ]
    if mode == "shared":
        cmd += ["--kv-unified", "--kv-unified-per-slot", str(cap)]
    else:
        cmd += ["--no-kv-unified"]
    with log.open("w") as f:
        proc = sp.Popen(
            cmd,
            stdout=f,
            stderr=f,
            env={k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")},
        )

    def request(data):
        try:
            with http.urlopen(
                url + "completion", json.dumps(data).encode(), timeout=60
            ) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            return json.load(e)

    try:
        for _ in range(600):
            if proc.poll() != None:
                raise RuntimeError(log.read_text()[-500:])
            try:
                with http.urlopen(url + "health", timeout=1):
                    break
            except OSError:
                time.sleep(0.1)
        logs = log.read_text()
        assert (
            f"n_ctx_slot = {cap}" in logs and "offloaded" in logs and "MTL0" in logs
        ), logs[-500:]

        def job(i, n, k, kind):
            prompt = (
                [1] + [42] * (n - 1)
                if kind in ("gap", "adj", "warm")
                else [1] + [100 + (j * 17 + i * 19) % 900 for j in range(n - 1)]
            )
            return dict(
                prompt=prompt,
                id_slot=i,
                n_predict=k,
                temperature=0,
                seed=123,
                ignore_eos=True,
                cache_prompt=False,
                return_tokens=True,
            )

        reject = request(job(0, cap + 2, 1, "long"))
        assert reject["error"]["n_ctx"] == cap, reject
        assert request(job(0, 24, 8, "warm"))["tokens_predicted"] == 8
        layouts = {
            "gap": [(0, 24, 32), (1, 24, 32), (3, 24, 32)],
            "adj": [(1, 24, 32), (2, 24, 32), (3, 24, 32)],
            "mixed": [(0, 48, 12), (1, 125, 40), (3, 74, 26)],
            "long": [(i, cap - 108 + i * 15, 16) for i in range(4)],
        }
        with cf.ThreadPoolExecutor(4) as pool, open(name + ".jsonl", "w") as out:
            for rep in range(count):
                kinds = ["gap", "adj", "mixed"] + (["long"] if rep == 0 else [])
                if stress:
                    kinds = ["long"]
                random.Random(rep + block * count).shuffle(kinds)
                for kind in kinds:
                    tasks = layouts[kind]
                    gate = threading.Barrier(len(tasks))

                    def call(t):
                        data = job(*t, kind)
                        gate.wait()
                        start = time.perf_counter()
                        r = request(data)
                        end = time.perf_counter()
                        assert (
                            r.get("id_slot") == t[0]
                            and r.get("tokens_predicted") == t[2]
                            and len(r.get("tokens", [])) == t[2]
                        ), str(r)[:400]
                        return start, end, r["tokens"]

                    rows = list(pool.map(call, tasks))
                    dt = max(x[1] for x in rows) - min(x[0] for x in rows)
                    rss = int(
                        sp.check_output(["ps", "-o", "rss=", "-p", str(proc.pid)])
                    )
                    print(
                        json.dumps(
                            dict(
                                model=model,
                                mode=mode,
                                block=block,
                                rep=rep,
                                kind=kind,
                                tps=sum(t[2] for t in tasks) / dt,
                                rss_kib=rss,
                                seconds=dt,
                                tokens=[x[2] for x in rows],
                            )
                        ),
                        file=out,
                        flush=True,
                    )
        assert request(job(0, 24, 8, "warm"))["tokens_predicted"] == 8
        print(name, "ok", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(8)
        except sp.TimeoutExpired:
            proc.kill()
            proc.wait()


if __name__ == "__main__":
    if sys.argv[1:] == ["stress"]:
        for mode in ["separate", "shared"]:
            run("500", mode, 0, 3, True)
        sys.exit()
    for model in sys.argv[1:]:
        for block in range(6):
            for mode in (
                ["separate", "shared"] if block % 2 == 0 else ["shared", "separate"]
            ):
                run(model, mode, block, 5)
