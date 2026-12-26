import concurrent.futures as cf
import json
import os
import socket
import subprocess
import threading
import time
import urllib.error as err
import urllib.request as http


def run(mode, roundno):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}/"
    flags = {
        "separate": [],
        "unified": ["--kv-unified"],
        "capped": ["--kv-unified", "--kv-unified-per-slot", "512"],
    }[mode]
    log = open(f"{mode}{roundno}.log", "w")
    proc = subprocess.Popen(
        [
            "verified/llama-b13665/llama-server",
            "-m",
            "smol.gguf",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-np",
            "4",
            "-c",
            "2048",
            "-ngl",
            "0",
            "-t",
            "4",
            "--no-webui",
            "--offline",
            "-cram",
            "0",
            "-ctxcp",
            "0",
            *flags,
        ],
        stdout=log,
        stderr=log,
        env={k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")},
    )

    def post(slot, n=24, predict=96):
        data = dict(
            prompt=[1] + [42] * (n - 1),
            id_slot=slot,
            n_predict=predict,
            temperature=0,
            ignore_eos=True,
            cache_prompt=False,
        )
        try:
            with http.urlopen(
                base + "completion", json.dumps(data).encode(), timeout=25
            ) as r:
                return json.load(r)
        except err.HTTPError as e:
            return json.load(e)

    try:
        for _ in range(200):
            if proc.poll() != None:
                raise RuntimeError("server failed")
            try:
                with http.urlopen(base + "health", timeout=1):
                    break
            except OSError:
                time.sleep(0.1)
        assert post(0, 500, 1).get("tokens_predicted") == 1
        response = post(0, 550, 1)
        assert (
            response.get("tokens_predicted") == 1
            if mode == "unified"
            else response["error"]["n_ctx"] == 512
        ), str(response)[:220]
        print(
            mode,
            roundno,
            "550 tokens:",
            response.get("error", "accepted"),
            "recovery:",
            post(0, 8, 1).get("tokens_predicted"),
            flush=True,
        )
        for slots in [(1, 2, 3), (0, 1, 3)] if roundno % 2 else [(0, 1, 3), (1, 2, 3)]:
            gate = threading.Barrier(3)

            def call(i):
                gate.wait()
                r = post(i)
                assert r.get("tokens_predicted") == 96 and r.get("id_slot") == i, str(
                    r
                )[:300]
                return r

            with cf.ThreadPoolExecutor(3) as pool:
                t = time.monotonic()
                list(pool.map(call, slots))
                rate = 288 / (time.monotonic() - t)
                print(mode, roundno, slots, round(rate, 2), flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log.close()


if __name__ == "__main__":
    for i in range(5):
        for mode in (
            ["separate", "unified", "capped"]
            if not i
            else ["capped", "separate"]
            if i % 2
            else ["separate", "capped"]
        ):
            run(mode, i)
