# test scenario woth no Docker
import asyncio
import json
import os
import pathlib
import subprocess
import sys
import websockets

SANDBOX = pathlib.Path("D:/Jupyter/University Studies/agents_course/FINAL_TEST/runs/smoke-workdir")
SANDBOX.mkdir(parents=True, exist_ok=True)
PORT = 8765

TASK = {
    "type": "task",
    "protocol": 1,
    "session": "test-001",
    "instruction": "Запиши строку 'hello from pirogov-harness' в файл hello.txt в рабочей папке. Затем прочитай его обратно для проверки и заверши работу done с одним предложением.",
    "workdir": str(SANDBOX),
    "limits": {"agent_timeout_sec": 300, "exec_timeout_sec": 60},
    "mcp_servers": [],
}


def load_env(path: pathlib.Path) -> dict:
    env = dict(os.environ)
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env

async def main():
    env = load_env(pathlib.Path(__file__).parent / "local.env")
    env["PORT"] = str(PORT)
    proc = subprocess.Popen([sys.executable, "serve.py"],
                            cwd=pathlib.Path(__file__).parent, env=env)
    await asyncio.sleep(3)
    async with websockets.connect(f"ws://127.0.0.1:{PORT}", max_size=16*2**20) as ws:
        await ws.send(json.dumps(TASK))
        while True:
            frame = json.loads(await ws.recv())
            t = frame.get("type")
            if t == "exec":
                p = subprocess.run(frame["command"], shell=True, cwd=SANDBOX,
                                   capture_output=True, text=True, timeout=60)
                reply = {"type": "result", "id": frame["id"],
                         "exit_code": p.returncode, "output": p.stdout + p.stderr,
                         "truncated": False, "timed_out": False}
            elif t == "read_file":
                path = SANDBOX / frame["path"]
                if path.exists():
                    import base64
                    reply = {"type": "result", "id": frame["id"], "ok": True,
                             "content_b64": base64.b64encode(path.read_bytes()).decode(),
                             "size": path.stat().st_size, "truncated": False}
                else:
                    reply = {"type": "result", "id": frame["id"], "ok": False,
                             "error": f"file not found: {frame['path']}"}
            elif t == "write_file":
                import base64
                path = SANDBOX / frame["path"]
                path.parent.mkdir(parents=True, exist_ok=True)
                data = base64.b64decode(frame["content_b64"])
                mode = "ab" if frame.get("append") else "wb"
                with open(path, mode) as f:
                    f.write(data)
                reply = {"type": "result", "id": frame["id"], "ok": True,
                         "size": path.stat().st_size}
            elif t == "done":
                print("SUMMARY:", frame.get("final_message"))
                break
            elif t == "log":
                print("LOG:", frame.get("text"))
                continue
            elif t == "usage":
                continue
            else:
                reply = {"type": "result", "id": frame.get("id"), "ok": False,
                         "error": f"unsupported request type: {t}"}
            await ws.send(json.dumps(reply))
    proc.terminate()
    ok = (SANDBOX / "hello.txt").exists() and "hello from" in (SANDBOX / "hello.txt").read_text()
    print("SMOKE PASSED" if ok else "SMOKE FAILED")

asyncio.run(main())

