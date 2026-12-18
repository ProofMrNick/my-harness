import asyncio
import base64
import json
import os
import pathlib
import subprocess
import sys
import websockets


HERE = pathlib.Path(__file__).parent
SANDBOX = HERE.parent / "runs" / "smoke-workdir"
SANDBOX.mkdir(parents=True, exist_ok=True)
PORT = 8765

TASK = {
    "type": "task",
    "protocol": 1,
    "session": "test-001",
    "instruction": ("Используй инструмент write_file, чтобы записать строку "
                    "'hello from pirogov-harness' в файл hello.txt в рабочей папке. "
                    "Затем инструментом read_file прочитай его обратно для проверки. "
                    "Не используй bash. Завершись ответом без инструментов: одно предложение-итог."),
    "workdir": str(SANDBOX),
    "limits": {"agent_timeout_sec": 300, "exec_timeout_sec": 60},
    "mcp_servers": [],
}


def load_env(path: pathlib.Path) -> dict:
    env = dict(os.environ)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.split("#", 1)[0].strip()   # removion inline-comments
    return env


async def main():
    env = load_env(HERE / "local.env")
    env["PORT"] = str(PORT)
    proc = subprocess.Popen([sys.executable, "serve.py"], cwd=HERE, env=env)
    try:
        ws = None
        for _ in range(40):
            try:
                ws = await websockets.connect(f"ws://127.0.0.1:{PORT}", max_size=16 * 2**20)
                break
            except OSError:
                await asyncio.sleep(0.5)
        if ws is None:
            print("SMOKE FAILED: serve.py не поднял порт")
            return
        async with ws:
            await ws.send(json.dumps(TASK))
            while True:
                try:
                    frame = json.loads(await ws.recv())
                except websockets.ConnectionClosed:
                    print("соединение закрыто harness'ом")
                    break
                t = frame.get("type")
                if t == "error":
                    print("HARNESS ERROR:", frame.get("message"))
                    break
                if t == "exec":
                    p = subprocess.run(frame["command"], shell=True, cwd=SANDBOX,
                                       capture_output=True, text=True, timeout=60)
                    reply = {"type": "result", "id": frame["id"],
                             "exit_code": p.returncode, "output": p.stdout + p.stderr,
                             "truncated": False, "timed_out": False}
                elif t == "read_file":
                    path = SANDBOX / frame["path"]
                    if path.exists():
                        reply = {"type": "result", "id": frame["id"], "ok": True,
                                 "content_b64": base64.b64encode(path.read_bytes()).decode(),
                                 "size": path.stat().st_size, "truncated": False}
                    else:
                        reply = {"type": "result", "id": frame["id"], "ok": False,
                                 "error": f"file not found: {frame['path']}"}
                elif t == "write_file":
                    path = SANDBOX / frame["path"]
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with open(path, "ab" if frame.get("append") else "wb") as f:
                        f.write(base64.b64decode(frame["content_b64"]))
                    reply = {"type": "result", "id": frame["id"], "ok": True,
                             "size": path.stat().st_size}
                elif t == "done":
                    print("SUMMARY:", frame.get("final_message"))
                    break
                elif t in ("log", "usage"):
                    if t == "log":
                        print("LOG:", frame.get("text"))
                    continue
                else:
                    reply = {"type": "result", "id": frame.get("id"), "ok": False,
                             "error": f"unsupported request type: {t}"}
                await ws.send(json.dumps(reply))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    ok = (SANDBOX / "hello.txt").exists() and "hello from" in (SANDBOX / "hello.txt").read_text()
    print("SMOKE PASSED" if ok else "SMOKE FAILED")


asyncio.run(main())