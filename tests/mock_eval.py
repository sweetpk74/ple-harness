"""Mock PLE evaluator for harness end-to-end tests.

Emulates the serve protocol (docs/protocol.md) against a temporary
directory that plays the task container:

- sends one task message (a MOCK of the public dev task
  `footing-settlement-verification`: synthetic input files, clearly
  labelled MOCK -- NOT real dev-task data, which is gated),
- answers exec / read_file / write_file requests inside the temp dir,
- records log / usage / done frames,
- checks the deliverable the harness claims actually exists.

Run: python3 mock_eval.py [harness_ws_port] [workdir]
"""

import asyncio
import base64
import json
import os
import subprocess
import sys
import tempfile

import websockets

MOCK_INSTRUCTION = """MOCK TASK (synthetic, for harness testing only -- not a real
PLE dev task).

Verify the settlement of spread footing B-2 (2.4 m x 2.4 m) on stiff clay.
Input data is in /app/input.txt. Write your verification report to
/app/output/report.md, with the computed settlement in mm, the allowable
settlement, and a PASS/FAIL verdict. Show your method and units."""

MOCK_INPUT = """Footing B-2 settlement inputs (MOCK data)
footing: 2.4 m x 2.4 m
bearing pressure q: 145 kPa
soil: stiff clay, Cc = 0.28, e0 = 0.72
compressible layer H: 6.0 m
initial effective stress sigma'_v0: 108 kPa
stress increase delta_sigma: 62 kPa
allowable settlement: 25 mm
"""


async def handle(ws, workdir, result):
    task = {
        "type": "task",
        "protocol": 1,
        "session": "mock-session-001",
        "instruction": MOCK_INSTRUCTION,
        "workdir": "/app",
        "limits": {
            "agent_timeout_sec": 600,
            "exec_timeout_sec": 120,
            "max_output_bytes": 100000,
            "max_write_bytes": 10000000,
        },
        "mcp_servers": [],
    }
    await ws.send(json.dumps(task))
    async for frame in ws:
        msg = json.loads(frame)
        mtype = msg.get("type")
        if mtype == "result":
            continue
        if mtype in ("log", "usage"):
            result.setdefault(mtype, []).append(msg)
            continue
        if mtype in ("done", "error"):
            result["final"] = msg
            return
        rid = msg.get("id")
        if mtype == "exec":
            # The mock container is a temp dir; map the task's /app paths
            # onto it so the harness's absolute paths resolve.
            app_dir = os.path.join(workdir, "app")
            cmd = msg["command"].replace("/app", app_dir)
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=app_dir,
                capture_output=True,
                text=True,
                timeout=min(msg.get("timeout_sec", 120), 120),
            )
            await ws.send(json.dumps({
                "type": "result", "id": rid,
                "exit_code": proc.returncode,
                "output": proc.stdout + proc.stderr,
                "truncated": False, "timed_out": False,
            }))
        elif mtype == "read_file":
            path = os.path.join(workdir, msg["path"].lstrip("/"))
            try:
                with open(path, "rb") as f:
                    data = f.read()
                await ws.send(json.dumps({
                    "type": "result", "id": rid, "ok": True,
                    "content_b64": base64.b64encode(data).decode(),
                    "size": len(data), "truncated": False,
                }))
            except OSError as exc:
                await ws.send(json.dumps({
                    "type": "result", "id": rid, "ok": False,
                    "error": str(exc),
                }))
        elif mtype == "write_file":
            path = os.path.join(workdir, msg["path"].lstrip("/"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            data = base64.b64decode(msg["content_b64"])
            mode = "ab" if msg.get("append") else "wb"
            with open(path, mode) as f:
                f.write(data)
            await ws.send(json.dumps({
                "type": "result", "id": rid, "ok": True,
                "size": os.path.getsize(path),
            }))
        elif mtype == "http":
            await ws.send(json.dumps({
                "type": "result", "id": rid, "ok": False,
                "error": "mock evaluator has no MCP servers",
            }))
        else:
            await ws.send(json.dumps({
                "type": "result", "id": rid, "ok": False,
                "error": f"unknown request type {mtype}",
            }))


async def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 18765
    result = {}
    with tempfile.TemporaryDirectory(prefix="ple-mock-task-") as workdir:
        app = os.path.join(workdir, "app")
        os.makedirs(app)
        with open(os.path.join(app, "input.txt"), "w") as f:
            f.write(MOCK_INPUT)
        # The harness is the WebSocket server; the evaluator connects to it.
        for attempt in range(30):
            try:
                ws = await websockets.connect(
                    f"ws://127.0.0.1:{port}",
                    max_size=16 * 2**20,
                    ping_interval=None,
                )
                break
            except OSError:
                await asyncio.sleep(1)
        else:
            print("MOCK EVAL: could not connect to the harness")
            sys.exit(1)
        try:
            await asyncio.wait_for(handle(ws, workdir, result), timeout=300)
        except asyncio.TimeoutError:
            result["final"] = {"type": "error", "message": "mock timeout"}
        finally:
            await ws.close()
        deliverable = os.path.join(app, "output", "report.md")
        ok = os.path.exists(deliverable)
        print("MOCK EVAL RESULT")
        print(f"  final frame: {result.get('final', {}).get('type')}")
        print(f"  final message: {(result.get('final', {}).get('final_message') or '')[:400]}")
        print(f"  log frames: {len(result.get('log', []))}")
        print(f"  usage frames: {len(result.get('usage', []))}")
        print(f"  deliverable /app/output/report.md exists: {ok}")
        if ok:
            print("  deliverable content:")
            with open(deliverable) as f:
                print("  " + f.read().replace("\n", "\n  "))
        final = result.get("final", {})
        passed = (
            final.get("type") == "done"
            and ok
            and "18 mm" in (final.get("final_message") or "")
            and "READY" in (final.get("final_message") or "")
        )
        print("MOCK EVAL: " + ("PASS" if passed else "FAIL"))
        sys.exit(0 if passed else 1)


if __name__ == "__main__":
    asyncio.run(main())
