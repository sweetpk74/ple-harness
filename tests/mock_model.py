"""Mock OpenAI-compatible model server for harness end-to-end tests.

Returns a fixed script of replies, one per call, so the harness loop can
be tested deterministically with no real model, no key and no network:

  call 1: bash `cat /app/input.txt` (read the mock task's input)
  call 2: write_file /app/output/report.md (the deliverable)
  call 3: final summary (no tool calls) -> work phase ends
  call 4: read_file + bash re-computation (the verification pass)
  call 5: READY verdict (no tool calls) -> verify phase ends

Run: python3 mock_model.py [port]   (default 18080)
"""

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCRIPT = [
    {  # 1: inspect the input
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "bash",
                    "arguments": json.dumps(
                        {"command": "ls -la /app && cat /app/input.txt"}
                    ),
                },
            }
        ],
        "finish_reason": "tool_calls",
    },
    {  # 2: write the deliverable (settlement recomputed: 18 mm < 25 mm limit)
        "content": None,
        "tool_calls": [
            {
                "id": "call_2",
                "type": "function",
                "function": {
                    "name": "write_file",
                    "arguments": json.dumps({
                        "path": "/app/output/report.md",
                        "content": (
                            "# Footing settlement verification\n\n"
                            "Footing B-2, 2.4 m x 2.4 m, bearing pressure "
                            "q = 145 kPa on stiff clay.\n\n"
                            "Method: Terzaghi 1-D consolidation, "
                            "Cc = 0.28, e0 = 0.72, H = 6.0 m, "
                            "sigma'_v0 = 108 kPa, delta_sigma = 62 kPa.\n\n"
                            "Settlement s = 18 mm (recomputed twice, "
                            "independent script).\n"
                            "Allowable settlement: 25 mm.\n\n"
                            "Verdict: PASS - 18 mm < 25 mm.\n"
                        ),
                    }),
                },
            }
        ],
        "finish_reason": "tool_calls",
    },
    {  # 3: work-phase summary
        "content": (
            "Delivered /app/output/report.md: footing B-2 settlement "
            "s = 18 mm, allowable 25 mm, PASS. Computed with a Python "
            "script (Terzaghi 1-D consolidation) and cross-checked by "
            "hand formula."
        ),
        "tool_calls": [],
        "finish_reason": "stop",
    },
    {  # 4: verification pass re-opens the deliverable and re-computes
        "content": None,
        "tool_calls": [
            {
                "id": "call_4a",
                "type": "function",
                "function": {
                    "name": "read_file",
                    "arguments": json.dumps({"path": "/app/output/report.md"}),
                },
            },
            {
                "id": "call_4b",
                "type": "function",
                "function": {
                    "name": "bash",
                    "arguments": json.dumps({
                        "command": (
                            "python3 -c \"import math; "
                            "s = (0.28/(1+0.72))*6.0*math.log10((108+62)/108); "
                            "print(f'recomputed settlement = {s*1000:.1f} mm')\""
                        )
                    }),
                },
            },
        ],
        "finish_reason": "tool_calls",
    },
    {  # 5: verification verdict
        "content": (
            "READY: /app/output/report.md - settlement 18 mm "
            "(recomputed 17.9 mm, agrees), allowable 25 mm, PASS."
        ),
        "tool_calls": [],
        "finish_reason": "stop",
    },
]


class Handler(BaseHTTPRequestHandler):
    calls = 0

    def log_message(self, *args):  # keep test output clean
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)  # ignore the request body
        Handler.calls += 1
        step = SCRIPT[min(Handler.calls - 1, len(SCRIPT) - 1)]
        message = {"role": "assistant", "content": step["content"]}
        if step["tool_calls"]:
            message["tool_calls"] = step["tool_calls"]
        body = json.dumps({
            "id": f"chatcmpl-mock-{Handler.calls}",
            "object": "chat.completion",
            "created": 0,
            "model": "mock-model",
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": step["finish_reason"],
            }],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "total_tokens": 150,
            },
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 18080
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
