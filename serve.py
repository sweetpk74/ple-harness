# Copyright 2026 Umer Ali (LucidVine)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""LucidVine PLE harness: plan -> work -> verify -> deliver.

An agent harness for Physical-Engineering's Last Exam. It drives one
OpenAI-compatible model through each task in four explicit phases:

1. RECON (deterministic, in code, not left to the model): list the workdir,
   list the task's MCP tools when the task serves any, and hand the model a
   factual inventory before it plans.
2. WORK: the model explores files, computes with code (never by hand), and
   writes each deliverable exactly where the task asks for it.
3. VERIFY: a dedicated verification pass. The harness itself checks that
   every deliverable the task names actually exists, then asks the model to
   re-open each deliverable, re-run its key calculations with a fresh
   script, and confirm units, dimensions and formats. Up to two repair
   rounds fix what verification finds.
4. DELIVER: a short summary of each deliverable, where it is, and the key
   results -- this is the final message the graders read.

The harness speaks the PLE serve protocol (docs/protocol.md) through the
vendored taskbridge.py, and calls its model through the OpenAI Chat
Completions API using the environment the evaluator injects
(OPENAI_BASE_URL / OPENAI_API_KEY / MODEL_NAME). It contains no API keys.
"""

import asyncio
import json
import os
import re

import openai
import taskbridge

MODEL = os.environ.get("MODEL_NAME", "unknown-model")
# Highest reasoning level for the model family; REASONING_EFFORT overrides.
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-oss", "deepseek")
EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)
WRAP_UP_SEC = 300  # ask for the summary this long before the time limit
WRAP_UP = {
    "role": "user",
    "content": (
        "Time is almost up. Stop working, keep what is already written, "
        "and reply with your summary."
    ),
}
RESULT_CHARS = 20_000  # a longer tool result loses its middle
RETRY_WAITS = (5, 15, 30, 60, 120)
CONTEXT_FULL = re.compile(
    r"context.?(length|window)|prompt is too long|maximum prompt length"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
CUT_KEEP = 1000
MAX_NUDGES = 3
MAX_TOOL_TURNS = 200  # hard cap on work-phase tool turns
MAX_VERIFY_ROUNDS = 2  # repair rounds after a failed verification
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
CACHE_MARK = "claude" in MODEL.lower()

# The evaluator sets OPENAI_BASE_URL and OPENAI_API_KEY for every model.
# Non-streaming calls: a max-effort response can take many minutes before
# any bytes arrive, so the timeout matches the egress proxy's 30-minute
# idle limit.
client = openai.AsyncOpenAI(max_retries=5, timeout=1800)

SYSTEM = """You are a licensed professional engineer working on a real \
engineering task inside a Linux container with no internet access. Your \
tools act inside it, and bash starts in {workdir}.

Rules that decide whether your work passes:
- Read the task and every file it points to before you start. Do not guess \
at numbers that live in a file.
- Compute with code, never by hand. Write a script, run it, and keep the \
script in the container so the numbers can be re-run.
- Use SI units everywhere unless the task says otherwise. State every unit \
next to every number. Check dimensions: a force is not a pressure, a \
moment is not a shear.
- Cross-check every key result with a second, independent method \
(hand-check formula, a different script, or a table value). If the two \
disagree, stop and find out why before you write the deliverable.
- Write each deliverable exactly where and in the format the task asks, \
then open it again and read it back to check it.
- When you are done, reply without calling a tool: a short summary of each \
deliverable, where it is, and the key results with units."""

VERIFY_SYSTEM = """You are the checking engineer reviewing another \
engineer's deliverable package before it is issued. You are sceptical and \
precise. For each deliverable: open it and read it back; re-run its key \
calculations with a fresh script; check units, dimensions, signs and \
magnitudes against the task; check the file is in the format and place the \
task asked for. List every problem you find, or say clearly that the \
package is ready to issue. If you find a problem, fix it with your tools \
and re-check."""

VERIFY_PROMPT = """Verify the deliverable package for this task.

Task: {instruction}

Deliverables claimed so far:
{deliverables}

Check each one: open it, re-run its key numbers with a fresh script, and
confirm units and format. Reply with either
  READY: <one line per deliverable, with its key result and unit>
or
  FIX: <each problem, one per line, with the file and the wrong value>
If you reply FIX, use your tools to correct the files, then reply again."""


def tool(name, description, **params):
    """Build an OpenAI function-tool definition dictionary."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": v} for k, v in params.items()},
                "required": list(params),
            },
        },
    }


TOOLS = [
    tool(
        "bash",
        "Run a bash command (120 s limit) and return its exit code and output.",
        command="string",
    ),
    tool("read_file", "Read a text file.", path="string"),
    tool(
        "write_file",
        "Create or overwrite a file; parent folders are created.",
        path="string",
        content="string",
    ),
    tool(
        "mcp_list_tools",
        "List the tools of one of the task's MCP servers.",
        server="string",
    ),
    tool(
        "mcp_call_tool",
        "Call one tool on one of the task's MCP servers.",
        server="string",
        tool_name="string",
        arguments="string",
    ),
]


def clip(text):
    """Truncate `text` in the middle if it exceeds RESULT_CHARS."""
    if len(text) <= RESULT_CHARS:
        return text
    half = RESULT_CHARS // 2
    return (
        f"{text[:half]}\n[... {len(text) - RESULT_CHARS} characters cut"
        f" ...]\n{text[-half:]}"
    )


def marked(messages):
    """Mark system prompt + newest message for Claude prompt caching."""
    if not CACHE_MARK:
        return messages
    out = list(messages)
    for i in {0, len(out) - 1}:
        m, content = out[i], out[i].get("content")
        if isinstance(content, str) and content:
            out[i] = {
                **m,
                "content": [{
                    "type": "text",
                    "text": content,
                    "cache_control": {"type": "ephemeral"},
                }],
            }
        else:
            out[i] = {**m, "cache_control": {"type": "ephemeral"}}
    return out


async def run_tool(session, fn):
    """Execute one model tool call in the task container; return its output."""
    name = fn["name"]
    try:
        args = json.loads(fn["arguments"] or "{}")
        if not isinstance(args, dict):
            raise TypeError("not a JSON object")
        fn["arguments"] = json.dumps(args, allow_nan=False)
    except (TypeError, ValueError) as exc:
        fn["arguments"] = "{}"
        return (
            f"error: the arguments are not a JSON object ({exc}); send the"
            " call again"
        )
    try:
        if name == "bash":
            result = await session.exec(args["command"])
            return clip(f"exit code {result['exit_code']}\n{result['output']}")
        if name == "read_file":
            return clip(
                (await session.read_file(args["path"])).decode(
                    "utf-8", "replace"
                )
            )
        if name == "write_file":
            return (
                f"wrote {await session.write_file(args['path'], args['content'])}"
                f" bytes to {args['path']}"
            )
        if name == "mcp_list_tools":
            server = next(
                (s for s in session.mcp_servers if s.get("name") == args["server"]),
                None,
            )
            if server is None:
                return f"error: no MCP server named {args['server']}"
            mcp = taskbridge.MCPClient(session, str(server["url"]))
            await mcp.initialize()
            tools = await mcp.list_tools()
            return clip(
                "\n".join(
                    f"- {t['name']}: {t.get('description', '')[:300]}"
                    for t in tools
                )
                or "(no tools)"
            )
        if name == "mcp_call_tool":
            server = next(
                (s for s in session.mcp_servers if s.get("name") == args["server"]),
                None,
            )
            if server is None:
                return f"error: no MCP server named {args['server']}"
            try:
                call_args = json.loads(args.get("arguments") or "{}")
            except ValueError:
                return "error: arguments is not a JSON object"
            mcp = taskbridge.MCPClient(session, str(server["url"]))
            await mcp.initialize()
            result = await mcp.call_tool(args["tool_name"], call_args)
            return clip(json.dumps(result, default=str)[:RESULT_CHARS])
        return f"error: there is no tool named {name}"
    except (taskbridge.TaskError, taskbridge.MCPError, KeyError, ValueError) as exc:
        return f"error: {type(exc).__name__}: {exc}"


async def recon(session):
    """Deterministic inventory of the task container before the model plans.

    Lists the workdir and, when the task serves MCP servers, lists each
    server's tools. Returns text the model gets with the task itself.
    """
    parts = []
    try:
        listing = await session.exec(
            "ls -la; echo ---; find . -maxdepth 2 -type f | head -100"
        )
        parts.append("Workdir listing:\n" + clip(listing["output"]))
    except taskbridge.TaskError as exc:
        parts.append(f"Workdir listing failed: {exc}")
    for server in session.mcp_servers:
        try:
            mcp = taskbridge.MCPClient(session, str(server["url"]))
            await mcp.initialize()
            tools = await mcp.list_tools()
            names = ", ".join(t["name"] for t in tools[:50])
            parts.append(
                f"MCP server '{server.get('name')}' tools ({len(tools)}): {names}"
            )
        except (taskbridge.TaskError, taskbridge.MCPError) as exc:
            parts.append(
                f"MCP server '{server.get('name')}' could not be listed: {exc}"
            )
    return "\n\n".join(parts)


async def ask_model(session, messages, tools, wrap_up):
    """One model call with retry/backoff; returns the reply message.

    The call may run until WRAP_UP_SEC before the task deadline (or
    indefinitely when the task has no time limit or wrap-up has started).
    """
    waits = iter(RETRY_WAITS)
    while True:
        left = session.time_left()
        timeout = None
        if not wrap_up and left is not None:
            timeout = max(1.0, left - WRAP_UP_SEC)
        try:
            reply = await asyncio.wait_for(
                client.chat.completions.create(
                    model=MODEL,
                    messages=marked(messages),
                    tools=tools,
                    tool_choice="none" if wrap_up else "auto",
                    reasoning_effort=EFFORT,
                    max_completion_tokens=MAX_OUTPUT_TOKENS,
                ),
                timeout,
            )
            break
        except asyncio.TimeoutError:
            raise
        except openai.APIError as exc:
            status = getattr(exc, "status_code", None)
            if status == 400 and CONTEXT_FULL.search(str(exc)):
                if not await shorten(session, messages):
                    raise
                continue
            wait = next(waits, None)
            if wait is None or not (
                status is None or status in (408, 409, 429) or status >= 500
            ):
                raise
            left = session.time_left()
            if left is not None:
                wait = min(wait, max(0.0, left - WRAP_UP_SEC))
            await session.log(
                f"model call failed ({str(exc)[:200]}); again in {wait:.0f} s"
            )
            await asyncio.sleep(wait)
    if reply.usage:
        details = getattr(reply.usage, "prompt_tokens_details", None)
        await session.usage(
            MODEL,
            reply.usage.prompt_tokens,
            reply.usage.completion_tokens,
            getattr(details, "cached_tokens", 0) or 0,
        )
    return reply.choices[0].message


async def shorten(session, messages):
    """Truncate the older half of long tool results to CUT_KEEP characters."""
    long = [
        n
        for n, m in enumerate(messages)
        if m["role"] == "tool" and len(m["content"]) > 2 * CUT_KEEP
    ]
    if not long:
        return False
    cut = long[: max(1, len(long) // 2)]
    for n in cut:
        messages[n]["content"] = (
            messages[n]["content"][:CUT_KEEP]
            + "\n[... cut to save context; run the tool again if needed]"
        )
    await session.log("context full: cut %d old tool results" % len(cut))
    return True


async def model_turn(session, messages, tools, wrap_up):
    """Run model turns until it answers without a tool call; return its text.

    `messages` is extended in place. Returns (text, turns_used).
    """
    left = session.time_left()
    nudges, head, turns = 0, "", 0
    while True:
        left = session.time_left()
        wrap = left is not None and left < WRAP_UP_SEC
        if wrap and messages[-1:] != [WRAP_UP]:
            messages.append(dict(WRAP_UP))
        try:
            reply = await ask_model(session, messages, tools, wrap)
        except asyncio.TimeoutError:
            continue
        message = reply
        cut = getattr(reply, "finish_reason", None) == "length"
        text = head + (message.content or "")
        if text:
            session.final_message = text
        turn = message.model_dump(exclude_none=True)
        if wrap or not message.tool_calls:
            if wrap or (message.content and not cut) or nudges == MAX_NUDGES:
                return session.final_message, turns
            nudges, head = nudges + 1, text
            if message.content:
                messages.append(turn)
            messages.append({
                "role": "user",
                "content": (
                    "Your reply was cut off; continue where it stopped."
                    if cut
                    else "Continue the task, and finish with your summary."
                ),
            })
            continue
        nudges, head = 0, ""
        turns += 1
        messages.append(turn)
        for call in turn["tool_calls"]:
            await session.log(
                f"{call['function']['name']} "
                f"{call['function']['arguments'][:200]}"
            )
            content = await run_tool(session, call["function"])
            messages.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": content,
            })
        if turns >= MAX_TOOL_TURNS:
            messages.append({
                "role": "user",
                "content": (
                    "You have used the maximum number of tool turns. Stop "
                    "working and reply with your summary of what is written."
                ),
            })
            continue
        if left is not None:
            messages[-1]["content"] += (
                f"\n[{int(session.time_left() // 60)} minutes left]"
            )


async def verify_deliverables(session, instruction, claimed):
    """Verification pass: check files exist, then a model re-check round.

    Returns the verification verdict text ("READY: ..." or "FIX: ...").
    """
    # 1. The harness itself checks existence of every claimed deliverable.
    checks = []
    for path in claimed:
        try:
            result = await session.exec(f"ls -l -- {path!r} 2>&1 | head -5")
            checks.append(f"{path}: {result['output'].strip()[:300]}")
        except taskbridge.TaskError as exc:
            checks.append(f"{path}: check failed: {exc}")
    await session.log("verify: existence checks done")
    # 2. The model re-opens each deliverable and re-runs key numbers.
    messages = [
        {"role": "system", "content": VERIFY_SYSTEM},
        {
            "role": "user",
            "content": VERIFY_PROMPT.format(
                instruction=instruction,
                deliverables="\n".join(
                    [f"- {c}" for c in claimed] + ["", "Existence checks:"] + checks
                ),
            ),
        },
    ]
    text, _ = await model_turn(session, messages, TOOLS, wrap_up=False)
    return text or "(no verification verdict)"


async def solve(session):
    """Plan -> work -> verify -> deliver for one task."""
    await session.log(f"lucidvine-ple harness starting (model {MODEL})")
    inventory = await recon(session)
    messages = [
        {"role": "system", "content": SYSTEM.format(workdir=session.workdir)},
        {
            "role": "user",
            "content": (
                session.instruction
                + "\n\n---\nTask container inventory (checked by the harness):\n"
                + inventory
                + "\n\nPlan first in one short message (deliverables, "
                "calculations, checks), then do the work. Write each "
                "deliverable where the task asks, then re-open it to check."
            ),
        },
    ]
    summary, _ = await model_turn(session, messages, TOOLS, wrap_up=False)
    if not summary:
        summary = "(no summary from the work phase)"
    # Verification: which files did the work claim as deliverables?
    claimed = re.findall(
        r"(?:^|\s)(/(?:app|filesystem)/\S+)", summary
    )
    seen = []
    for path in claimed:
        path = path.rstrip(".,);:]")
        if path not in seen:
            seen.append(path)
    if not seen:
        # Nothing claimed: verify against the workdir instead.
        seen = [session.workdir.rstrip("/") + "/output"]
    verdict = ""
    for round_no in range(MAX_VERIFY_ROUNDS + 1):
        verdict = await verify_deliverables(session, session.instruction, seen)
        if verdict.strip().upper().startswith("READY"):
            break
        await session.log(f"verify round {round_no}: issues found, repairing")
        if round_no == MAX_VERIFY_ROUNDS:
            break
        # One more work round to fix what verification found.
        messages.append({
            "role": "user",
            "content": (
                "Verification found problems:\n" + verdict
                + "\nFix them with your tools, then reply with your updated "
                "summary."
            ),
        })
        summary, _ = await model_turn(session, messages, TOOLS, wrap_up=False)
        claimed = re.findall(r"(?:^|\s)(/(?:app|filesystem)/\S+)", summary or "")
        seen = []
        for path in claimed:
            path = path.rstrip(".,);:]")
            if path not in seen:
                seen.append(path)
        if not seen:
            seen = [session.workdir.rstrip("/") + "/output"]
    final = (
        f"{summary}\n\nVerification: {verdict[:2000]}"
        if verdict
        else summary
    )
    session.final_message = final
    return final


if __name__ == "__main__":
    taskbridge.run(solve)
