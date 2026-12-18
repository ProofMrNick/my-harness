import json
import os
from openai import AsyncOpenAI


MODEL = os.environ.get("MODEL_NAME", "gpt-oss-120b")
MAX_OUT = int(os.environ.get("MAX_OUTPUT_TOKENS", "16000"))
COMPACT_AT = int(os.environ.get("COMPACT_AT_TOKENS", "90000"))

client = AsyncOpenAI()

SYSTEM = (
    "Ты инженерный агент PLE. Действуй только инструментами exec/read_file/write_file. "
    "Отвечай РОВНО одним JSON-объектом без Markdown:\n"
    '  {"tool": "exec", "args": {"command": "..."}}\n'
    '  {"tool": "read_file", "args": {"path": "..."}}\n'
    '  {"tool": "write_file", "args": {"path": "...", "content": "..."}}\n'
    '  {"done": "краткое описание сделанного"}\n'
    "Все артефакты пиши по путям из задания. Перед done перечитай артефакты и проверь формат."
)


def estimate_tokens(messages: list[dict]) -> int:
    return sum(len(m["content"]) for m in messages) // 4


async def compact_context(messages: list[dict]) -> list[dict]:
    if estimate_tokens(messages) <= COMPACT_AT:
        return messages
    old = messages[2:-4]
    keep = messages[:2] + messages[-4:]
    r = await client.chat.completions.create(
        model=MODEL,
        max_tokens=1024,
        messages=[
            {"role": "user", "content":
             "Сожми историю работы агента в сводку: цель, сделанное, ошибки, следующий шаг.\n"
             + json.dumps(old, ensure_ascii=False)}
        ],
    )
    summary = r.choices[0].message.content or ""
    return keep[:2] + [{"role": "user", "content": "Сводка прежних шагов:\n" + summary}] + keep[2:]


async def execute_tool(session, action: dict) -> dict:
    tool = action.get("tool")
    args = action.get("args", {})
    try:
        if tool == "exec":
            result = await session.exec(args["command"], args.get("timeout_sec", 120))
            return {
                "tool": tool, "args": args, "is_error": False,
                "exit_code": result.get("exit_code"),
                "output": result.get("output", "")[:2000],
                "truncated": result.get("truncated", False),
            }
        elif tool == "read_file":
            data = await session.read_file(args["path"])
            return {
                "tool": tool, "args": args, "is_error": False,
                "content": data.decode("utf-8", "replace")[:2000],
            }
        elif tool == "write_file":
            size = await session.write_file(args["path"], args.get("content", ""))
            return {
                "tool": tool, "args": args, "is_error": False, "size": size,
            }
        else:
            return {"tool": tool, "args": args, "is_error": True, "error": f"unknown tool: {tool}"}
    except Exception as e:
        return {"tool": tool, "args": args, "is_error": True, "error": str(e)[:500]}


async def solve(session) -> str:  # MAIN LOOP
    instruction = session.instruction
    workdir = session.workdir
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Рабочая папка: {workdir}\n\nЗадание:\n{instruction}"},
    ]

    for step in range(1, 201):  # step limit
        messages = await compact_context(messages)

        r = await client.chat.completions.create(
            model=MODEL, max_tokens=MAX_OUT, messages=messages,
        )
        reply = r.choices[0].message.content or ""
        messages.append({"role": "assistant", "content": reply})

        try:
            action = json.loads(reply)
        except json.JSONDecodeError:
            messages.append({"role": "user", "content": "ERROR: нужен один JSON-объект"})
            continue

        if not isinstance(action, dict):
            messages.append({"role": "user", "content": "ERROR: ожидался JSON-объект"})
            continue

        if "done" in action:
            return action["done"] if isinstance(action["done"], str) else str(action["done"])

        if "tool" not in action or "args" not in action:
            messages.append({"role": "user", "content": "ERROR: нужны tool и args"})
            continue

        observation = await execute_tool(session, action)
        messages.append({
            "role": "user",
            "content": json.dumps({"observation": observation}, ensure_ascii=False),
        })

    return "step limit reached"

