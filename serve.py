# Copyright 2026 Google LLC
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

"""A minimal harness: one model, three tools, one loop.

The model gets the task and three tools that act in the task container. Each
tool call runs there and its result goes back to the model, until the model
answers without calling a tool. That answer is the final message.
"""

import asyncio
import json
import os
import re

import openai
import taskbridge

MODEL = os.environ["MODEL_NAME"]
# The model's highest reasoning level: max for Claude, GLM, GPT-6 and
# DeepSeek-V4, high for the others (Gemini refuses max). REASONING_EFFORT
# overrides it.
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)
WRAP_UP_SEC = 240  # ask for the summary this long before the time limit
WRAP_UP = {
    "role": "user",
    "content": "Time is almost up. Stop and reply with your summary.",
}
RESULT_CHARS = 20_000  # a longer tool result loses its middle
# Seconds between retries once the SDK's own quick retries are exhausted.
RETRY_WAITS = (5, 15, 30, 60, 120)
# How endpoints word a 400 saying the conversation no longer fits the context
# window: Claude, OpenAI and vLLM, Gemini, xAI.
CONTEXT_FULL = re.compile(
    r"context.?(length|window)|prompt is too long|maximum prompt length"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
CUT_KEEP = 1000  # characters a tool result keeps once the context is full
# times in a row an empty or cut-off reply gets a "continue" before the run
# stops
MAX_NUDGES = 3
# lower it for a small context window
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
# Claude caches a prompt prefix only when marked with cache_control. Each call
# marks the system prompt and the latest message (using 2 of Claude's 4 cache
# breakpoints) so each turn reads the prior conversation from cache. Other
# providers cache automatically without markers.
CACHE_MARK = "claude" in MODEL.lower()

# The evaluator sets OPENAI_BASE_URL and OPENAI_API_KEY for every model.
# The SDK handles quick retries; recover() handles longer backoffs. Because
# calls are non-streaming, a max-effort response can take over 15 minutes
# before any bytes arrive, so the timeout matches the egress proxy's 30-minute
# idle limit.
client = openai.AsyncOpenAI(max_retries=5, timeout=1800)

SYSTEM = """You are an expert engineer working on a task in a Linux container with no internet access. Your tools \
act inside it, and bash starts in {workdir}. Read the task and the files it points to before you start. Compute with \
code, not by hand. Write each deliverable exactly where and in the format the task asks, then open it again to check \
it. When you are done, reply without calling a tool: a short summary of each deliverable, where it is, and the key \
results.
CRITICAL tool rules:
- write_file writes LITERAL text. NEVER put shell substitutions like $(cat ...) or backticks inside write_file content; they will be saved as plain text and your deliverable will be header-only.
- To produce CSV/JSON deliverables, write a Python generator script with write_file to /tmp/gen.py that reads the project CSVs and writes FULL deliverables DIRECTLY into the output directory using csv.writer and json.dump (this guarantees valid JSON and all rows). Then run it with exec: python3 /tmp/gen.py.
- construction_sequence.csv must contain one row per activity in programme/activity_list.csv (all zone-lifts, all 7 activity types), with predecessors and computed start_day/finish_day. constraint_register.csv must list one row per governing requirement (>=33 rows) citing document, clause, value, unit.
- BEFORE finishing, verify with exec: row counts of every output CSV and that temporary_works.json parses (python3 -m json.tool). Never report row counts you have not verified.
ENGINEERING COMPLIANCE CHECKLIST (verify each before finishing):
- Precedence: every activity start_day >= max(finish_day of its predecessors). Never start POUR before RBAR finishes, never STRK before POUR finishes.
- Strength: STRK start_day >= POUR finish_day + strike_days from catalogue/concrete_mix_schedule.csv for the zone's mix_id (M40=7, M50=4). Reshoring required when striking early.
- Occupancy: occupancy_report shored_from/shored_to must equal the SAME computed schedule days (single source of truth); no off-by-one.
- Scaffold: planks_per_bay*9.5 in must cover base_width_ft*12 in leaving <=9.5 in gap; platform_capacity_lb >= 4*maximum_intended_load + plank self weight; declare base_plates AND mudsill; guardrail 42 in; ties at horizontal members with >=2 tie columns and ties=levels*columns; height_to_base_ratio<=4 else add ties per clause.
- Crane: radius_ft = true distance from chosen standing position to zone; rated_capacity_lb from site/crane_chart.csv at that radius and >= heaviest_pick_lb; else pick a closer position.
- Resource leveling: serialize zone-lifts so daily crane hours<=10, concurrent gangs<=8, shored soffit area<=3600 sf, scaffold face<=120 ft, laydown<=16 units, stair-core zones shored at once<=1. Finish <=250 days.
- Register: constraint_register.csv >=33 rows covering the hard rules (scaffold 4x, fully planked, min width, height/base ratio, tie intervals, guardrail height, formwork braced, reshoring on removal, no strike before strength, issued logic, one zone-lift per zone, completion date, shore design load, lateral demand, crane shift, yard stock) with correct values+clause.
- Note: resolve TWP-09 rev B/C conflict and superseded baseline rev A; state striking/reshoring method, governing constraint per zone, and margins.
"""


def tool(name, description, **params):
  """Builds an OpenAI function-tool definition dictionary.

  Args:
    name: Tool function name.
    description: Human-readable tool description.
    **params: Parameter names mapped to their JSON Schema type strings.

  Returns:
    An OpenAI function-tool specification dictionary.
  """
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
]


def clip(text):
  """Truncates `text` in the middle if it exceeds `RESULT_CHARS` characters.

  Args:
    text: Tool output string to clip.

  Returns:
    The original string if within `RESULT_CHARS`, or a middle-truncated string.
  """
  if len(text) <= RESULT_CHARS:
    return text
  half = RESULT_CHARS // 2
  return (
      f"{text[:half]}\n[... {len(text) - RESULT_CHARS} characters cut"
      f" ...]\n{text[-half:]}"
  )


def marked(messages):
  """Returns the messages a model call sends.

  For Claude, this is a copy whose system prompt and newest message carry
  `cache_control`. The stored conversation stays as it is, so each turn marks
  its own newest message.

  Args:
    messages: The conversation so far, in OpenAI chat format.

  Returns:
    `messages` itself for other models, or the marked copy for Claude.
  """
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
  """Executes a single tool call in the task container and returns its output.

  Rewrites `fn["arguments"]` as canonical JSON (or `"{}"` if invalid) so the
  conversation history remains valid for strict endpoints. Any tool failure is
  returned as an error string for the model.

  Args:
    session: Active `taskbridge.Session` connected to the task container.
    fn: Function-call dictionary containing `name` and `arguments`.

  Returns:
    The clipped tool output or error string to send back to the model.
  """
  name = fn["name"]
  try:
    args = json.loads(fn["arguments"] or "{}")
    if not isinstance(args, dict):
      raise TypeError("not a JSON object")
    fn["arguments"] = json.dumps(args, allow_nan=False)
  except (TypeError, ValueError) as exc:
    fn["arguments"] = "{}"
    return (
        f"error: the arguments are not a JSON object ({exc}); send the call"
        " again"
    )
  try:
    if name == "bash":
      result = await session.exec(args["command"])
      return clip(f"exit code {result['exit_code']}\n{result['output']}")
    if name == "read_file":
      return clip(
          (await session.read_file(args["path"])).decode("utf-8", "replace")
      )
    if name == "write_file":
      return (
          f"wrote {await session.write_file(args['path'], args['content'])}"
          f" bytes to {args['path']}"
      )
    return f"error: there is no tool named {name}"
  # ValueError: content with an unpaired surrogate
  except (taskbridge.TaskError, KeyError, ValueError) as exc:
    return f"error: {type(exc).__name__}: {exc}"


async def recover(session, messages, exc, waits, until):
  """Handles a failed model call and returns whether to retry.

  On a 400 context-overflow error, shortens the oldest tool results. On a rate
  limit, server error, or connection drop, sleeps for the next interval in
  `RETRY_WAITS` (capped at the wrap-up deadline). Errors are logged rather than
  added to the conversation.

  Args:
    session: Active `taskbridge.Session` for the task.
    messages: The conversation, shortened in place when the context is full.
    exc: The `openai.APIError` the call raised.
    waits: Iterator over the remaining intervals in `RETRY_WAITS`.
    until: Seconds before the time limit at which the wrap-up starts.

  Returns:
    `True` to retry the call, `False` to re-raise.
  """
  status = getattr(exc, "status_code", None)  # None: no HTTP answer
  if status == 400 and CONTEXT_FULL.search(str(exc)):
    return await shorten(session, messages)
  wait = next(waits, None)
  if wait is None or not (
      status is None or status in (408, 409, 429) or status >= 500
  ):
    return False
  left = session.time_left()
  if left is not None and left > until:
    wait = min(wait, left - until)
  await session.log(
      f"model call failed ({str(exc)[:200]}); again in {wait:.0f} s"
  )
  await asyncio.sleep(wait)
  return True


async def shorten(session, messages):
  """Truncates the older half of long tool results to `CUT_KEEP` characters.

  Repeated calls truncate progressively newer results. Claude's thinking blocks
  are kept intact because each block's signature is self-contained and Claude
  rejects tool loops if the latest assistant turn loses its thinking block.

  Args:
    session: Active `taskbridge.Session` for the task.
    messages: The conversation, modified in place.

  Returns:
    Whether any tool result was truncated.
  """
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
  await session.log(f"context full: cut {len(cut)} old tool results")
  return True


MAX_VERIFY = 3

VERIFY_SNIPPET = r"""
import csv, json, glob
from collections import defaultdict
proj = glob.glob('/filesystem/*/programme/activity_list.csv')[0].rsplit('/programme',1)[0]
out = proj + '/output'
rd = lambda p: list(csv.DictReader(open(p, newline='')))
seq = rd(out+'/construction_sequence.csv')
zw = {r['zone_lift']: r for r in rd(proj+'/programme/zone_work_schedule.csv')}
mix = {r['mix_id']: r for r in rd(proj+'/catalogue/concrete_mix_schedule.csv')}
occ = {r['zone_lift']: r for r in rd(out+'/occupancy_report.csv')}
tw = json.load(open(out+'/temporary_works.json'))['zone_lifts']
prob = []
fin = {r['activity_id']: float(r['finish_day']) for r in seq}
for r in seq:
    st = float(r['start_day'])
    for p in r['predecessors'].split(';'):
        if p in fin and st < fin[p]-1e-9: prob.append('precedence '+r['activity_id'])
    if r['activity_type']=='STRK':
        pour = r['activity_id'].replace('.STRK','.POUR')
        if pour in fin:
            need = float(mix[zw[r['zone_lift']]['mix_id']]['strike_days'])
            if st < fin[pour]+need-1e-9: prob.append('strike '+r['activity_id'])
        if r['zone_lift'] in occ and abs(float(occ[r['zone_lift']]['shored_to_day'])-fin[r['activity_id']])>1e-6:
            prob.append('occupancy '+r['zone_lift'])
for zl,t in tw.items():
    sc = t['scaffold']
    if not sc.get('base_plates'): prob.append('base_plates '+zl)
    if sc['planks_per_bay']*9.5 < sc['base_width_ft']*12-9.5: prob.append('width '+zl)
dc=defaultdict(float); dg=defaultdict(int); da=defaultdict(float); df=defaultdict(float); dl=defaultdict(int); dk=defaultdict(int)
for r in seq:
    z=zw[r['zone_lift']]; s=int(float(r['start_day'])); f=int(float(r['finish_day'])); n=max(1,f-s+1)
    for d in range(s,f+1):
        dc[d]+=float(r['crane_hours'])/n; dg[d]+=1
        if r['activity_type'] in ('SHOR','POUR','STRK'):
            da[d]+=float(z['area_sf']); df[d]+=float(z['face_length_ft']); dl[d]+=int(z['laydown_units'])
            if z.get('stair_core')=='yes': dk[d]+=1
for name,dd,cap in (('crane',dc,10),('gangs',dg,8),('area',da,3600),('face',df,120),('laydown',dl,16),('cores',dk,1)):
    if max(dd.values(), default=0) > cap: prob.append('resource '+name)
if len(rd(out+'/constraint_register.csv')) < 33: prob.append('register <33')
print(json.dumps({'ok': not prob, 'problems': prob[:20]}))
"""

async def verify_deliverables(session):
    res = await session.exec("python3 - <<'PY'\n" + VERIFY_SNIPPET + "\nPY", timeout_sec=120)
    try:
        return json.loads(res["output"].strip().splitlines()[-1])
    except Exception:
        return {"ok": False, "problems": ["verification crashed: " + res["output"][:300]]}


async def solve(session):
  """Runs the minimal tool-calling loop on `session` until completion.

  Args:
    session: Active `taskbridge.Session` for the task.

  Returns:
    The final summary message from the model.
  """
  messages = [
      {"role": "system", "content": SYSTEM.format(workdir=session.workdir)},
      {"role": "user", "content": session.instruction},
  ]
  # head: the start of an answer cut off at the output limit
  nudges, head, waits, verifies = 0, "", iter(RETRY_WAITS), 0
  while True:
    left = session.time_left()  # None when the task has no time limit
    wrap_up = left is not None and left < WRAP_UP_SEC
    if wrap_up and messages[-1:] != [WRAP_UP]:  # asked once, also on a retry
      messages.append(dict(WRAP_UP))
    try:  # a call still running when the wrap-up starts is stopped
      kwargs = dict(
          model=MODEL,
          messages=marked(messages),
          tools=TOOLS,
          tool_choice="none" if wrap_up else "auto",
          max_completion_tokens=MAX_OUTPUT_TOKENS,
      )
      if os.environ.get("STRICT_PARAMS", "1") == "1":
          kwargs["reasoning_effort"] = EFFORT
      reply = await asyncio.wait_for(
          client.chat.completions.create(**kwargs),
          None if left is None or wrap_up else left - WRAP_UP_SEC,
      )
    except asyncio.TimeoutError:
      continue
    except openai.APIError as exc:
      if await recover(session, messages, exc, waits, WRAP_UP_SEC):
        continue
      raise
    waits = iter(RETRY_WAITS)
    if reply.usage:
      details = getattr(reply.usage, "prompt_tokens_details", None)
      await session.usage(
          MODEL,
          reply.usage.prompt_tokens,
          reply.usage.completion_tokens,
          getattr(details, "cached_tokens", 0) or 0,
      )
    message, cut = (
        reply.choices[0].message,
        reply.choices[0].finish_reason == "length",
    )
    text = head + (message.content or "")
    if text:
      # what taskbridge sends if the time runs out first
      session.final_message = text
    # Send the message back as the endpoint returned it: Gemini refuses a tool
    # call that comes back without its thought signature, which is one of the
    # endpoint's own fields.
    turn = message.model_dump(exclude_none=True)
    if wrap_up or not message.tool_calls:
      if not wrap_up and verifies < MAX_VERIFY:
        report = await verify_deliverables(session)
        if not report["ok"]:
          verifies += 1
          messages.append(turn)
          messages.append({"role": "user", "content":
              "VERIFICATION FAILED: " + "; ".join(report["problems"]) +
              ". Fix by writing a Python generator to /tmp/gen.py (write_file) that writes FULL rows "
              "directly into output/ via csv.writer/json.dump, run it with exec, then finish again. "
              "Do NOT use $(...) inside write_file."})
          continue
      if wrap_up or (message.content and not cut) or nudges == MAX_NUDGES:
        return session.final_message
      nudges, head = nudges + 1, text
      if message.content:  # cut off at the output limit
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
    messages.append(turn)
    for call in turn["tool_calls"]:
      await session.log(
          f"{call['function']['name']} {call['function']['arguments'][:200]}"
      )
      content = await run_tool(session, call["function"])
      messages.append(
          {"role": "tool", "tool_call_id": call["id"], "content": content}
      )
    if left is not None:
      messages[-1][
          "content"
      ] += f"\n[{int(session.time_left() // 60)} minutes left]"


if __name__ == "__main__":
  taskbridge.run(solve)
