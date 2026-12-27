# DurableFlow

A vendor-neutral execution journal and deterministic replay harness for tool-using AI agents.

DurableFlow records every model call, tool call and state change of an agent run in an append-only log (SQLite or PostgreSQL). You can then fork the run at any step, change the prompt or model, and finish it offline: tools answer from the recording and are never called.

It needs no agent framework. An agent is a plain Python function.

## Quick start (Windows PowerShell)

Needs Git and Python 3.11 or newer.

```powershell
git clone https://github.com/Soum-Code/durableflow.git DurableFlow
Set-Location DurableFlow
powershell -ExecutionPolicy Bypass -File .\scripts\quickstart.ps1
```

The script installs into `.venv`, runs the example agent, forks it at every step offline, and runs the regression gate. It needs no API key; only `pip install` uses the network.

## Writing an agent

```python
from pydantic import BaseModel
from durableflow import Agent, ModelConfig, ModelResponse, Tool, open_store, replay, start

class City(BaseModel):
    name: str

class Weather(BaseModel):
    celsius: int

def run(ctx, question):
    reply = ctx.call_model([{"role": "user", "content": question}])
    if reply.tool_calls:
        call = reply.tool_calls[0]
        return ctx.call_tool(call.name, call.arguments)
    return reply.text

agent = Agent("weather", run, (Tool("weather", "Current weather.", City, Weather, fetch_weather),))
config = ModelConfig(model="my-model", system_prompt="Use the weather tool.")

with open_store("durableflow.db") as store:
    live = start(store, agent, my_model, config, "Is it warm in Pune?")
    replay(store, agent, my_model, live.run_id, from_step=1, config=other_config)
```

`my_model` is any function from `ModelRequest` to `ModelResponse`, so wrapping a provider SDK is up to you. Put provider content that must be echoed back, such as signed thinking blocks, in `ModelResponse.raw`. [examples/support_agent.py](examples/support_agent.py) is a complete, runnable agent.

Three rules for agent functions:

- **Be deterministic apart from `ctx`.** Clocks, random values and lookups belong in a tool, so their results are recorded.
- **Be synchronous.** Steps are numbered in order; do not call `ctx` from several threads.
- **Catch `StepFailedError`** to handle a failed tool. It is raised identically during replay.

## How it works

Resuming runs the agent function again from the top. Each step is checked against the journal and answered from it; the first unrecorded step is where real execution continues.

1. **Append-only.** Database triggers reject updates, deletes and gaps in the sequence.
2. **Write-ahead.** A call is committed before it runs, and its outcome before the agent sees it.
3. **Forks copy a prefix.** A fork at step N keeps steps 0 to N-1 with identical hashes. The parent never changes.
4. **A mismatch is an error.** If the agent does something its journal does not show, resuming stops. It does not finish the run, so corrected code can still resume it.
5. **New prompts start at the fork.** They cannot rewrite recorded steps.
6. **Live or offline is permanent.** It is stored in the journal, so an interrupted offline fork can never resume into real tool calls.
7. **No silent repeats.** If a process dies inside a tool, resuming refuses to call that tool again unless it is marked `idempotent`. Check the external system, then fork at that step.

Offline, the nth identical call (same tool, same arguments) gets the nth recorded response, searching the parent run and then older ancestors. A call that was never recorded ends the replay; no response is invented. Non-loopback network traffic is blocked for the whole process, including on connections that were already open.

The hash chain detects corruption and hand-edited files. It is not protection against someone who can rewrite the database.

## Regression gate

A golden run is a finished run exported to JSON and committed. The gate replays each one offline against your current code and prompt.

```powershell
.\.venv\Scripts\durableflow.exe export <run-id> --out regression\golden\my_case.json
```

```powershell
.\.venv\Scripts\durableflow.exe regress --agent examples.support_agent:AGENT --config examples.support_agent:CONFIG --model examples.support_agent:policy_model --golden regression\golden --report regression-report.json
```

| Exit code | Meaning |
|---|---|
| 0 | Same tool calls, contracts and output |
| 1 | `tool_selection_drift`, `schema_mismatch`, `output_regression`, `replay_divergence` or `live_call_blocked` |
| 2 | Could not run: bad arguments, no golden runs, or a damaged golden file |
| 3 | `stale_recording`: the request changed, so the recorded completions no longer apply |

**What the gate can tell you about a prompt.** With `--model`, a deterministic model reads the new prompt and its behaviour is compared. Without it, completions come from the recording. A recording cannot say how a real LLM would answer a new prompt, so any prompt edit gives exit code 3 until you run the agent live and export a new golden run. The quick start uses `policy_model`, a small rule-based stand-in for an LLM; the next section uses a real one.

Schema changes always fail until re-recorded, including harmless ones. Golden files contain full prompts, tool inputs and responses, so review them for secrets before committing.

## With a real LLM

[examples/local_llm.py](examples/local_llm.py) runs the same agent on any OpenAI-compatible server on your machine. A local model can judge a new prompt while the replay stays offline.

```powershell
.\.venv\Scripts\python.exe -m examples.local_llm
```

It expects LM Studio's default address and `qwen3.5-4b`; set `LOCAL_LLM_URL` and `LOCAL_LLM_MODEL` to change them. One trial with Qwen3.5-4B (Q4_K_M, temperature 0), two tickets, one run per prompt:

| Replay | Refundable order | Non-refundable order |
|---|---|---|
| Recorded completions, from every step | Same answer | Same answer |
| LLM, same prompt | No findings | No findings |
| LLM, harmlessly reworded prompt | No findings | `output_regression`: same tools, answer phrased differently |
| LLM, weakened prompt | Caught: skipped the order lookup | Caught: tried to refund it |

This is far too small to say how reliable the model is. It did show two things to plan for:

- **Prose answers cause false alarms.** Outputs are compared exactly. Have the agent return structured data, such as the refund id and amount, instead of the model's wording.
- **A golden run records behaviour, not correctness.** In the live run the model refunded the $99 the customer claimed, not the $42 on the order it had just looked up. Check a run before you export it.

## Other commands

Run these with `.\.venv\Scripts\` in front, or activate `.venv` first.

| Command | Purpose |
|---|---|
| `durableflow runs` | List runs and their parents |
| `durableflow show <run-id>` | Verify and print a journal |
| `durableflow replay <run-id> --agent module:AGENT --from-step 3` | Fork and finish offline |

These take `--store`, a SQLite path (default `durableflow.db`) or a `postgresql://` URL. Set `PGPASSWORD` rather than putting a password on the command line.

## PostgreSQL and tests

```powershell
docker compose up -d --wait
```

```powershell
$env:DURABLEFLOW_TEST_POSTGRES = 'postgresql://durableflow:durableflow@127.0.0.1:5433/durableflow'
```

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Without the variable, PostgreSQL tests are skipped. Tests cannot reach external hosts. Use `127.0.0.1`, not `localhost`: Windows tries IPv6 first and each connection waits.

## Latency

Milliseconds, measured on a Windows 11 laptop with a Ryzen 7 8840HS. PostgreSQL 16 ran in Docker Desktop on the same machine. Every commit is flushed to disk (`synchronous=FULL`, `synchronous_commit=on`).

| Operation | SQLite p50 / p95 / p99 | PostgreSQL p50 / p95 / p99 |
|---|---|---|
| Write one step (two commits) | 7.84 / 13.00 / 39.49 | 11.22 / 30.48 / 104.70 |
| Resume, 10 steps recorded | 1.26 / 2.24 / 2.73 | 6.16 / 8.44 / 9.92 |
| Resume, 100 steps recorded | 5.94 / 9.35 / 11.77 | 13.10 / 20.71 / 27.95 |
| Resume, 1000 steps recorded | 60.76 / 98.26 / 109.10 | 92.65 / 146.42 / 169.36 |

Steps were tool calls with a 256-byte payload. Source: [benchmarks/results/latency.json](benchmarks/results/latency.json). To reproduce (about three minutes; your numbers will differ):

```powershell
.\.venv\Scripts\python.exe benchmarks\latency.py --postgres postgresql://durableflow:durableflow@127.0.0.1:5433/durableflow
```

## Limits

- **Exact matching.** A reworded argument counts as a new call and ends an offline replay.
- **Recorded responses are not a simulation.** If a new prompt skips a transfer, a later balance check still returns the balance from after the transfer.
- **The network block is a backstop.** It does not cover subprocesses, libraries with their own C sockets (gRPC, uvloop) or a proxy on loopback. Registered tools are never called either way.
- **One prompt per golden run.** A run that switched prompt, model or tools partway cannot be exported. To replay one from before the switch, pass a model; its recorded completions only fit from the switch onward.
- **Broken Unicode.** A lone surrogate can be recorded in a tool's response, but is rejected as a tool argument.
- **Storage.** Each model step stores its full message list, so long conversations grow quadratically.

## Telemetry

DurableFlow emits OpenTelemetry spans `durableflow.run` and `durableflow.step` (executed steps only). They carry ids, step numbers and tool names, never prompts or payloads. Configure an SDK and exporter to collect them; during offline replay the exporter must use loopback.

## License

[MIT](LICENSE)
