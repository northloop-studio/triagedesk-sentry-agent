# TriageDesk: tracing a support triage agent with Sentry

TriageDesk is a small, standalone demo agent that triages a batch of six
support tickets. For each ticket it classifies the issue, looks up the
sender's account, searches a knowledge base, and drafts a reply.

The model is a deterministic local simulation, so the demo runs with no API
key and no cost. The tool calls, the latency (really slept and measured) and
the token accounting (estimated from the actual prompt text at roughly four
characters per token) are real.

The agent ships in two modes that run the exact same batch:

- `v1` is the first version. It has no caching, and it feeds the full
  knowledge base article into every draft prompt.
- `v2` is the version the traces pointed at. Account lookups and knowledge
  base searches are cached, and only the relevant excerpt of an article is
  fed into the draft prompt.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python agent.py --mode v1
python agent.py --mode v2
python agent.py --mode both   # both modes plus a comparison table
```

Each run writes a local span log to `runs/run-v1.json` or
`runs/run-v2.json`, with the same spans and timings that go to Sentry.

## Send the traces to Sentry

The DSN is read from the environment. It is never hard-coded.

```bash
export SENTRY_DSN="https://<your key>@<your org>.ingest.sentry.io/<project>"
python agent.py --mode v1
python agent.py --mode v2
```

With a DSN set, each run appears in Sentry under Explore, then Agents, as a
conversation named `triagedesk-v1` or `triagedesk-v2`, so the two runs can
be compared side by side. With no DSN set, the agent still runs end to end
and records its spans locally. Sentry is simply disabled in that case.

## What the runs showed locally

Measured on 24 December 2026 with no DSN set (full logs in `runs/` and
`run-output.txt`):

|                        | v1    | v2    |
| ---------------------- | ----- | ----- |
| Wall time              | 2.59s | 1.93s |
| Model calls            | 12    | 12    |
| Real tool calls        | 12    | 6     |
| Cache hits             | 0     | 6     |
| Input tokens           | 2,624 | 1,272 |
| Output tokens          | 334   | 334   |
| Total tokens           | 2,958 | 1,606 |
| KB chars fed per draft | 1,182 to 1,289 | 320 |

Same tickets, same answers, same model calls. Half the tool calls, about
46 percent fewer tokens, and about 25 percent less wall time.
