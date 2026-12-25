#!/usr/bin/env python3
"""
TriageDesk: a small support ticket triage agent, instrumented with Sentry
Agent Tracing.

The agent works through a batch of support tickets. For each ticket it:

  1. classifies the ticket          (model call, gen_ai.chat)
  2. looks up the sender's account  (tool call,  gen_ai.execute_tool)
  3. searches the knowledge base    (tool call,  gen_ai.execute_tool)
  4. drafts a reply                 (model call, gen_ai.chat)

The model is a deterministic local simulation, so the demo runs with no API
key and no cost. The tool calls, the latency (really slept and measured) and
the token accounting (estimated from the actual prompt text at roughly four
characters per token) are real, and every step produces a real Sentry span
when SENTRY_DSN is set.

Two modes run the exact same batch:

  --mode v1   the first version: no caching, and the full knowledge base
              article is fed into every draft prompt.
  --mode v2   what the traces pointed at: account lookups and knowledge
              base searches are cached, and only the relevant excerpt of
              an article is fed into the draft prompt.

Usage:
    python agent.py --mode v1
    python agent.py --mode v2
    python agent.py --mode both     (default, prints a comparison)

Sentry is optional locally: with no SENTRY_DSN in the environment the agent
still runs end to end and writes its span timings to runs/run-<mode>.json.
"""

import argparse
import json
import math
import os
import time
from contextlib import contextmanager
from pathlib import Path

import sentry_sdk

MODEL = "triagedesk-sim-1"

# Simulated latencies in seconds. These are really slept, so the timings in
# the traces and in the local run logs are measured, not made up.
MODEL_LATENCY_S = 0.10
ACCOUNT_TOOL_LATENCY_S = 0.08
KB_TOOL_LATENCY_S = 0.15
CACHE_HIT_LATENCY_S = 0.005


# --------------------------------------------------------------------------
# Demo data: six tickets, three recurring issues, three accounts.
# The repeats are the point: they are what v1 handles badly.
# --------------------------------------------------------------------------

TICKETS = [
    {
        "id": "T-1001",
        "account_id": "acct-101",
        "subject": "Locked out after password reset",
        "body": "I reset my password this morning and now the sign in page "
                "says my credentials are invalid. I have a client call in an "
                "hour and I am locked out completely.",
    },
    {
        "id": "T-1002",
        "account_id": "acct-102",
        "subject": "Charged twice this month",
        "body": "My card shows two charges for the same monthly plan. "
                "Please refund the duplicate charge.",
    },
    {
        "id": "T-1003",
        "account_id": "acct-101",
        "subject": "How do I export my project data?",
        "body": "We are moving tools and I need a full export of our project "
                "data, including attachments, before Friday.",
    },
    {
        "id": "T-1004",
        "account_id": "acct-103",
        "subject": "Password reset email never arrives",
        "body": "I requested a password reset three times and no email has "
                "arrived. Nothing in spam either.",
    },
    {
        "id": "T-1005",
        "account_id": "acct-102",
        "subject": "Refund for duplicate charge",
        "body": "Following up on a duplicate charge on my invoice. The "
                "amount is the same as my normal monthly bill.",
    },
    {
        "id": "T-1006",
        "account_id": "acct-103",
        "subject": "Export data for compliance review",
        "body": "Our compliance team needs an export of all records from "
                "the last year. What format does the export come in?",
    },
]

ACCOUNTS = {
    "acct-101": {"name": "Northwind Studio", "plan": "Growth", "status": "active"},
    "acct-102": {"name": "Harbor Clinic", "plan": "Starter", "status": "active"},
    "acct-103": {"name": "Fieldset Labs", "plan": "Growth", "status": "past_due"},
}

KB_ARTICLES = {
    "password_reset": (
        "Password reset and sign in problems. Overview: most lockouts after a "
        "password reset are caused by the browser keeping the old session, by "
        "the reset link expiring after 60 minutes, or by the account having "
        "two sign in methods where only one was updated. Background: reset "
        "emails are sent from our transactional mail service and can be "
        "delayed by greylisting on some corporate mail servers, which is why "
        "we ask users to wait five minutes before requesting a second link. "
        "Steps: 1. Ask the user to open the newest reset link in a private "
        "browser window. 2. If sign in still fails, clear the stored session "
        "for our domain and try again. 3. If the reset email never arrives, "
        "check the account email address on file and resend from the admin "
        "console. 4. If the account is past due, sign in is limited until "
        "billing is resolved, so check the account status before resetting "
        "again. Notes: support can unlock an account manually after three "
        "failed attempts in support tooling, and the unlock takes effect "
        "immediately. Escalation: if none of the steps work, escalate to the "
        "identity team with the account ID and the timestamps of the failed "
        "attempts so they can check the authentication logs. Related: two "
        "factor enrolment problems are covered in a separate article and are "
        "not handled by this flow."
    ),
    "billing_refund": (
        "Duplicate charges and refunds. Overview: a duplicate charge usually "
        "comes from a retry after a declined card, from two payment methods "
        "on file being charged during a plan change, or from an annual plan "
        "overlapping a monthly plan after an upgrade. Background: our billing "
        "provider settles charges in batches, so a duplicate can appear as "
        "pending for up to two business days before it is confirmed as a "
        "second settled charge. Steps: 1. Confirm both charges are settled "
        "and not pending authorisations. 2. Check the invoice history for two "
        "invoices covering the same period. 3. Refund the duplicate to the "
        "original payment method, never to a new card. 4. Tell the customer "
        "the refund takes five to ten business days to appear. Notes: "
        "refunds under the plan amount can be issued by support directly; "
        "larger refunds need a billing lead to approve them. Partial refunds "
        "for unused time follow the plan change policy and are calculated "
        "daily. Escalation: if the customer reports a charge we cannot find, "
        "ask for the last four digits and the charge date and escalate to "
        "the billing team, who can search the provider dashboard. Related: "
        "VAT and tax invoice questions are covered in a separate article."
    ),
    "export_data": (
        "Exporting project data. Overview: account owners and admins can "
        "export a full project, including records, comments and attachments, "
        "from the project settings page. Exports are prepared on our servers "
        "and the requester gets an email with a download link when the file "
        "is ready. Background: large exports are queued and can take up to "
        "four hours at busy times; the download link expires after seven "
        "days for security reasons. Steps: 1. Confirm the requester is an "
        "owner or admin, since members cannot export. 2. Point them to "
        "Project settings, then Export, then choose the full project option. "
        "3. The export arrives as a ZIP file containing CSV files for the "
        "records and a folder with the attachments in their original format. "
        "4. If the link expires before they download it, they can request a "
        "fresh export at no cost. Notes: deleted records are not included in "
        "exports, and exports taken for compliance should be requested before "
        "any cleanup work. Escalation: exports that fail twice in a row go "
        "to the platform team with the project ID and the export timestamp. "
        "Related: API based export for very large accounts is documented in "
        "the developer guide and is outside this support flow."
    ),
}

CATEGORY_KEYWORDS = {
    "password_reset": ("password", "locked out", "sign in"),
    "billing_refund": ("charge", "refund", "invoice", "bill"),
    "export_data": ("export", "data", "compliance"),
}


def estimate_tokens(text):
    """Rough token estimate from the real prompt text: about 4 chars/token."""
    return max(1, math.ceil(len(text) / 4))


def extract_excerpt(article, max_chars=320):
    """The v2 fix in one function: feed the draft step the Steps section
    excerpt instead of the whole article."""
    marker = "Steps:"
    start = article.find(marker)
    if start == -1:
        return article[:max_chars]
    return article[start:start + max_chars]


# --------------------------------------------------------------------------
# Local span recording, kept alongside Sentry so the demo (and the numbers
# in the write-up) can be verified with no Sentry account at all.
# --------------------------------------------------------------------------

class RunLog:
    def __init__(self, mode):
        self.mode = mode
        self.spans = []
        self.totals = {
            "model_calls": 0,
            "tool_calls": 0,
            "cache_hits": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        }

    def record(self, name, op, duration_ms, attributes):
        self.spans.append({
            "name": name,
            "op": op,
            "duration_ms": round(duration_ms, 1),
            "attributes": attributes,
        })


@contextmanager
def traced_span(run_log, name, op, attributes=None):
    """Open a Sentry gen_ai span and record the same span locally."""
    attributes = dict(attributes or {})
    sentry_attrs = {"sentry.op": op, **attributes}
    started = time.perf_counter()
    with sentry_sdk.start_span(name=name, attributes=sentry_attrs) as span:
        holder = {"span": span, "extra": {}}
        try:
            yield holder
        finally:
            duration_ms = (time.perf_counter() - started) * 1000
            merged = {**attributes, **holder["extra"]}
            for key, value in holder["extra"].items():
                span.set_attribute(key, value)
            run_log.record(name, op, duration_ms, merged)


# --------------------------------------------------------------------------
# The simulated model and the two tools.
# --------------------------------------------------------------------------

def model_call(run_log, purpose, prompt, reply_text):
    """One simulated model call, wrapped in a gen_ai.chat span."""
    with traced_span(
        run_log,
        name=f"chat {MODEL}",
        op="gen_ai.chat",
        attributes={
            "gen_ai.operation.name": "chat",
            "gen_ai.request.model": MODEL,
            "gen_ai.agent.name": "TriageDesk",
            "app.purpose": purpose,
        },
    ) as holder:
        time.sleep(MODEL_LATENCY_S)
        input_tokens = estimate_tokens(prompt)
        output_tokens = estimate_tokens(reply_text)
        holder["extra"]["gen_ai.usage.input_tokens"] = input_tokens
        holder["extra"]["gen_ai.usage.output_tokens"] = output_tokens
    run_log.totals["model_calls"] += 1
    run_log.totals["input_tokens"] += input_tokens
    run_log.totals["output_tokens"] += output_tokens
    return reply_text


def tool_call(run_log, tool_name, latency_s, fn, cache=None, cache_key=None):
    """One tool call, wrapped in a gen_ai.execute_tool span.

    In v2 a cache dict is passed in: a repeated call with the same key is
    served from the cache, recorded as a cache hit, and costs almost no
    time. In v1 there is no cache, so every call pays the full latency.
    """
    if cache is not None and cache_key in cache:
        started = time.perf_counter()
        time.sleep(CACHE_HIT_LATENCY_S)
        result = cache[cache_key]
        duration_ms = (time.perf_counter() - started) * 1000
        run_log.record(
            f"execute_tool {tool_name} (cache hit)", "gen_ai.execute_tool",
            duration_ms,
            {"gen_ai.tool.name": tool_name, "app.cache_hit": True},
        )
        run_log.totals["cache_hits"] += 1
        return result

    with traced_span(
        run_log,
        name=f"execute_tool {tool_name}",
        op="gen_ai.execute_tool",
        attributes={"gen_ai.tool.name": tool_name, "app.cache_hit": False},
    ):
        time.sleep(latency_s)
        result = fn()
    run_log.totals["tool_calls"] += 1
    if cache is not None:
        cache[cache_key] = result
    return result


def classify(ticket):
    text = (ticket["subject"] + " " + ticket["body"]).lower()
    for category, keywords in CATEGORY_KEYWORDS.items():
        if any(word in text for word in keywords):
            return category
    return "general"


def priority_for(ticket, account):
    text = (ticket["subject"] + " " + ticket["body"]).lower()
    if "locked out" in text or account["status"] == "past_due":
        return "high"
    if "refund" in text or "duplicate" in text or "charged twice" in text:
        return "normal"
    return "normal"


# --------------------------------------------------------------------------
# The agent run.
# --------------------------------------------------------------------------

def run_agent(mode):
    run_log = RunLog(mode)
    use_cache = mode == "v2"
    account_cache = {} if use_cache else None
    kb_cache = {} if use_cache else None
    results = []

    root_attrs = {
        "gen_ai.operation.name": "invoke_agent",
        "gen_ai.agent.name": "TriageDesk",
        "app.mode": mode,
        "app.ticket_count": len(TICKETS),
    }
    with traced_span(run_log, "invoke_agent TriageDesk",
                     "gen_ai.invoke_agent", root_attrs) as root:
        for ticket in TICKETS:
            # 1. Classify (model call).
            classify_prompt = (
                "You triage support tickets. Classify this ticket into one "
                "of: password_reset, billing_refund, export_data, general.\n"
                f"Subject: {ticket['subject']}\nBody: {ticket['body']}"
            )
            category = model_call(
                run_log, "classify", classify_prompt,
                classify(ticket),
            )
            category = category.strip()

            # 2. Look up the account (tool call, cached in v2).
            account = tool_call(
                run_log, "lookup_account", ACCOUNT_TOOL_LATENCY_S,
                lambda tid=ticket["account_id"]: ACCOUNTS[tid],
                cache=account_cache, cache_key=ticket["account_id"],
            )

            # 3. Search the knowledge base (tool call, cached in v2).
            article = tool_call(
                run_log, "search_kb", KB_TOOL_LATENCY_S,
                lambda cat=category: KB_ARTICLES[cat],
                cache=kb_cache, cache_key=category,
            )

            # 4. Draft a reply (model call). v1 feeds the full article into
            #    the prompt; v2 feeds only the relevant excerpt.
            fed_text = article if mode == "v1" else extract_excerpt(article)
            draft_prompt = (
                "Draft a short support reply.\n"
                f"Ticket: {ticket['subject']} - {ticket['body']}\n"
                f"Account: {account['name']}, plan {account['plan']}, "
                f"status {account['status']}.\n"
                f"Knowledge base material: {fed_text}"
            )
            draft = (
                f"Hi, thanks for writing in about '{ticket['subject']}'. "
                f"Based on the {category.replace('_', ' ')} guidance, here "
                "are the steps that should resolve this, and we have noted "
                f"the details on your {account['plan']} plan account."
            )
            model_call(run_log, "draft_reply", draft_prompt, draft)

            results.append({
                "ticket_id": ticket["id"],
                "category": category,
                "priority": priority_for(ticket, account),
                "draft_chars": len(draft),
                "kb_chars_fed_to_draft": len(fed_text),
            })

        root["extra"]["app.model_calls"] = run_log.totals["model_calls"]
        root["extra"]["app.tool_calls"] = run_log.totals["tool_calls"]
        root["extra"]["app.cache_hits"] = run_log.totals["cache_hits"]
        root["extra"]["app.input_tokens"] = run_log.totals["input_tokens"]
        root["extra"]["app.output_tokens"] = run_log.totals["output_tokens"]

    return run_log, results


def init_sentry(mode):
    dsn = os.environ.get("SENTRY_DSN")
    if not dsn:
        print("SENTRY_DSN is not set: running with Sentry disabled. "
              "Local span timings are still recorded.")
        return False
    sentry_sdk.init(
        dsn=dsn,
        traces_sample_rate=1.0,
        environment="challenge-demo",
    )
    try:
        from sentry_sdk.ai import set_conversation_id
        set_conversation_id(f"triagedesk-{mode}")
    except Exception:
        pass
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["v1", "v2", "both"], default="both")
    parser.add_argument("--out", default="runs", help="directory for run logs")
    args = parser.parse_args()

    modes = ["v1", "v2"] if args.mode == "both" else [args.mode]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}

    for mode in modes:
        sentry_on = init_sentry(mode)
        started = time.perf_counter()
        run_log, results = run_agent(mode)
        wall_s = time.perf_counter() - started
        if sentry_on:
            sentry_sdk.flush(timeout=5)

        summary = {
            "mode": mode,
            "sentry_enabled": sentry_on,
            "wall_time_s": round(wall_s, 3),
            "tickets": len(results),
            **run_log.totals,
            "total_tokens": run_log.totals["input_tokens"]
                            + run_log.totals["output_tokens"],
        }
        summaries[mode] = summary
        log_path = out_dir / f"run-{mode}.json"
        log_path.write_text(json.dumps(
            {"summary": summary, "results": results, "spans": run_log.spans},
            indent=2,
        ))
        print(f"\n=== TriageDesk {mode} ===")
        print(f"wall time: {wall_s:.2f}s | model calls: "
              f"{summary['model_calls']} | tool calls: {summary['tool_calls']}"
              f" | cache hits: {summary['cache_hits']}")
        print(f"input tokens: {summary['input_tokens']} | output tokens: "
              f"{summary['output_tokens']} | total: {summary['total_tokens']}")
        print(f"span log written to {log_path}")

    if len(summaries) == 2:
        v1, v2 = summaries["v1"], summaries["v2"]
        print("\n=== Comparison (v1 -> v2) ===")
        print(f"wall time:   {v1['wall_time_s']:.2f}s -> "
              f"{v2['wall_time_s']:.2f}s")
        print(f"tool calls:  {v1['tool_calls']} -> {v2['tool_calls']}")
        print(f"cache hits:  {v1['cache_hits']} -> {v2['cache_hits']}")
        print(f"total tokens: {v1['total_tokens']} -> {v2['total_tokens']}")


if __name__ == "__main__":
    main()
