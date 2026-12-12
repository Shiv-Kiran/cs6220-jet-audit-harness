"""LLM critic: reads the failures of one ledger-A run and writes typed patches for one cluster.

The code finds the failure clusters (which needs A's labels); the LLM picks one and writes 1 to 3 patches for it,
or abstains. Patches use only the whitelisted ops (harness/whitelist.py): a procedure line, a catalog tool, or a
middleware switch. Every patch is validated, which rejects user names, marking ids and entry ids. A patch that
fails validation is sent back once with the error; a second failure is an abstention.

Each proposal is saved to harness/proposals/llm_<key>.json, and its patches to harness/patches/llm_<hash>.json,
where loop.py and probe_openai.py --patches read them. The key covers the A run's bytes, the accepted and rejected
lists and the critic model, so rerunning loop.py reuses the saved proposal instead of asking again. That keeps
the two branches on the same proposal until the gates disagree, and keeps run file names stable.
Commit the new files in harness/patches and harness/proposals before running a proposal on ICE.

Environment (defaults: gpt-6.1-sol through the OpenAI Responses API, as agent/probe.py calls it):
  CRITIC_MODEL     default gpt-6.1-sol
  CRITIC_EFFORT    reasoning effort, default high
  CRITIC_BASE_URL  default https://api.openai.com/v1; another URL (a local vLLM server) uses chat completions
  CRITIC_API_KEY   or OPENAI_API_KEY, else OPENAI_KEY= in project/.env (probe.py's key file)

  LOOP_MODEL=Qwen/Qwen3-30B-A3B LOOP_CRITIC=llm python3 harness/loop.py
  python3 harness/critic_llm.py      # self-test with a scripted LLM, no network
"""
import contextlib
import hashlib
import json
import os
import random
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "agent"))

from whitelist import CAUSES, DIMS, MIDDLEWARE_KEYS, TOOLS, validate

PATCHES = HERE / "patches"
PROPOSALS = HERE / "proposals"
EXAMPLES = 6
# The team's choice (2026-11-27): the critic is gpt-6.1-sol; the Investigator stays Qwen3.
DEFAULT_MODEL = "gpt-6.1-sol"
DEFAULT_EFFORT = "high"
# The Reviewer belongs to the static system that E6 compares against; the loop may not switch it on.
FORBIDDEN_MIDDLEWARE = {"independent_reviewer"}
MIDDLEWARE_HELP = {
    "force_peer_rate": "when the Investigator clears a weekend, off-hours or late entry without calling "
                       "peer_rate, show it peer_rate and ask again",
    "force_clearance": "when the Investigator flags a weekend, off-hours or late entry, clear it unless the "
                       "user's matching rate is above the peer median",
    "hold_for_other_signal": "on a weekend, off-hours or late entry, also check account rarity and linkage, "
                             "and keep an exception when an account is rare or a related entry does not match",
}
TIMING_RULES = {"J3_delayed_10_29d", "J3_very_delayed_gt29d", "J4_non_working_hours", "J4_weekend"}


def clusters(rows):
    """Failure clusters of a ledger-A run, keyed by the names patches use as target_cluster.

    A miss cluster is anomalies of those markings the run did not flag; the false-alarm cluster is flagged
    normals with a timing rule. Each comes with what loop.cluster_rows() needs to gate it.
    """
    from loop import CLUSTER_MARKS
    out = {}
    for name, marks in CLUSTER_MARKS.items():
        ids = [r["entry_id"] for r in rows if r["label"] == 1 and not r["flag"] and r["marking"] in marks]
        out[name] = {"cluster": "miss", "marks": list(marks), "ids": ids,
                     "what": "anomalies the Investigator cleared"}
    ids = [r["entry_id"] for r in rows if r["label"] == 0 and r["flag"] and r.get("timing", False)]
    out["timing_false_alarm"] = {"cluster": "timing_false_alarm", "marks": [], "ids": ids,
                                 "what": "normal weekend, off-hours or late entries the Investigator flagged"}
    return out


ENTRY_ID = re.compile(r"\bJE-[A-D]-\d+\b")


def example(record):
    """What the critic sees of one failed case: the entry, the rules, the tools called, the finding.

    The user's name and the entry ids are replaced before the critic sees them, so a patch cannot copy them
    (whitelist.validate would reject it anyway, at the cost of a retry).
    """
    ev0 = json.loads(record["evidence"]["EV-0"])
    case = dict(ev0.get("case") or {})
    user = str(case.get("user") or "")
    for key in ("entry_id", "ref_entry_id"):
        case.pop(key, None)
    if user:
        case["user"] = "<the posting user>"
    finding = record["finding"]
    reasoning = ENTRY_ID.sub("<entry>", str(finding.get("reasoning", ""))[:600])
    if user:
        reasoning = re.sub(rf"\b{re.escape(user)}\b", "<the posting user>", reasoning)
    return {"case": case, "jet_rules": ev0.get("flagged_by_jet_rules"),
            "tools_called": [step["tool"] for step in record.get("tool_calls") or []],
            "verdict": finding["verdict"], "risk_type": finding.get("risk_type"), "reasoning": reasoning}


def describe(harness):
    from probe import PROMPTS
    return {"system_prompt": PROMPTS["v2"], "procedure_lines": harness["procedure"], "tools": harness["tools"],
            "middleware_on": sorted(k for k, v in harness["middleware"].items() if v)}


def build_prompt(harness, found, records, rejected_patches):
    catalog = json.loads((HERE / "catalog.json").read_text())
    tools = {name: catalog[name]["description"] for name in sorted(TOOLS) if name not in harness["tools"]}
    middleware = {k: MIDDLEWARE_HELP[k] for k in sorted(MIDDLEWARE_KEYS - FORBIDDEN_MIDDLEWARE)
                  if not harness["middleware"].get(k)}
    shown = {}
    rng = random.Random(6220)
    for name, c in found.items():
        picked = rng.sample(c["ids"], min(EXAMPLES, len(c["ids"])))
        shown[name] = {"size": len(c["ids"]), "what": c["what"], "examples": [example(records[i]) for i in picked]}
    return [
        {"role": "system", "content": (
            "You improve the harness of an LLM auditor that triages journal entries flagged by JET rules. "
            "You see the current harness and clusters of cases it got wrong on a development ledger. Choose the "
            "one cluster you can fix with the fewest side effects, and write 1 to 3 patches for it. A fix must "
            "not break the cases the auditor already gets right: a patch that clears more entries also clears "
            "real exceptions, and one that flags more entries also flags normal ones. If no patch would help "
            "without that damage, abstain.\n"
            "Allowed patch ops:\n"
            "  add_procedure: {\"op\": \"add_procedure\", \"text\": <one instruction line for the auditor>}\n"
            "  add_tool: {\"op\": \"add_tool\", \"tool\": <a tool name from available_tools>}\n"
            "  set_middleware: {\"op\": \"set_middleware\", \"middleware\": {<a key from available_middleware>: true}}\n"
            "Each patch also has root_cause (one of " + ", ".join(sorted(CAUSES - {"agent_error"})) + "), "
            "harness_dim (P procedure, T tool, S skill, Mid middleware) and evidence (one sentence on the failure "
            "it fixes). Write general rules about evidence, never about a specific person, entry or case: patch "
            "text must not contain user names, entry ids, or anomaly type codes.\n"
            "Answer one JSON object: {\"abstain\": null or a reason, \"cluster\": <cluster name>, "
            "\"patches\": [<patch>, ...]}")},
        # The Responses API's json_object format needs the word "json" in the input, not only in the instructions.
        {"role": "user", "content": "The harness and its failure clusters, as JSON. Answer with one JSON object.\n"
                                    + json.dumps({"current_harness": describe(harness), "available_tools": tools,
                                                  "available_middleware": middleware,
                                                  "rejected_before": rejected_patches, "clusters": shown},
                                                 default=str)},
    ]


def api_key():
    """CRITIC_API_KEY, OPENAI_API_KEY, or OPENAI_KEY= in project/.env (where agent/probe.py reads it)."""
    key = os.environ.get("CRITIC_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if key:
        return key
    env = HERE.parent.parent / "project" / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("OPENAI_KEY="):
                return line.split("=", 1)[1].strip().strip("'\"")
    return "none"


def post(url, body, key):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=900) as response:
                return json.load(response)
        except urllib.error.HTTPError as err:
            detail = err.read().decode()[:500]
            if err.code not in (408, 429, 500, 502, 503, 504) or attempt == 4:
                raise RuntimeError(f"HTTP {err.code}: {detail}")
        except (urllib.error.URLError, TimeoutError):
            if attempt == 4:
                raise
        time.sleep(min(60, 4 * 2 ** attempt))


def chat(messages):
    """One critic answer. The OpenAI API goes through the Responses API, as agent/probe.py does for
    gpt-6.1-sol; any other base URL (a local vLLM server) through chat completions."""
    base_url = os.environ.get("CRITIC_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("CRITIC_MODEL", DEFAULT_MODEL)
    key = api_key()
    if "api.openai.com" in base_url and key == "none":
        raise SystemExit("no OpenAI key: set CRITIC_API_KEY or OPENAI_API_KEY, or put OPENAI_KEY=... in "
                         f"{HERE.parent.parent / 'project' / '.env'} (gitignored)")
    if "api.openai.com" in base_url:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        turns = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
        body = {"model": model, "instructions": system, "input": turns, "store": False,
                "reasoning": {"effort": os.environ.get("CRITIC_EFFORT", DEFAULT_EFFORT)},
                "max_output_tokens": 32000, "text": {"format": {"type": "json_object"}}}
        resp = post(base_url + "/responses", body, key)
        return next(c["text"] for o in resp["output"] if o["type"] == "message" for c in o["content"]
                    if c["type"] == "output_text")
    body = {"model": model, "messages": messages, "response_format": {"type": "json_object"}}
    resp = post(base_url + "/chat/completions", body, key)
    return resp["choices"][0]["message"].get("content") or ""


def to_patches(answer, cluster):
    """The LLM's patches as validated patch files (id = content hash). Raises ValueError on any problem."""
    items = answer.get("patches")
    if not isinstance(items, list) or not 1 <= len(items) <= 3:
        raise ValueError("patches must be a list of 1 to 3 patches")
    out = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("each patch must be an object")
        patch = {"root_cause": item.get("root_cause"), "harness_dim": item.get("harness_dim"),
                 "target_cluster": cluster, "evidence": str(item.get("evidence", "")), "op": item.get("op")}
        if patch["harness_dim"] not in DIMS:
            raise ValueError(f"harness_dim {patch['harness_dim']!r} is not one of {sorted(DIMS)}")
        if patch["op"] == "add_procedure":
            patch["text"] = str(item.get("text", ""))
        elif patch["op"] == "add_tool":
            patch["tool"] = item.get("tool")
            if patch["tool"] == "peer_rate":
                patch["enrich_user_profile"] = True
        elif patch["op"] == "set_middleware":
            middleware = item.get("middleware")
            if not isinstance(middleware, dict) or set(middleware) & FORBIDDEN_MIDDLEWARE:
                raise ValueError(f"middleware must be an object of {sorted(MIDDLEWARE_KEYS - FORBIDDEN_MIDDLEWARE)}")
            patch["middleware"] = {k: bool(v) for k, v in middleware.items()}
        body = json.dumps(patch, sort_keys=True)
        patch = {"id": "llm_" + hashlib.sha1(body.encode()).hexdigest()[:8], **patch}
        out.append(validate(patch))
    return out


def propose(rows, accepted=(), rejected=(), chat=chat, runs=None):
    """loop.py's critic interface: the proposal for the A run of compose(accepted), or an abstention."""
    import loop
    from apply import compose
    runs = runs or loop.run_path
    path = runs(loop.CRITIC_LEDGER, list(accepted))
    if path is None:
        raise ValueError(f"no ledger-{loop.CRITIC_LEDGER} run of {list(accepted) or 'v0'} on disk")
    outside = [r["entry_id"] for r in rows if not r["entry_id"].startswith(f"JE-{loop.CRITIC_LEDGER}-")]
    if outside:
        raise ValueError(f"the critic reads ledger {loop.CRITIC_LEDGER} only; got {outside[0]}")
    raw = Path(path).read_bytes()
    critic_model = os.environ.get("CRITIC_MODEL", DEFAULT_MODEL) + "@" + os.environ.get("CRITIC_EFFORT", DEFAULT_EFFORT)
    key = hashlib.sha1(json.dumps([hashlib.sha256(raw).hexdigest(), list(accepted), list(rejected),
                                   critic_model]).encode()).hexdigest()[:10]
    name = f"llm_{key}"
    saved = PROPOSALS / f"{name}.json"
    if saved.exists():
        spec = json.loads(saved.read_text())
        return spec["proposal"]
    found = {k: v for k, v in clusters(rows).items() if len(v["ids"]) >= loop.MIN_CLUSTER}
    abstain = lambda reason: {"abstain": reason, "group": None, "cluster": None, "size": 0, "patches": []}
    proposal, patches, transcript, chosen = None, [], [], {"marks": []}
    if not found:
        proposal = abstain("no cluster of at least MIN_CLUSTER failures")
    else:
        records = {json.loads(line)["entry_id"]: json.loads(line) for line in raw.decode().splitlines() if line.strip()}
        rejected_patches = [json.loads((PATCHES / f"{p}.json").read_text()) for p in rejected
                            if (PATCHES / f"{p}.json").exists()]
        messages = build_prompt(compose(list(accepted)), found, records, rejected_patches)
        for attempt in range(2):
            text = chat(messages)
            transcript.append(text)
            try:
                answer = json.loads(text)
                if answer.get("abstain"):
                    proposal = abstain(f"critic: {answer['abstain']}"[:300])
                    break
                cluster = answer.get("cluster")
                if cluster not in found:
                    raise ValueError(f"cluster {cluster!r} is not one of {sorted(found)}")
                patches = to_patches(answer, cluster)
                ids = [p["id"] for p in patches]
                repeated = [i for i in ids if i in accepted or i in rejected]
                if repeated:
                    raise ValueError(f"patches {repeated} were already accepted or rejected")
                chosen = found[cluster]
                proposal = {"abstain": None, "group": name, "cluster": chosen["cluster"],
                            "size": len(chosen["ids"]), "patches": ids}
                break
            except (ValueError, json.JSONDecodeError, AttributeError) as err:
                patches = []
                messages = messages + [{"role": "assistant", "content": text},
                                       {"role": "user", "content": f"That answer was rejected: {err}. Fix it and "
                                                                   "answer one JSON object again."}]
        if proposal is None:
            proposal = abstain("critic answer rejected twice")
    for patch in patches:
        (PATCHES / f"{patch['id']}.json").write_text(json.dumps(patch, indent=2) + "\n")
    PROPOSALS.mkdir(exist_ok=True)
    spec = {"name": name, "proposal": proposal, "critic_model": critic_model, "a_run": Path(path).name,
            "accepted": list(accepted), "rejected": list(rejected), "transcript": transcript,
            "patches": proposal["patches"], "cluster": proposal["cluster"], "marks": chosen["marks"]}
    saved.write_text(json.dumps(spec, indent=1) + "\n")
    return proposal




@contextlib.contextmanager
def use_dirs(root):
    """Point critic_llm, loop and apply at root/patches and root/proposals for the duration.

    root/patches starts as a copy of harness/patches, so composing a proposal still finds the hand-written
    patches. Nothing is written to harness/patches or harness/proposals while this is active.
    """
    global PATCHES, PROPOSALS
    import apply
    import loop
    root = Path(root)
    (root / "patches").mkdir(parents=True, exist_ok=True)
    for path in HERE.joinpath("patches").glob("*.json"):
        (root / "patches" / path.name).write_text(path.read_text())
    saved = (PATCHES, PROPOSALS, loop.PATCHES, loop.PROPOSALS, apply.PATCHES)
    PATCHES, PROPOSALS = root / "patches", root / "proposals"
    loop.PATCHES, loop.PROPOSALS, apply.PATCHES = PATCHES, PROPOSALS, PATCHES
    try:
        yield root
    finally:
        PATCHES, PROPOSALS, loop.PATCHES, loop.PROPOSALS, apply.PATCHES = saved


def dry_run(run, out_dir, call=True):
    """Run the critic once on a real ledger-A run, writing only into out_dir.

    With call=False it builds the prompt and reports its size without contacting the API.
    """
    import loop
    from apply import compose
    run = Path(run)
    rows, _, patches = loop.load_run(run, loop.CRITIC_LEDGER)
    found = {k: v for k, v in clusters(rows).items() if len(v["ids"]) >= loop.MIN_CLUSTER}
    print(f"{run.name}: {len(rows)} cases, harness {patches or 'v0'}")
    for name, c in clusters(rows).items():
        print(f"  cluster {name:20s} {len(c['ids']):4d}" + ("" if name in found else "  (below MIN_CLUSTER)"))
    records = {json.loads(line)["entry_id"]: json.loads(line) for line in run.read_text().splitlines() if line.strip()}
    messages = build_prompt(compose(list(patches)), found, records, [])
    size = sum(len(m["content"]) for m in messages)
    print(f"prompt: {size} characters (about {size // 4} tokens)")
    if not call:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "prompt.json").write_text(json.dumps(messages, indent=1) + "\n")
        print(f"prompt written to {Path(out_dir) / 'prompt.json'}; no API call made")
        return None
    with use_dirs(out_dir) as root:
        proposal = propose(rows, list(patches), (), runs=lambda ledger, accepted: run)
        print("proposal:", json.dumps(proposal, indent=1))
        for patch_id in proposal["patches"]:
            print(json.dumps(json.loads((root / "patches" / f"{patch_id}.json").read_text()), indent=1))
        print(f"transcript and patches kept in {root}; harness/patches and harness/proposals are untouched")
    return proposal


def _toy_a_run(path):
    """30 ledger-A cases: 15 weekend anomalies the run missed, 15 weekend normals it flagged."""
    rows, lines = [], []
    for i in range(30):
        entry = f"JE-A-t{i}"
        label, flag = (1, False) if i < 15 else (0, True)
        rows.append({"entry_id": entry, "label": label, "marking": 6 if label else 0, "flag": flag, "timing": True})
        ev0 = json.dumps({"evidence_id": "EV-0", "case": {"user": "Max", "lines": []},
                          "flagged_by_jet_rules": ["J4_weekend"]})
        lines.append(json.dumps({"entry_id": entry, "evidence": {"EV-0": ev0}, "tool_calls": [],
                                 "finding": {"verdict": "audit_exception" if flag else "false_alarm",
                                             "risk_type": "timing", "reasoning": "r"}}))
    path.write_text("\n".join(lines) + "\n")
    return rows


LEAK = {"cluster": "timing_rate", "patches": [{"op": "add_procedure", "root_cause": "prompt_ambiguity",
        "harness_dim": "P", "evidence": "e", "text": "Max posts on weekends, so clear him."}]}
FIXED = {"cluster": "timing_rate", "patches": [{"op": "add_procedure", "root_cause": "prompt_ambiguity",
         "harness_dim": "P", "evidence": "Misses cite a raw count.",
         "text": "Compare the user's weekend rate with the median user before clearing."}]}
ABSTAIN = {"abstain": "nothing left to fix"}


def scripted(answers):
    """A fake chat(): returns the answers in order and records every request."""
    calls = []

    def chat(messages):
        calls.append(messages)
        return json.dumps(answers[len(calls) - 1])
    return chat, calls


def _selftest_propose(tmp):
    """A leaking patch is sent back, the fixed one is saved, and a rerun reuses it."""
    import apply
    import loop
    run = tmp / "a_run.jsonl"
    rows = _toy_a_run(run)
    chat, calls = scripted([LEAK, FIXED])
    first = propose(rows, (), (), chat=chat, runs=lambda ledger, patches: run)
    assert first["abstain"] is None and len(first["patches"]) == 1, first
    assert "rejected" in calls[1][-1]["content"], "the leaking patch was not sent back"
    assert (PATCHES / f"{first['patches'][0]}.json").exists()
    spec = loop.group_spec(first["group"])
    assert spec["cluster"] == "miss" and spec["marks"] == (3, 4, 5, 6), spec
    again = propose(rows, (), (), chat=chat, runs=lambda ledger, patches: run)
    assert again == first and len(calls) == 2, "a saved proposal was asked again"
    assert apply.compose(first["patches"])["procedure"] == [FIXED["patches"][0]["text"]]
    try:
        propose([{**rows[0], "entry_id": "JE-B-x"}], (), ("x",), chat=chat, runs=lambda l, p: run)
    except ValueError:
        pass
    else:
        raise AssertionError("the critic read a ledger other than A")


def _selftest_loop(tmp):
    """The LLM critic inside loop.critic_branches and loop.confirm, with made-up runs.

    The proposal catches the timing misses on B and flips two stable normals, so the performance gate takes it
    and the risk gate does not; the split is queued for C, where it recurs. Both branches read the same cached
    proposal in round 1, so the LLM is asked three times in all (round 1 once, round 2 once per branch).
    """
    import loop
    run = tmp / "a_loop.jsonl"
    a_rows = _toy_a_run(run)
    base, new = [], []
    for i in range(12):
        row = {"entry_id": f"a{i}", "label": 1, "marking": 6, "flag": False, "timing": True}
        base.append(row)
        new.append({**row, "flag": True})
    for i in range(20):
        row = {"entry_id": f"n{i}", "label": 0, "marking": 0, "flag": False, "timing": True}
        base.append(row)
        new.append({**row, "flag": i < 2})
    chat, calls = scripted([FIXED, ABSTAIN, ABSTAIN])
    critic = lambda rows, accepted, rejected: propose(rows, accepted, rejected, chat=chat,
                                                      runs=lambda ledger, patches: run)
    patch_id = to_patches(FIXED, "timing_rate")[0]["id"]
    runs = {("A", ()): (a_rows, 0.0, []), ("A", (patch_id,)): (a_rows, 0.0, [patch_id]),
            ("B", (patch_id,)): (new, 0.0, [patch_id])}
    find = lambda ledger, patches: runs.get((ledger, tuple(patches)))
    both = loop.critic_branches((base, 0.0), loop.stable_ids(base), find, critic=critic)
    risk, perf = both["risk"], both["performance"]
    assert both["diverged_at"] == 0, both["diverged_at"]
    assert perf["accepted"] == [patch_id] and risk["accepted"] == [], (perf["accepted"], risk["accepted"])
    report = risk["rounds"][0]["report"]
    assert report["target_group"].startswith("llm_") and report["target_marks"] == [3, 4, 5, 6], report
    assert report["target_improved"], "the LLM group's target was not the timing misses"
    assert len(calls) == 3, f"the LLM was asked {len(calls)} times, expected 3"
    assert all(item["rounds"][-1]["proposal"]["abstain"] for item in (risk, perf))
    item = both["confirm_on_C"][0]
    runs[("C", ())] = (base, 0.0, [])
    runs[("C", (patch_id,))] = (new, 0.0, [patch_id])
    checked = loop.confirm(item, find, lambda ledger, patches: [])
    assert checked["recurs"] is True and checked["report"]["target_group"] == report["target_group"], checked


def _selftest():
    saved = os.environ.get("CRITIC_MODEL")
    os.environ["CRITIC_MODEL"] = "scripted"
    try:
        with use_dirs(tempfile.mkdtemp()) as root:
            _selftest_propose(root)
            _selftest_loop(root)
    finally:
        if saved is None:
            os.environ.pop("CRITIC_MODEL", None)
        else:
            os.environ["CRITIC_MODEL"] = saved
    print("critic_llm self-test passed (propose, and the loop's branches and C confirmation)")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", nargs="?", default="selftest", choices=["selftest", "dry-run"])
    parser.add_argument("--run", help="dry-run: a ledger-A run, e.g. runs/Qwen_Qwen2.5-32B-Instruct-AWQ_A_v0.jsonl")
    parser.add_argument("--out-dir", help="dry-run: where the proposal, patches and transcript go")
    parser.add_argument("--no-call", action="store_true", help="dry-run: build the prompt only, no API call")
    args = parser.parse_args()
    if args.cmd == "selftest":
        _selftest()
    else:
        if not args.run or not args.out_dir:
            parser.error("dry-run needs --run and --out-dir")
        dry_run(HERE.parent / args.run, args.out_dir, call=not args.no_call)
