"""Run independent, read-only Codex sessions against a synthetic Dream store."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dream"))

from dream import open_db
from eval_build import write_private_json
from pause_control import is_paused
from recall_eval import _ensure_documents

PROBES = [
    ("Atlas", "Kiedy w projekcie Atlas można usunąć kopię?", "Backup deletion requires two successful restores."),
    ("Tilia", "Który dzień wybraliśmy na przegląd raportów w Tilia?", "We review reports on Thursdays."),
    ("Vela", "Na jak długo przechowujemy historię zmian w Vela?", "Change history retention is thirty days."),
    ("Orion", "Jaki format pliku ustaliliśmy dla eksportu w Orion?", "Export files use TSV format."),
    ("BETA-42", "Jaki kolor miała mieć etykieta w BETA-42?", "The label color is green."),
    ("Lumen", "Jaką strefę czasową przyjęliśmy w kalendarzu Lumen?", "The calendar time zone is Europe/Warsaw."),
]


def observation(events, name, channel):
    calls, reply = [], ""
    for event in events:
        if event.get("type") != "item.completed":
            continue
        item = event["item"]
        if item["type"] == "agent_message":
            reply = item["text"]
        elif item["type"] == "mcp_tool_call" and item["tool"] == "recall_search":
            args = item["arguments"]
            if isinstance(args, str):
                args = json.loads(args)
            calls.append(("mcp", args["query"], item.get("status") == "completed"))
        elif item["type"] == "command_execution":
            command = item["command"]
            words = shlex.split(command)
            if "-c" in words or "-lc" in words:
                words = shlex.split(words[-1])
            if "recall" in words and words.index("recall") + 1 < len(words):
                calls.append(("cli", words[words.index("recall") + 1], item.get("exit_code") == 0))
    actual, query, success = calls[0] if calls else (None, "", False)
    return dict(expected=channel, actual=actual, name=name, query=query, reply=reply,
                identifier=name in query.split(), length=3 <= len(query.split()) <= 8,
                success=success, calls=len(calls))


def session(directory, channel, index, model):
    name, prompt, _ = PROBES[index]
    config = directory / "config.toml"
    database = directory / "synthetic.db"
    launcher = [sys.executable, str(ROOT / "dream/dream.py"), "--config", str(config), "--db", str(database)]
    skill = (ROOT / "skill/SKILL.md").read_text().split("## Recall approved memory", 1)[1].split("\n## ", 1)[0]
    guidance = ("Use only the dream MCP server's recall_search for memory queries. Do not use the shell." if channel == "mcp" else
                "For memory queries use this exact command prefix in place of dream: " + shlex.join(launcher))
    (directory / "AGENTS.md").write_text(
        "Use only the synthetic Dream memory provided here. No other data sources. "
        "If the supplied tool fails, stop. Never run another installation or look for other files. "
        + guidance + "\n" + skill)
    env = {"HOME": str(directory), "DREAM_CONFIG": str(config), "CLAUDE_DREAM_DB": str(database),
           "DREAM_MEMORY_ROOT": str(directory / "memory"), "PATH": "/usr/bin:/bin"}
    process_env = {**os.environ, **env, "PATH": os.environ["PATH"],
                   "CODEX_HOME": os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))}
    check = subprocess.run(launcher + ["recall", name + " project decisions", "--json"],
                           text=True, capture_output=True, check=True, env=process_env)
    if json.loads(check.stdout)["results"][0]["id"] != name:
        raise ValueError("synthetic recall unavailable")
    cmd = ["codex", "exec", "--ignore-user-config", "--ephemeral", "--skip-git-repo-check",
           "-C", str(directory), "-s", "read-only", "--json", "-m", model,
           "-c", 'model_reasoning_effort="medium"', "-c", 'features.hooks=false',
           "-c", 'shell_environment_policy.inherit="none"', "-c", "shell_environment_policy.set={" +
           ", ".join(k + "=" + json.dumps(v) for k,v in env.items()) + "}"]
    if channel == "mcp":
        cmd += ["-c", "mcp_servers.dream.required=true", "-c", "mcp_servers.dream.command=" + json.dumps(launcher[0]),
                "-c", "mcp_servers.dream.args=" + json.dumps(launcher[1:] + ["mcp", "serve"])]
    run = subprocess.run(cmd + [prompt], capture_output=True, text=True, timeout=150,
                         stdin=subprocess.DEVNULL, env=process_env)
    events = [json.loads(line) for line in run.stdout.splitlines() if line.startswith("{")]
    if run.returncode:
        raise RuntimeError(next((e.get("message", "")[:300] for e in events if e["type"] == "error"),
                                run.stderr[-250:]))
    result = observation(events, name, channel)
    if not result["calls"]:
        result["event_types"] = [e["item"]["type"] for e in events if e["type"] == "item.completed"]
    return result


def run(channel, index, model):
    if is_paused():
        raise ValueError("Dream paused")
    with tempfile.TemporaryDirectory(prefix="dream-probe-") as temp:
        directory = Path(temp)
        (directory / "config.toml").write_text(
            f'[storage]\ndb_path = "{temp}/synthetic.db"\nmemory_root = "{temp}/memory"\n')
        conn = open_db(directory / "synthetic.db")
        _ensure_documents(conn, [dict(id=name, text=name + ". " + fact, source_kind="approved_memory",
                                      trust_level="user_approved", source_path=name + ".md")
                                 for name, _, fact in PROBES])
        conn.close()
        return session(directory, channel, index, model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--channel", choices=["mcp", "cli"], required=True)
    parser.add_argument("--index", type=int, choices=range(len(PROBES)), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(ROOT):
        parser.error("choose a new path outside the repository")
    write_private_json(args.output, run(args.channel, args.index, args.model))
