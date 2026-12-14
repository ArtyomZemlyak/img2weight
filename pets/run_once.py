"""Run once, from an empty directory. Keep only the final text and event types."""
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import argparse
import os

base = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("provider", choices=("astra","antigravity"))
parser.add_argument("--agy", help="Path to Antigravity CLI")
opts = parser.parse_args()
root = base / opts.provider
model = "gpt-6.3-astra"
disabled = ("shell_tool unified_exec shell_snapshot apps plugins browser_use "
            "computer_use image_generation view_image memories hooks multi_agent").split()
args = ["codex", "exec", "--ephemeral", "--ignore-user-config", "--skip-git-repo-check",
        "--sandbox", "read-only", "-c", 'approval_policy="never"', "-c", 'web_search="disabled"',
        "-c", "project_doc_max_bytes=0", "-c", 'model_reasoning_effort="high"',
        "--model", model, "--json"]
for feature in disabled:
    args.extend(["--disable", feature])


def now():
    return datetime.now().astimezone().isoformat()


def sha(name):
    return hashlib.sha256((base / name).read_bytes()).hexdigest()


def run():
    assert not (root / "answer.txt").exists()
    files = ("prompt.txt", "protocol.md", "run_once.py", "antigravity/settings.json", "data.py")
    hashes = {name: sha(name) for name in files}
    prompt = (base / "prompt.txt").read_bytes()
    if opts.provider == "antigravity":
        proxy = os.environ["AG_LS_PROXY"]
        os.environ.update(HTTP_PROXY=proxy, HTTPS_PROXY=proxy, NO_PROXY="localhost,127.0.0.1")
        command = [opts.agy or "agy", "--settings", str(root / "settings.json"),
                   "--disable-slash-commands", "--print-timeout", "0s", "--print", prompt.decode()]
    with tempfile.TemporaryDirectory() as work:
        assert not list(Path(work).iterdir())
        with (root / "started.txt").open("x", encoding="utf-8") as f:
            print(now(), json.dumps(hashes, indent=2), sep="\n", file=f)
        print(now(), opts.provider, flush=True)
        if opts.provider == "antigravity":
            result = subprocess.run(command, cwd=work, stdout=subprocess.PIPE,
                                    stdin=subprocess.DEVNULL, check=True)
            data = result.stdout
            with (root / "answer.txt").open("xb") as f:
                f.write(data)
            report = dict(finished=now(), exit_code=result.returncode, bytes=len(data),
                          answer_sha256=sha("antigravity/answer.txt"))
            (root / "audit.json").write_text(json.dumps(report, indent=2))
            print(report)
            return
        events = Counter()
        items = Counter()
        answers = []
        with subprocess.Popen(args + ["-"], cwd=work, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE) as proc:
            proc.stdin.write(prompt)
            proc.stdin.close()
            for line in proc.stdout:
                event = json.loads(line)
                tag = event["type"]
                events[tag] += 1
                item = event.get("item", {})
                kind = item.get("type")
                if kind:
                    if kind not in ("reasoning", "agent_message"):
                        proc.kill()
                        raise RuntimeError(f"Disqualified item: {kind}")
                    if tag == "item.completed":
                        items[kind] += 1
                        if kind == "agent_message":
                            answers.append(item["text"])
                if tag in ("error", "turn.failed"):
                    print(now(), event.get("message", event.get("error")), flush=True)
            status = proc.wait()
    report = dict(model=model, finished=now(), exit_code=status,
                  events=events, completed_items=items, files_unchanged=all(
                      sha(k) == v for k, v in hashes.items()))
    if len(answers) == 1:
        with (root / "answer.txt").open("xb") as f:
            f.write(answers[0].encode("utf-8"))
        report["answer_sha256"] = sha("astra/answer.txt")
    print(report)
    (root / "audit.json").write_text(json.dumps(report, indent=2))
    assert status == 0 and events["turn.completed"] == events["turn.started"] == 1
    assert len(answers) == 1 and report["files_unchanged"] and not events["turn.failed"]


if __name__ == "__main__":
    run()
