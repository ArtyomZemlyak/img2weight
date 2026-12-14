"""Run once, from an empty directory. Keep only the final text and event types."""
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parent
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
    return hashlib.sha256((root / name).read_bytes()).hexdigest()


def run():
    assert not (root / "answer.txt").exists()
    files = ("prompt.txt", "verify.py", "protocol.md", "run_once.py")
    hashes = {name: sha(name) for name in files}
    for name in files[:2]:
        assert hashes[name] == sha("../blind/" + name)
    prompt = (root / "prompt.txt").read_bytes()
    with tempfile.TemporaryDirectory() as work:
        assert not list(Path(work).iterdir())
        with (root / "started.txt").open("x", encoding="utf-8") as f:
            print(now(), json.dumps(hashes, indent=2), sep="\n", file=f)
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
        report["answer_sha256"] = sha("answer.txt")
    print(report)
    (root / "audit.json").write_text(json.dumps(report, indent=2))
    assert status == 0 and events["turn.completed"] == events["turn.started"] == 1
    assert len(answers) == 1 and report["files_unchanged"] and not events["turn.failed"]


if __name__ == "__main__":
    run()
