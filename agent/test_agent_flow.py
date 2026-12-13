"""Test the whole workflow WITHOUT a real model or GitHub.

A scripted fake model plays the planner, test-writer, coder and reviewer. It deliberately
writes a wrong implementation first and gets rejected once by the reviewer, so we can watch
the loops in the graph do their job. Run with:  pytest -q
"""
import dataclasses
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import fakeredis
import pytest

from agent.config import load_settings
from agent.doctor import Doctor
from agent.graph import build_graph
from agent.llm import LLM, BudgetExceeded, ContextOverflow
from agent.metrics import RunRecorder
from agent.nodes import Deps, FilesOut, Nodes, Plan, Review
from agent.security import PolicyViolation
from agent.workspace import Workspace

TARGET = Path(__file__).resolve().parent / "fixtures" / "baseline_repo"

ISSUE_BODY = """Fetch one item.

## Acceptance criteria
- [ ] GET /items/{id} returns the item with status 200
- [ ] GET /items/{id} returns 404 when missing
- [ ] GET /items/{id} returns 422 for a non-integer id
"""

TESTS = '''import pytest


@pytest.mark.ac("AC-1")
def test_existing(client):
    client.post("/items", json={"name": "bolt", "quantity": 1, "price": 1.0})
    response = client.get("/items/1")
    assert response.status_code == 200
    assert response.json()["name"] == "bolt"


@pytest.mark.ac("AC-2")
def test_missing(client):
    assert client.get("/items/99").status_code == 404


@pytest.mark.ac("AC-3")
def test_bad_id(client):
    assert client.get("/items/abc").status_code == 422
'''

MAIN_BASE = (TARGET / "app/main.py").read_text()
MAIN_BUGGY = MAIN_BASE + '''

@app.get("/items/{item_id}", response_model=Item)
def get_item(item_id: int) -> Item:
    return store.get(item_id)
'''
MAIN_FIXED = MAIN_BASE.replace("from fastapi import FastAPI", "from fastapi import FastAPI, HTTPException") + '''

@app.get("/items/{item_id}", response_model=Item)
def get_item(item_id: int) -> Item:
    item = store.get(item_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Item not found")
    return item
'''


class ScriptedLLM:
    def __init__(self):
        self.coder_calls = 0
        self.reviews = 0
        self.coder_models = []
        self.tool_results = []

    def ask(self, model, system, user, schema, stage="other", retries=2):
        if schema is Plan:
            return Plan(approach="Add a GET route that looks the item up.", files_to_modify=["app/main.py"])
        if schema is Review:
            self.reviews += 1
            if self.reviews == 1:
                return Review(approved=False, summary="Needs work",
                              blocking_comments=["Please double check the 404 body is helpful."])
            return Review(approved=True, summary="Looks correct and covers every criterion.", blocking_comments=[])
        assert schema is FilesOut
        if "pytest tests" in system:
            return FilesOut(files=[{"path": "tests/test_issue_1.py", "content": TESTS}])
        self.coder_calls += 1
        self.coder_models.append(model)
        content = MAIN_BUGGY if self.coder_calls == 1 else MAIN_FIXED
        return FilesOut(files=[{"path": "app/main.py", "content": content}])

    def ask_with_tools(self, model, system, user, tools, schema, stage="other", max_steps=6, retries=2):
        registry = {fn.__name__: fn for fn in tools}
        self.tool_results.append(registry["read_file"]("app/main.py"))      # the "model" reads a file
        self.tool_results.append(registry["read_file"]("../etc/passwd"))    # ...and tries something silly
        return self.ask(model, system, user, schema, stage)


class FakeGitHub:
    def __init__(self, author="o"):
        self.statuses, self.comments, self.merged, self.author = [], [], False, author

    def get_issue(self, n):
        return SimpleNamespace(number=n, title="Get a single item by id", body=ISSUE_BODY,
                               user=SimpleNamespace(login=self.author))

    def swap_labels(self, *a, **k): ...
    def comment(self, n, text): self.comments.append(text)
    def open_pr(self, branch, title, body): return SimpleNamespace(html_url="https://example/pr/1")
    def set_status(self, sha, state, desc, context="ai-review/approved"): self.statuses.append((state, desc))
    def wait_for_ci(self, sha, timeout): return True, "all checks green"
    def merge(self, pr): self.merged = True; return True, "merged"


@pytest.fixture
def deps(tmp_path):
    remote = tmp_path / "remote.git"
    seed = tmp_path / "seed"
    shutil.copytree(TARGET, seed, ignore=shutil.ignore_patterns(".git"))
    for cmd in (["init", "-q", "-b", "master"], ["add", "-A"],
                ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init"]):
        subprocess.run(["git", *cmd], cwd=seed, check=True)
    subprocess.run(["git", "clone", "-q", "--bare", str(seed), str(remote)], check=True)

    ws = Workspace(tmp_path / "ws", "o/r", "token", "master")
    subprocess.run(["git", "clone", "-q", str(remote), str(ws.root)], check=True)   # stands in for ws.clone()
    ws.git("config", "user.name", "t"); ws.git("config", "user.email", "t@t")

    settings = dataclasses.replace(load_settings(), target_repo="o/r", allowed_authors=("o",), max_attempts=5)
    rec = RunRecorder(fakeredis.FakeRedis(decode_responses=True), "run-1", model="fake", retrieval="stuff")
    return Deps(settings, ScriptedLLM(), ws, FakeGitHub(), rec, index=None, dry_run=False), tmp_path


def test_acceptance_criteria_parser():
    acs = Nodes.parse_acceptance_criteria(ISSUE_BODY.replace("\n", "\r\n"))
    assert [a["id"] for a in acs] == ["AC-1", "AC-2", "AC-3"]
    assert Nodes.parse_acceptance_criteria("no section here") == []


def test_full_flow_loops_then_publishes(deps):
    d, _ = deps
    final = build_graph(d).invoke({"issue_number": 1})
    assert final["status"] == "pr_open"
    assert final["attempts"] == 3                     # 1: buggy (checks fail) 2: fixed (review rejects) 3: approved
    assert (final["checks"]["ac"]["total"], final["checks"]["ac"]["passed"]) == (3, 3)
    assert d.github.statuses[-1][0] == "success"
    assert (d.workspace.root / ".ac/issue-1.json").exists()
    # the branch really reached the "remote"
    assert "refs/heads/ai/issue-1-get-a-single-item-by-id" in d.workspace.git("ls-remote", "origin")


def test_auto_merge(deps):
    d, _ = deps
    d.settings = dataclasses.replace(d.settings, auto_merge=True)
    final = build_graph(d).invoke({"issue_number": 1})
    assert final["status"] == "merged" and d.github.merged


def test_gives_up_after_max_attempts(deps):
    d, _ = deps
    d.settings = dataclasses.replace(d.settings, max_attempts=1)
    final = build_graph(d).invoke({"issue_number": 1})
    assert final["status"] == "failed" and final["failure_reason"] == "tests"
    assert "could not complete" in d.github.comments[-1]


def test_agent_cannot_write_outside_allowed_folders(deps):
    d, _ = deps
    from agent.workspace import PathNotAllowed
    with pytest.raises(PathNotAllowed):
        d.workspace.write_files([{"path": ".github/workflows/ci.yml", "content": "x"}], ("app/",))
    with pytest.raises(PathNotAllowed):
        d.workspace.write_files([{"path": "app/../../etc/passwd", "content": "x"}], ("app/",))


# ----------------------------- security controls ---------------------------------
def test_untrusted_issue_author_is_ignored_silently(deps):
    d, _ = deps
    d.github = FakeGitHub(author="mallory")
    final = build_graph(d).invoke({"issue_number": 1})
    assert final["status"] == "failed" and final["failure_reason"] == "untrusted_author"
    assert d.llm.coder_calls == 0 and d.github.comments == []          # no model call, no public reaction
    events = [e[1]["event"] for e in d.recorder.redis.xrange("audit")]
    assert "untrusted_author_refused" in events


@pytest.mark.parametrize("code", [
    "import subprocess\nsubprocess.run(['ls'])\n",
    "from urllib.request import urlopen\n",
    "x = eval('1+1')\n",
    "def broken(:\n    pass\n",
    "TOKEN = 'ghp_" + "a" * 36 + "'\n",
])
def test_policy_blocks_dangerous_or_broken_code(deps, code):
    d, _ = deps
    with pytest.raises(PolicyViolation):
        d.workspace.write_files([{"path": "app/evil.py", "content": code}], ("app/",))
    assert not (d.workspace.root / "app/evil.py").exists()                 # nothing half-written


def test_agentic_retrieval_uses_read_only_tools(deps):
    d, _ = deps
    d.settings = dataclasses.replace(d.settings, retrieval="agentic")
    final = build_graph(d).invoke({"issue_number": 1})
    assert "create_item" in final["context"]                       # what the tool read reached the prompt
    assert d.llm.tool_results[1] == "file not found"               # path traversal is refused
    assert final["status"] == "pr_open"


def test_escalation_to_stronger_model_after_failed_attempts(deps):
    d, _ = deps
    d.settings = dataclasses.replace(d.settings, escalation_model="big-model", escalate_after=3)
    build_graph(d).invoke({"issue_number": 1})
    assert d.llm.coder_models == ["qwen3-coder:30b", "qwen3-coder:30b", "big-model"]


# ------------------------- token and context economics ---------------------------
class FakeResp:
    def __init__(self, content, tin=100, tout=50):
        self.message = SimpleNamespace(content=content, tool_calls=None)
        self.prompt_eval_count, self.eval_count, self.eval_duration = tin, tout, 1_000_000_000


def make_llm(settings, handler):
    rec = RunRecorder(fakeredis.FakeRedis(decode_responses=True), "r1", model="m", retrieval="stuff")
    llm = LLM(settings, rec, cache=rec.redis)
    llm.ollama_client = SimpleNamespace(chat=handler)
    return llm, rec


def test_token_budget_stops_a_runaway_ticket():
    settings = dataclasses.replace(load_settings(), max_run_tokens=200)
    llm, rec = make_llm(settings, lambda **kw: FakeResp(Review(approved=True, summary="ok", blocking_comments=[]).model_dump_json()))
    llm.ask("m", "sys", "user", Review, stage="review")           # uses 150 of 200
    llm.ask("m", "sys", "user2", Review, stage="review")          # now at 300 -> over budget
    with pytest.raises(BudgetExceeded):
        llm.ask("m", "sys", "user3", Review, stage="review")
    assert int(rec.redis.hget("run:r1", "tin_review")) == 200         # tokens are tracked per stage


def test_prompt_that_cannot_fit_is_refused_before_calling_the_model():
    settings = dataclasses.replace(load_settings(), num_ctx=4096)
    llm, _ = make_llm(settings, lambda **kw: pytest.fail("the model must not be called"))
    with pytest.raises(ContextOverflow):
        llm.ask("m", "sys", "x" * 30000, Review, stage="code")


def test_suspected_truncation_is_flagged():
    settings = dataclasses.replace(load_settings(), num_ctx=4096)
    llm, rec = make_llm(settings, lambda **kw: FakeResp(Review(approved=True, summary="ok", blocking_comments=[]).model_dump_json(), tin=4096))
    llm.ask("m", "sys", "short", Review, stage="review")
    assert rec.redis.hget("run:r1", "ctx_near_limit") == "1"
    assert "context_truncation_suspected" in [e[1]["event"] for e in rec.redis.xrange("audit")]


def test_response_cache_avoids_a_second_model_call():
    calls = []
    settings = dataclasses.replace(load_settings(), cache_llm=True)

    def handler(**kw):
        calls.append(1)
        return FakeResp(Review(approved=True, summary="ok", blocking_comments=[]).model_dump_json())

    llm, rec = make_llm(settings, handler)
    llm.ask("m", "sys", "same prompt", Review, stage="review")
    llm.ask("m", "sys", "same prompt", Review, stage="review")
    assert len(calls) == 1 and rec.redis.hget("run:r1", "cache_hits") == "1"


def test_tool_loop_is_bounded_and_runs_tools():
    seen = []

    def read_file(path: str) -> str:
        """Read a file.

        Args:
            path: file path
        """
        seen.append(path)
        return "content"

    def handler(**kw):
        if "tools" in kw:       # the model asks for the tool forever
            r = FakeResp("")
            r.message.tool_calls = [SimpleNamespace(function=SimpleNamespace(name="read_file", arguments={"path": "a.py"}))]
            return r
        return FakeResp(Plan(approach="done", files_to_modify=[]).model_dump_json())

    llm, rec = make_llm(load_settings(), handler)
    plan_out = llm.ask_with_tools("m", "sys", "user", [read_file], Plan, stage="plan", max_steps=3)
    assert plan_out.approach == "done" and len(seen) == 3          # cap respected, then a final answer
    assert [e[1]["event"] for e in rec.redis.xrange("audit")].count("tool_call") == 3


def test_compact_pytest_keeps_the_signal():
    raw = "\n".join(["noise"] * 200 + ["____ test_x ____", "E   assert 500 == 404",
                                       "FAILED tests/test_issue_1.py::test_x - assert 500 == 404", "1 failed, 2 passed in 0.1s"])
    compact = Workspace.compact_pytest(raw)
    assert "assert 500 == 404" in compact and "noise" not in compact and len(compact) < 300


# ------------------------------- sandbox and doctor -------------------------------
def test_docker_sandbox_command_has_no_network_and_no_secrets(deps):
    d, _ = deps
    d.workspace.sandbox, d.workspace.token = "docker", "supersecrettoken123"
    cmd = d.workspace._docker_command([__import__("sys").executable, "-m", "pytest", "-q"], "box1")
    joined = " ".join(cmd)
    assert cmd[:3] == ["docker", "run", "--rm"] and "--network none" in joined
    assert "--cap-drop ALL" in joined and "--memory 2g" in joined
    assert "supersecrettoken123" not in joined                      # the token never reaches the container
    assert cmd[-4:] == ["python", "-m", "pytest", "-q"]            # host python path replaced by the image's


def test_doctor_reports_missing_models_and_passes_when_ready(capsys):
    settings = dataclasses.replace(load_settings(), github_token="t", target_repo="o/r",
                                   coder_model="coder:1b", planner_model="coder:1b", reviewer_model="rev:1b",
                                   embed_model="emb", escalation_model="", retrieval="rag")
    ollama_client = SimpleNamespace(list=lambda: SimpleNamespace(models=[SimpleNamespace(model="coder:1b")]))
    redis_client = SimpleNamespace(ping=lambda: True)
    github = SimpleNamespace(get_repo=lambda name: SimpleNamespace(get_branch=lambda b: SimpleNamespace(protected=True)))

    assert Doctor(settings, ollama_client, redis_client, github).run() is False
    out = capsys.readouterr().out
    assert "[FAIL] ollama" in out and "[ok] sandbox" in out
    assert "ollama pull rev:1b" in out and "ollama pull emb" in out

    ollama_client = SimpleNamespace(list=lambda: SimpleNamespace(models=[
        SimpleNamespace(model=m) for m in ("coder:1b", "rev:1b", "emb:latest")]))
    assert Doctor(settings, ollama_client, redis_client, github).run() is True
    assert "Everything looks ready." in capsys.readouterr().out


def test_doctor_checks_stand_alone():
    settings = dataclasses.replace(load_settings(), sandbox="none", github_token="", target_repo="")
    doctor = Doctor(settings)
    assert doctor.check_git()[0] is True                     # git is required to run this suite at all
    assert doctor.check_sandbox() == (True, "SANDBOX=none: checks run as local subprocesses (see the Security section)")
    assert doctor.check_github() == (False, "GITHUB_TOKEN and TARGET_REPO must be set in .env")

# ------------------------------- embedding cache ---------------------------------
def embed_llm(cache_llm=True, embed_model="emb-v1"):
    """An LLM whose Ollama client is a fake that records every embed call."""
    calls = []

    def fake_embed(model, input):
        calls.append((model, list(input)))
        return SimpleNamespace(embeddings=[[float(len(t)), 1.0] for t in input])   # "a" -> [1.0, 1.0]

    settings = dataclasses.replace(load_settings(), cache_llm=cache_llm, embed_model=embed_model)
    llm, rec = make_llm(settings, None)
    llm.ollama_client = SimpleNamespace(embed=fake_embed)
    return llm, rec, calls


def test_embed_cache_avoids_a_second_model_call():
    llm, rec, calls = embed_llm()
    first = llm.embed(["a", "bb"])
    second = llm.embed(["a", "bb"])
    assert first == second == [[1.0, 1.0], [2.0, 1.0]]
    assert len(calls) == 1 and rec.redis.hget("run:r1", "embed_cache_hits") == "2"


def test_embed_cache_sends_only_unseen_texts_and_keeps_order():
    llm, _, calls = embed_llm()
    llm.embed(["a", "bb"])
    vectors = llm.embed(["bb", "ccc", "a"])                  # "bb" and "a" are cached, "ccc" is new
    assert calls[1] == ("emb-v1", ["ccc"])
    assert vectors == [[2.0, 1.0], [3.0, 1.0], [1.0, 1.0]]   # still in the order that was asked


def test_embed_cache_is_separate_per_embedding_model():
    llm_v1, rec, calls = embed_llm(embed_model="emb-v1")
    llm_v1.embed(["a"])
    llm_v2 = LLM(dataclasses.replace(llm_v1.settings, embed_model="emb-v2"), rec, cache=rec.redis)
    llm_v2.ollama_client = llm_v1.ollama_client
    llm_v2.embed(["a"])                                       # same text, other model: must not be a cache hit
    assert [c[0] for c in calls] == ["emb-v1", "emb-v2"]


def test_embed_is_not_cached_when_cache_llm_is_off():
    llm, _, calls = embed_llm(cache_llm=False)
    llm.embed(["a"])
    llm.embed(["a"])
    assert len(calls) == 2
    assert llm.embed([]) == []                                # empty input never reaches the model