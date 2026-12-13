"""Command line entry points: run, watch, bench, seed."""
import argparse
import dataclasses
import time
import traceback
import uuid
from pathlib import Path

from agent.config import RETRIEVAL_MODES, Settings, load_settings
from agent.doctor import Doctor
from agent.github_client import GitHubClient
from agent.graph import build_graph
from agent.llm import LLM, BudgetExceeded, ContextOverflow
from agent.metrics import RunRecorder, get_redis
from agent.nodes import Deps
from agent.rag import RepoIndex
from agent.security import Security
from agent.workspace import Workspace

SUCCESS = {"ready", "pr_open", "merged"}


def execute_run(settings: Settings, issue_number: int, dry_run: bool = False) -> dict:
    run_id = f"{int(time.time())}-{issue_number}-{uuid.uuid4().hex[:4]}"
    r = get_redis(settings.redis_url)
    rec = RunRecorder(r, run_id, model=settings.coder_model, reviewer=settings.reviewer_model,
                      issue=issue_number, retrieval=settings.retrieval, dry_run=int(dry_run))
    llm = LLM(settings, rec, cache=r)
    gh = GitHubClient(settings.github_token, settings.target_repo, settings.base_branch)
    ws = Workspace(Path(settings.workspace_dir) / run_id, settings.target_repo, settings.github_token,
                   settings.base_branch, settings.sandbox, settings.sandbox_image)
    print(f"[{run_id}] cloning {settings.target_repo} ...")
    ws.clone()

    index = None
    if settings.retrieval in ("rag", "agentic"):
        with rec.stage("index"):
            index = RepoIndex(settings.chroma_dir, llm, ws)
            index.build(ws.head_sha())

    deps = Deps(settings, llm, ws, gh, rec, index, dry_run)
    final_reason = ""
    state: dict = {"issue_number": issue_number}
    try:
        state = build_graph(deps).invoke({"issue_number": issue_number}, config={"recursion_limit": 60})
        outcome = "ready" if (dry_run and state.get("review", {}).get("approved")) else state.get("status", "failed")
        if state.get("status") == "failed":
            outcome = "failed"
        rec.set(attempts=state.get("attempts", 0), first_pass=int(outcome in SUCCESS and state.get("attempts") == 1),
                pr_url=state.get("pr_url", ""))
        final_reason = state.get("failure_reason", "") if outcome not in SUCCESS else ""
        rec.finish(outcome, final_reason)
    except Exception as exc:  # noqa: BLE001 - we want every crash recorded, whatever it is
        traceback.print_exc()
        reason = ("budget" if isinstance(exc, BudgetExceeded) else
                  "context_overflow" if isinstance(exc, ContextOverflow) else "exception")
        rec.audit("run_aborted", reason=reason, error=Security.redact(str(exc), (settings.github_token,))[:300])
        final_reason = reason
        rec.finish("failed", reason)
        if not dry_run:
            try:
                message = Security.redact(f"{type(exc).__name__}: {str(exc)[:300]}", (settings.github_token,))
                gh.comment(issue_number, f"The agent stopped (reason: `{reason}`): `{message}`")
                gh.swap_labels(issue_number, ["ai-in-progress"], ["ai-failed"])
            except Exception:  # noqa: BLE001, S110  (best effort: the run already failed)
                pass
        outcome = "failed"
    why = f"  (reason: {final_reason})" if final_reason else ""
    print(f"[{run_id}] issue #{issue_number}: {outcome}{why}  {state.get('pr_url', '')}")
    return {"outcome": outcome, **state}


def cmd_run(a) -> None:
    s = load_settings()
    if a.retrieval:
        s = dataclasses.replace(s, retrieval=a.retrieval)
    execute_run(s, a.issue, dry_run=a.dry_run)


def cmd_watch(a) -> None:
    s = load_settings()
    gh = GitHubClient(s.github_token, s.target_repo, s.base_branch)
    gh.ensure_label("ai-ready", "0e8a16")
    print(f"Watching {s.target_repo} for issues labelled 'ai-ready' every {a.interval}s (Ctrl+C to stop)")
    while True:
        for issue in gh.ready_issues():
            execute_run(s, issue.number)
        time.sleep(a.interval)


def cmd_bench(a) -> None:
    """Run the same issues against several models and retrieval modes, dry-run, to compare them in Grafana."""
    base = load_settings()
    modes = [m.strip() for m in a.retrieval.split(",")] if a.retrieval else [base.retrieval]
    for model in a.models.split(","):
        for mode in modes:
            # the response cache is switched off on purpose: a cache would hide the run-to-run variance
            s = dataclasses.replace(base, coder_model=model.strip(), planner_model=model.strip(),
                                    retrieval=mode, cache_llm=False)
            for _ in range(a.repeat):
                for n in [int(x) for x in a.issues.split(",")]:
                    print(f"\n=== model={model} retrieval={mode} issue=#{n} ===")
                    execute_run(s, n, dry_run=True)


def cmd_doctor(a) -> None:
    raise SystemExit(0 if Doctor(load_settings()).run() else 1)


def cmd_seed(a) -> None:
    s = load_settings()
    gh = GitHubClient(s.github_token, s.target_repo, s.base_branch)
    if a.ready:
        gh.ensure_label("ai-ready", "0e8a16")
    for path in sorted(Path(a.dir).glob("*.md")):
        text = path.read_text().strip()
        title_line, _, body = text.partition("\n")
        issue = gh.repo.create_issue(title=title_line.removeprefix("Title:").strip(), body=body.strip(),
                                     labels=["ai-ready"] if a.ready else [])
        print(f"created #{issue.number}: {issue.title}")


def main() -> None:
    p = argparse.ArgumentParser(prog="agent")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="work one ticket")
    r.add_argument("--issue", type=int, required=True)
    r.add_argument("--dry-run", action="store_true", help="stop after review; no PR, no GitHub writes")
    r.add_argument("--retrieval", choices=RETRIEVAL_MODES, help="stuff | rag | agentic (default: RETRIEVAL in .env)")
    r.set_defaults(fn=cmd_run)

    w = sub.add_parser("watch", help="poll for issues labelled ai-ready")
    w.add_argument("--interval", type=int, default=60)
    w.set_defaults(fn=cmd_watch)

    b = sub.add_parser("bench", help="compare models on the same tickets (dry-run)")
    b.add_argument("--models", required=True, help="comma separated Ollama tags")
    b.add_argument("--issues", required=True, help="comma separated issue numbers")
    b.add_argument("--repeat", type=int, default=1)
    b.add_argument("--retrieval", help="comma separated modes to compare, e.g. stuff,rag,agentic")
    b.set_defaults(fn=cmd_bench)

    dr = sub.add_parser("doctor", help="check that Ollama, models, Redis, GitHub and git are ready")
    dr.set_defaults(fn=cmd_doctor)

    sd = sub.add_parser("seed", help="create the demo issues in the target repo")
    sd.add_argument("--dir", default="target-repo/issues")
    sd.add_argument("--ready", action="store_true", help="label them ai-ready (watch mode will pick them up)")
    sd.set_defaults(fn=cmd_seed)

    args = p.parse_args()
    args.fn(args)
