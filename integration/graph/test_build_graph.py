"""Integration test for agent/graph.py: build the real workflow graph, check its shape, and document it.

build_graph() is wired exactly like in agent/cli.py: real settings from .env, real Redis recorder, real LLM
client, real Workspace and GitHubClient. Compiling a graph calls none of them, so nothing is cloned,
pushed or generated; the only network call is GitHubClient reading your repo's metadata.

The test writes integration/graph/graph.md: the diagram (Mermaid), a table of the stages with the Nodes method
behind each one, and a table of the decisions with the source of each routing function. The file is
overwritten on every run; open it in GitHub or in VS Code (Markdown preview).

Run by hand from the project root:

    python -m pytest integration/graph -v -s
"""
import inspect
import re
import textwrap
from collections import defaultdict, deque
from pathlib import Path

import pytest

from agent.github_client import GitHubClient
from agent.graph import build_graph
from agent.nodes import Deps, Nodes
from agent.workspace import Workspace

DIAGRAM_FILE = Path(__file__).parent / "graph.md"

# stage in the graph -> (Nodes method in agent/nodes.py that runs it, what it does)
STAGES = {
    "intake": ("intake", ("Reads the GitHub issue, refuses untrusted authors, parses the acceptance criteria, "
                          "creates the branch.")),
    "plan": ("plan", ("Finds the relevant code (stuff, RAG or agentic search) and asks the planner model for an "
                      "approach and the files to change.")),
    "write_tests": ("write_tests", ("Asks the model for pytest tests, one marked test per acceptance criterion, "
                                    "written before any code.")),
    "code": ("code", ("Asks the coder model to change files under app/ until the tests pass. Runs again on every "
                      "retry, together with the failure feedback.")),
    "checks": ("run_checks", "Runs ruff, bandit, pytest and the acceptance-criteria coverage check."),
    "review": ("review", "Asks the reviewer model to judge the diff against the ticket."),
    "publish": ("publish", ("Commits, pushes, opens the pull request, sets the status; optionally waits for CI "
                            "and merges.")),
    "fail": ("fail", "Comments on the issue with the reason and sets the label ai-failed."),
}

# every arrow: (source, target) -> label. An empty label means "always happens"; a text means "a decision".
EDGES = {
    ("__start__", "intake"): "",
    ("intake", "plan"): "criteria found",
    ("intake", "fail"): "no criteria or untrusted author",
    ("plan", "write_tests"): "",
    ("write_tests", "code"): "every criterion has a test",
    ("write_tests", "fail"): "a criterion has no test",
    ("code", "checks"): "",
    ("checks", "review"): "all checks passed",
    ("checks", "code"): "checks failed - retry",
    ("checks", "fail"): "checks failed - attempts used up",
    ("review", "publish"): "approved",
    ("review", "code"): "rejected - retry",
    ("review", "fail"): "rejected - attempts used up",
    ("review", "__end__"): "approved in dry run",
    ("publish", "__end__"): "",
    ("fail", "__end__"): "",
}
EXPECTED_NODES = {"__start__", "__end__", *STAGES}


def step(title: str) -> None:
    print(f"\n=== {title}")


def wired_function(spec) -> str | None:
    """Name of the Nodes method a graph node really calls (read from the wiring), if LangGraph allows."""
    func = getattr(getattr(spec, "runnable", None), "func", None)
    if isinstance(getattr(func, "__self__", None), Nodes):        # a bound method: Nodes(d).intake
        return func.__name__
    names = getattr(getattr(func, "__code__", None), "co_names", ())
    return names[1] if len(names) >= 2 and names[0] in ("nodes", "n") else None


def routing_function(builder, source: str):
    """The router that decides where to go after `source`, if LangGraph allows to reach it."""
    for branch in builder.branches.get(source, {}).values():
        return getattr(branch.path, "func", None)
    return None


def annotate(mermaid: str) -> str:
    """Put the function name into every stage box and the decision text onto every dotted arrow."""
    for stage, (function, _) in STAGES.items():
        box = f"\t{stage}({stage})"
        assert box in mermaid, f"stage box not found in the diagram: {stage}"
        mermaid = mermaid.replace(box, f'\t{stage}("<b>{stage}</b><br/>Nodes.{function}()")')

    def relabel(match: re.Match) -> str:
        source, target = match.group(1), match.group(3)
        label = EDGES[(source, target)]
        return f"\t{source} -. &nbsp;{label}&nbsp; .-> {target};"

    return re.sub(r"^\t(\S+) -\.(.*?)-> (\S+);$", relabel, mermaid, flags=re.MULTILINE)


# ----------------------------------------------------------------------------- setup / cleanup
@pytest.fixture
def github(settings, services_ready):
    """The real GitHub connector. Skipped (not failed) when .env has no usable token or repo."""
    if not settings.github_token or "/" not in settings.target_repo:
        pytest.skip("GITHUB_TOKEN and TARGET_REPO are not set in .env")
    try:
        return GitHubClient(settings.github_token, settings.target_repo, settings.base_branch)
    except Exception as exc:        # noqa: BLE001 - bad token, no network, repo not found...
        pytest.skip(f"cannot reach GitHub repo {settings.target_repo}: {exc}")


@pytest.fixture
def deps(settings, llm, recorder, github, run_id):
    """The same Deps object cli.execute_run builds. The workspace folder is never created: nothing runs."""
    ws = Workspace(Path(settings.workspace_dir) / run_id, settings.target_repo, settings.github_token,
                   settings.base_branch, settings.sandbox, settings.sandbox_image)
    return Deps(settings, llm, ws, github, recorder, index=None, dry_run=False)
    # cleanup: nothing to remove here; the Redis run record is deleted by the redis_client fixture


# ------------------------------------------------------------------------------------- the test
def test_workflow_graph_has_the_expected_shape_and_can_be_drawn(deps):
    step("1. build_graph compiles with the real dependencies")
    compiled = build_graph(deps)
    drawable = compiled.get_graph()            # LangGraph's description of the graph, for drawing and inspection

    step("2. the nodes are exactly the stages of the workflow")
    names = set(drawable.nodes)
    print("  " + ", ".join(sorted(names)))
    assert names == EXPECTED_NODES

    step("3. every stage is backed by a real method of agent.nodes.Nodes")
    for stage, (function, _) in STAGES.items():
        wired = wired_function(compiled.builder.nodes[stage])
        print(f"  {stage:12} -> Nodes.{function}()" + ("" if wired else "   (wiring not readable here)"))
        assert callable(getattr(Nodes, function, None)), f"Nodes.{function} does not exist"
        assert wired in (None, function), f"graph node {stage!r} calls Nodes.{wired}, documentation says {function}"
    instances = {getattr(getattr(compiled.builder.nodes[stage].runnable, "func", None), "__self__", None)
                 for stage in STAGES}
    instances.discard(None)
    assert len(instances) <= 1, "build_graph should bind one Nodes instance, not one per node"
    print(f"  Nodes instances behind the stages: {len(instances) or 'not readable here'}")

    step("4. the edges are exactly the expected arrows, and every decision has an explanation")
    edges = {(e.source, e.target): e.conditional for e in drawable.edges}
    for (src, dst), conditional in sorted(edges.items()):
        print(f"  {src:12} {'-.->' if conditional else '--->'} {dst:12} {EDGES.get((src, dst), '???')}")
    assert set(edges) == set(EDGES), f"missing: {set(EDGES) - set(edges)}  unexpected: {set(edges) - set(EDGES)}"
    assert all(EDGES[edge] for edge, conditional in edges.items() if conditional)     # dotted arrow => has a text

    step("5. structural rules: no orphan stage, no dead end, retries always go through `code`")
    forward, backward = defaultdict(set), defaultdict(set)
    for src, dst in edges:
        forward[src].add(dst)
        backward[dst].add(src)

    def reach(start: str, graph: dict) -> set:
        seen, todo = {start}, deque([start])
        while todo:
            for nxt in graph[todo.popleft()]:
                if nxt not in seen:
                    seen.add(nxt)
                    todo.append(nxt)
        return seen

    assert reach("__start__", forward) == EXPECTED_NODES          # every stage can be reached from the start
    assert reach("__end__", backward) == EXPECTED_NODES           # and every stage can reach the end
    # the only arrows INTO code: the first pass and the two retry loops
    assert backward["code"] == {"write_tests", "checks", "review"}
    assert {n for n in names if "fail" in forward[n]} == {"intake", "write_tests", "checks", "review"}

    step("6. the documentation is written as Markdown (Mermaid diagram + tables + routing source)")
    mermaid = annotate(drawable.draw_mermaid().strip())
    rows = "\n".join(f"| `{stage}` | `Nodes.{fn}()` | {text} |" for stage, (fn, text) in STAGES.items())
    decisions, sources = [], []
    for source in ("intake", "write_tests", "checks", "review"):
        router = routing_function(compiled.builder, source)
        router_name = router.__name__ if router else "(not readable in this LangGraph version)"
        for (src, dst), label in EDGES.items():
            if src == source:
                decisions.append(f"| `{source}` | `{router_name}` | {label} | `{dst}` |")
        if router:
            sources.append(f"### After `{source}`: `{router_name}`\n\n```python\n"
                           f"{textwrap.dedent(inspect.getsource(router)).strip()}\n```\n")
    DIAGRAM_FILE.write_text(
        "# Agent workflow\n\n"
        "Generated by `integration/graph/test_build_graph.py` from the real `build_graph()`. "
        "Do not edit by hand; run the test to refresh it.\n\n"
        "Solid arrows always happen. Dotted arrows are decisions; the text says when each one is taken.\n\n"
        f"```mermaid\n{mermaid}\n```\n\n"
        "## Stages\n\n| Stage | Method (agent/nodes.py) | What it does |\n|---|---|---|\n" + rows + "\n\n"
        "## Decisions\n\n| After stage | Routing function (agent/graph.py) | Condition | Goes to |\n|---|---|---|---|\n"
        + "\n".join(decisions) + "\n\n## Routing functions\n\n" + "\n".join(sources))
    print(f"  written: {DIAGRAM_FILE}")
    written = DIAGRAM_FILE.read_text()
    assert written.count("```mermaid") == 1 and "Nodes.run_checks()" in written
    assert "every criterion has a test" in written                  # the dotted arrows carry their explanation
