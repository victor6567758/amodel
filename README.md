# Building an Agentic Dev Flow with Local Models

This is both an article and a working project. You'll build a small team of AI agents that picks up a GitHub Issue, writes tests and code, reviews the result and opens a pull request. GitHub Actions checks it, and if you allow it, it gets merged into `master`.

The models run on your own machine with **Ollama**. The agent is a normal Python program built with **LangGraph**, and a **Grafana** dashboard lets you compare models.

You don't need to have built an agent before. You can:

- follow the tutorial from an empty machine to a merged pull request (section 5)
- read why each step works the way it does (section 6)
- take a tour of the code (section 7)

The article also covers context windows and token costs (section 8) and security (section 9).

---

## Contents

1. [The idea in one page](#1-the-idea-in-one-page)
2. [What "agentic" really means here](#2-what-agentic-really-means-here)
3. [The modern agentic techniques in this project](#3-the-modern-agentic-techniques-in-this-project)
4. [The moving parts](#4-the-moving-parts)
5. [Get it running: a step-by-step tutorial](#5-get-it-running-a-step-by-step-tutorial)
6. [Walkthrough: the life of one ticket](#6-walkthrough-the-life-of-one-ticket)
7. [Code tour: from the entry point, class by class](#7-code-tour-from-the-entry-point-class-by-class)
8. [Context windows and token economics](#8-context-windows-and-token-economics)
9. [Security](#9-security)
10. [Watching the agents: metrics and Grafana](#10-watching-the-agents-metrics-and-grafana)
11. [Comparing models and retrieval modes](#11-comparing-models-and-retrieval-modes)
12. [Testing the agent itself](#12-testing-the-agent-itself)
13. [How it will fail (and why that is fine)](#13-how-it-will-fail-and-why-that-is-fine)
14. [Limits and where to go next](#14-limits-and-where-to-go-next)
15. [Troubleshooting](#15-troubleshooting)
16. [Map of the repository](#16-map-of-the-repository)
17. [What has and has not been verified](#17-what-has-and-has-not-been-verified)
18. [References](#18-references)

---

## 1. The idea in one page

A good ticket says what someone wants and how we'll know it's done. That second part is the **acceptance criteria**, and everything here is built around it:

- Each criterion gets a number: `AC-1`, `AC-2` and so on.
- The agent writes at least one test for each number.
- A script checks that every criterion has a passing test, both on your machine and in GitHub Actions.
- The pull request lists all criteria, so a reviewer can see what was promised.

So "done" isn't a feeling. It's a checklist a machine can verify.

The journey of one ticket looks like this:

```
 GitHub Issue (with acceptance criteria)
        |
        v
   [ Plan ]  --- finds the relevant code (RAG) and decides the approach
        |
        v
   [ Write tests ] --- from the criteria, before any code exists
        |
        v
   [ Write code ] <-----------------------------+
        |                                       |
        v                                       |
   [ Run checks ] --- lint, tests, criteria  ---+  (fails: feedback goes back to the coder)
        |
        v
   [ Review ] --- a different model reads the diff --+  (rejects: comments go back to the coder)
        |                                            |
        v                                            |
   [ Open PR ] ---> GitHub Actions ---> merge to master
```

The agent has a limited number of attempts. If it still hasn't succeeded, it explains why in a comment on the issue and stops. This limit is one of the most important safety features of any agent.

---

## 2. What "agentic" really means here

People use the word "agent" loosely, so here is what we mean.

At one end is a **workflow**: fixed steps, some of which call a language model. At the other is an **autonomous agent**: you give a model a goal and some tools, and it decides what to do, in what order, for as long as it likes.

This project is in between, closer to the workflow. We fix the order of the steps: plan, test, code, check, review, publish. The model decides *what to write* in each step. The graph decides *where to go next* from facts: did the tests pass, did the reviewer approve, are there attempts left.

Why not let the model run everything? Small local models are far more reliable when each call has one narrow job and a strict output format. Ask a 30B model to "solve this ticket however you like" and it wanders. Ask it for "pytest tests for these three criteria, in this format" and it usually does well. It is still agentic: the system reads results, acts on them and loops until it succeeds or gives up, without anyone pushing it along.

One rule runs through the whole codebase: **use the model for judgment and writing, and ordinary code for anything with a right answer.** Acceptance criteria are read with a regular expression, because a regex never invents a criterion.

---

## 3. The modern agentic techniques in this project

*This is a reference list. Skim it the first time, run the tutorial in section 5, then come back.*

Each entry says what a technique is for and where to find it. Numbers in square brackets point to the [References](#18-references). The last paragraph lists what was left out.

**Workflows before autonomy.** Anthropic's guidance separates workflows (code decides the path) from agents (the model decides), and advises using the simplest thing that works [1]. We combine three of its patterns: *prompt chaining with gates* (plan, tests, code, with checks in between), an *evaluator-optimizer loop* (the reviewer criticises, the coder revises) and *routing by difficulty* (a cheap model first). See `agent/graph.py`.

**A state graph with limited loops.** The workflow is a LangGraph state machine [21]: shared typed state, one function per step, and edges chosen from facts such as test results and attempt count. Every loop has a hard limit.

**Structured output.** Every model call must return JSON that matches a schema [18], so the program gets objects, not prose. See `agent/llm.py`.

**Tool calling and ReAct.** The model asks for an action, such as reading a file, your code runs it and returns the result, and this repeats [3][19]. The planner uses it in `agentic` retrieval mode. The tools are read-only and the loop is limited. See `ask_with_tools` in `agent/llm.py` and `_plan_with_tools` in `agent/nodes.py`.

**Retrieval, three ways.** RAG fetches relevant pieces of code before the model answers [6]. We compare it with pasting files into the prompt ("stuff") and with *agentic retrieval*, where the model chooses what to read. Set `RETRIEVAL=stuff|rag|agentic`. See `agent/rag.py`.

**Context engineering.** This means choosing what goes into the model's limited context at each step, not just writing one good prompt [2]. Here: a token budget for code, the most relevant pieces first, a fresh context per step, short failure reports, and a reviewer that sees less than the coder. See section 8.

**Self-correction from real evidence.** Models improve when they revise using feedback [4][5]. The feedback here can be checked: errors, test output, criteria coverage and a separate reviewer. A model grading itself is much weaker.

**A model as judge.** The reviewer is a model judging code [7]. Judges tend to favour their own writing [8], so it is a different model with a different prompt, and it only sees the ticket, diff and check results. Automatic checks run before it, and you can still require a human.

**Model cascade.** Use a cheap model and switch to a stronger one only when needed [9]. After `ESCALATE_AFTER` failed attempts, the coder uses `ESCALATION_MODEL`.

**Spec first, tests first.** Tests are written from the acceptance criteria before the code, and a gate proves each criterion has a passing test. SWE-bench judges agents with hidden tests on real issues [10], which is why section 11 suggests a hidden evaluation set.

**Guardrails in layers.** Who may file tickets, marking untrusted text in prompts, limits on which files can be written, code and secret scans, a stripped-down environment for running code, and branch protection. See section 9.

**Budgets.** Limits on attempts, tokens per ticket, tool calls, CPU, memory and CI time. Endless loops and endless spending are security problems too.

**Caching.** An optional Redis cache for repeated calls (handy while developing, misleading while benchmarking), and a prompt layout that lets Ollama reuse its work.

**Metrics and audit.** Numbers per model, step and ticket, plus a log of every model call, tool call, file write and guardrail decision.

**Human control through GitHub.** How far the agent may go (`AUTO_MERGE`) is enforced by branch protection, not by the agent's good manners [28].

**Left out on purpose:** parallel sub-agents, long-term memory, saved checkpoints with human interrupts, the Model Context Protocol [32], voting between several answers, and fine-tuning. Each adds moving parts, and for one well-described ticket a simpler design is easier to trust and measure. Section 14 says when you would add them.

---

## 4. The moving parts

It helps to know first *where* everything runs, because that decides what you will install and what you
will see. There are three places.

```
  YOUR MACHINE                                           GITHUB (github.com)
  +----------------------------------------------+      +---------------------------+
  |  make run ISSUE=<n>                          |      |  Issues                   |
  |    |- LangGraph workflow  (agent/)  ---------+----->|  Branches, Pull requests  |
  |    |- Ollama: the local models               | HTTPS|  Commit statuses          |
  |    |- git working copy    (.workspace/)      |      |  Actions: lint, security, |
  |    '- vector index        (.chroma)          |      |           tests, ac-cover |
  +--------------------+-------------------------+      |  Branch protection        |
                       | run records + audit            +---------------------------+
                       | (localhost:6379)
  +--------------------v-------------------------+
  |  DOCKER (observability only)                 |
  |  Redis --> exporter --> Prometheus --> Grafana (localhost:3000)
  +----------------------------------------------+
```

**On your machine, outside Docker:** Ollama and the agent. The agent is a Python program you start from a terminal, so you can read stack traces, add a `print` and run again without rebuilding anything. Ollama can also use your GPU directly, which most Docker setups on a Mac can't. The agent clones the target repository into `.workspace/`, one folder per ticket, and with retrieval it keeps a search index in `.chroma/`. Git ignores both, and `make clean` removes them.

**In Docker:** Redis, a small exporter, Prometheus and Grafana, used only for monitoring. Docker can also provide an optional *sandbox* that runs model-written code without network access (step 19 and section 9).

**On GitHub:** the target repository. Issues go in; branches, pull requests, statuses and merges come out. GitHub Actions repeats the checks the agent ran locally, and branch protection decides what may reach `master`.

**The target repo.** A tiny FastAPI inventory service in `target-repo/`. You push it to its own GitHub repository for the agents to work on. It has five sample tickets of rising difficulty in `target-repo/issues/`, which also serve as the benchmark.

**The agent.** The program in `agent/`. Each step is a Python function that reads the shared state and returns what it changed. Section 7 walks through it.

**The models.** A planner, a coder (which also writes the tests) and a reviewer. The reviewer is a *different* model by default, so it doesn't simply share the coder's habits. A small fourth model creates embeddings for retrieval.

**Monitoring.** Each run records the model, ticket, duration, attempts, result, token counts and an audit trail in Redis. The exporter passes the numbers to Prometheus, and Grafana shows the models side by side.

---

## 5. Get it running: a step-by-step tutorial

This section takes you from an empty machine to a merged pull request, then on to experiments. Follow the steps in order:

- steps 1–9: one-time setup
- steps 10–16: one ticket from creation to `master`
- steps 17–21: measure, scale up and clean up

All commands are `make` targets run from the project folder. `make help` lists them.

The sample output below only shows the *shape* of what you'll see. It isn't from a real run, so times, wording and verdicts will differ.

### Part A. One-time setup

#### Step 1. Check the prerequisites

You need:

- **macOS or Linux.** On Windows use WSL2. The agent uses Unix process limits to restrain generated code.
- **Python 3.11 or newer** (developed and tested on 3.12).
- **Git**, and **Docker** with Compose v2 (Docker Desktop is fine).
- **A GitHub account.** The GitHub CLI, `gh`, makes step 6 a one-liner.
- **Hardware for a 20–30 billion parameter model:** a GPU with 24 GB or more, or an Apple Silicon Mac with 32 GB or more. Smaller models work, with worse results.

#### Step 2. Get the code and create a Python environment

```bash
cd amodel
make setup        # creates .venv and installs requirements.txt
```

The `make` targets use `.venv` automatically, so you don't need to activate it. The install includes FastAPI, pytest, ruff and bandit, because by default the checks run on your machine rather than in Docker.

#### Step 3. Install Ollama and pull the models

Install Ollama from ollama.com, then pull three models:

```bash
make models
```

This pulls `qwen3-coder:30b` (plans, writes tests and code), `devstral:24b` (reviews; a different model family on purpose) and `nomic-embed-text` (embeddings for retrieval), or whatever `.env` names instead.

Model names change quickly. Check ollama.com/library for current tags, and if you swap a model, change the matching variable in `.env` (step 7). Start with ordinary instruction or coder models: reasoning models that "think out loud" can misbehave with structured output. If a model doesn't fit in memory, read section 8 before lowering `NUM_CTX`. A smaller model or KV cache is usually a better fix.

Ollama is configured through environment variables on its server process. How you set them depends on whether you run the desktop app, a service or `ollama serve`. These three are worth setting; section 8 explains them:

```bash
export OLLAMA_FLASH_ATTENTION=1      # required for the next line, and generally a good idea
export OLLAMA_KV_CACHE_TYPE=q8_0     # optional: about half the KV-cache memory, small quality cost
export OLLAMA_KEEP_ALIVE=30m         # keep models loaded between calls so prompt caching can work
```

Leave Ollama on its default address, `localhost:11434`. It has no authentication, so don't expose it to your network.

#### Step 4. Create the target repository on GitHub

Create an empty repository on GitHub, for example `inventory-service`, and push the contents of `target-repo/` to it. This uses your own SSH key, not the agent's token:

```bash
make publish-target REPO=YOUR-NAME/inventory-service
```

Open the **Actions** tab and check that CI passed on this first push. If your default branch is `main`, add `BRANCH=main` here and in step 6, set `BASE_BRANCH=main` in step 7, and change `branches: [master]` in `.github/workflows/ci.yml`. The rest of this article says `master`.

#### Step 5. Create a token for the agent

In GitHub, create a **fine-grained personal access token** limited to the target repository, with:

- read and write: Contents, Pull requests, Issues, Commit statuses
- read: Actions, Metadata

Don't grant Workflows. The agent never needs it, and its code refuses to touch workflow files anyway (section 9). Keep the token for step 7.

#### Step 6. Protect `master` (public repositories, or private ones on GitHub Pro, Team or Enterprise)

> **Admin access.** Protecting a branch needs administrator rights on the repository. You need them
> once, for this setup step. The agent itself does **not** need them for normal runs.
>
> Two test suites only work with a full-access token, because they create and delete throwaway repositories:
>
> | Tests | Command |
> |---|---|
> | `integration/github_client` | `make test-github-client` |
> | `integration/e2e` | `make test-e2e` |
>
> `make test-integration` and `make test-all` include both. These tests read `GITHUB_TOKEN` from `.env`,
> which must have access to **All repositories**, with read and write on **Administration**, **Contents**,
> **Issues**, **Pull requests**, **Commit statuses** and **Workflows**, and read on **Actions** and
> **Metadata**. A classic token needs `repo`, `delete_repo` and `workflow`.
>
> Grant this only while testing, then narrow the token again. Do not keep anything you care about in
> repositories named `it-fullcycle-…` or `it-ghclient-…`: the end-to-end test deletes such leftovers.

This step matters more than it looks. The agent can only merge when GitHub itself agrees, so the rules live in GitHub, not
in the agent's good manners. The helper script sets them up (it needs `gh` logged in as a repository admin: `gh auth login`):

```bash
make protect-branch REPO=YOUR-NAME/inventory-service MODE=human   # a person must also approve
make protect-branch REPO=YOUR-NAME/inventory-service MODE=auto    # agent may merge when checks are green
```

Both modes require five things before anything reaches `master`: the `lint`, `security`, `tests` and `ac-coverage` checks
from GitHub Actions, and a status called `ai-review/approved`, which only the reviewer agent can set. The `human` mode adds
one required human approval on top. GitHub does not let the author of a pull request approve it, and the agent opens the PR
with your token, so for `human` mode you need a second person (or a second account) to approve. Start with `human`; you can
re-run the script with `auto` later (step 20). If you prefer the web interface, the same rules are under
Settings, Branches.

#### Step 7. Configure the agent

```bash
make env          # copies .env.example to .env if it is missing
```

Open `.env` and set the two values that have no default:

```
GITHUB_TOKEN=github_pat_...        # from step 5
TARGET_REPO=YOUR-NAME/inventory-service
```

Leave everything else for now. Each setting is commented in the file and explained where it matters (sections 8 and 9). Two defaults to know:

- `ALLOWED_ISSUE_AUTHORS` is empty, meaning "only the owner of `TARGET_REPO`". If an organisation owns the repository, put your own GitHub login there.
- `AUTO_MERGE=false` means the agent opens pull requests but never merges them.

The agent reads `.env` when it starts, so you don't need to export anything. A variable set in your shell wins over the file, which is handy for experiments (step 16).

#### Step 8. Start the metrics stack

```bash
make up
```

This starts Redis, the exporter, Prometheus and Grafana. Their ports are open on `127.0.0.1` only. Redis has no password, so keep it that way. Open Grafana at http://localhost:3000 (user `admin`, password `admin`). The "Agentic dev flow - model comparison" dashboard is already there, still empty.

#### Step 9. Run the doctor

A run takes a while, so first check that everything the agent needs is reachable:

```bash
make doctor
```

You should see something like:

```
  [ok] git      /usr/bin/git
  [ok] redis    redis://localhost:6379/0
  [ok] ollama   http://localhost:11434, models present: devstral:24b, nomic-embed-text, qwen3-coder:30b
  [ok] github   YOUR-NAME/inventory-service, branch master is protected
  [ok] sandbox  SANDBOX=none: checks run as local subprocesses (see the Security section)

Everything looks ready.
```

Each `FAIL` line says what to fix, such as the `ollama pull` command for a missing model. Don't continue until the doctor is happy.


### Part B. Your first ticket, from issue to `master`

#### Step 10. Create the tickets

```bash
make seed
```

This creates five issues in your repository from `target-repo/issues/*.md` and prints their numbers:

```
created #1: Get a single item by id
created #2: Filter the item list by minimum quantity
...
```

**Issue numbers aren't fixed.** GitHub numbers issues and pull requests from one counter, so in a used repository the first ticket may be #10 or #14. Use the numbers `seed` printed. Below, `<n>` means the ticket's number, and the sample output uses 1.

a) Open the first ticket in your browser. It has a short description and an **Acceptance criteria** checklist. The agent depends on that format (section 6.1).

b) The issue has no label yet. The agent adds labels as it works.

#### Step 11. Do a dry run

A dry run does everything except write to GitHub: plan, tests, code, checks and review. It's the safe way to watch the agents work.

```bash
make dry-run ISSUE=<n>      # <n>: the first ticket
```

It takes a few minutes on local hardware, and you'll see each stage as it goes:

```
[1765187650-1-ab12] cloning YOUR-NAME/inventory-service ...
  > index ...
  < index finished in 4.2s
  > plan ...
  < plan finished in 18.7s
  > tests ...
  < tests finished in 41.3s
  attempt 1 of 5
  > code ...
  < code finished in 52.0s
  > checks ...
  < checks finished in 3.1s
    checks: FAIL (tests), acceptance criteria 2/3
  attempt 2 of 5
  > code ...
  < code finished in 47.5s
  > checks ...
  < checks finished in 3.0s
    checks: PASS, acceptance criteria 3/3
  > review ...
  < review finished in 29.9s
    review: APPROVED - Covers all three criteria with clear tests.
[1765187650-1-ab12] issue #1: ready
```

`plan` and `tests` run once. Then `code` and `checks` repeat, feeding failures back to the coder, until the checks pass or `MAX_ATTEMPTS` is reached. `review` then decides whether to publish or go round again. A run ends as `ready` (a dry run that would have been published), `failed`, or in a real run `pr_open` or `merged`.

If it ends at once with `failed  (reason: untrusted_author)`, set `ALLOWED_ISSUE_AUTHORS=YOUR-LOGIN` in `.env`.

#### Step 12. Inspect what the agents did

You can look at a run in three ways.

a) **The files.** The agent's working copy stays on disk, in a folder named after the run (`<timestamp>-<issue number>-<suffix>`). Enter the newest one:

```bash
make inspect
```

This opens the newest copy, lists what changed, shows the changes under `app/` and the generated tests, and runs `pytest` again. If the run stopped early (for example on `untrusted_author`), it's just a clean clone.

b) **The dashboard.** After a few seconds Grafana shows your first data: success rate, attempts, minutes per ticket and tokens per stage. One run is only an anecdote.

c) **The audit trail.** Every model call, file write, guardrail decision and review verdict is recorded. Read the latest entries:

```bash
make audit                  # newest first; make audit COUNT=50 for more
```

You'll see events such as `llm_call`, `files_written`, `checks` and `review`, each with the run id and some JSON details.

#### Step 13. Do the real run: open a pull request

```bash
make run ISSUE=<n>
```

The stages are the same, but now the agent publishes. The last line includes the pull request address:

```
[1765187911-1-c3d9] issue #1: pr_open  https://github.com/YOUR-NAME/inventory-service/pull/6
```

Open it and check, in order:

a) **The description.** It starts with `Closes #<n>`, lists every acceptance criterion as checked, quotes the reviewer's summary, and names the models and number of attempts.

b) **The branch.** It's named like `ai/issue-<n>-get-a-single-item-by-id`. CI uses the `ai/` prefix to require an acceptance-criteria file.

c) **The checks.** On the Checks tab, GitHub Actions runs `lint`, `security`, `tests` and `ac-coverage`. Wait for green. They're the same checks as before, run where the agent can't influence them.

d) **The AI review status.** Under the merge box is a required status, `ai-review/approved`, set after the reviewer model approves. It's how an automated reviewer "votes" (section 6.9).

e) **The issue.** Its label went to `ai-in-progress`, then `ai-done`.

#### Step 14. Merge it as a human

With the default `AUTO_MERGE=false`, the agent stops after opening the PR. When all required checks are green you can merge (`human` mode also needs another person's approval).

a) Read the diff as you would a colleague's. Does it do what the ticket asked? Is anything surprising?

b) Merge it. `Closes #<n>` closes the ticket automatically.

c) Pull and check that `master` has the change:

```bash
make pull-target
```

That's the whole loop from ticket to `master`, with one human decision at the end.

#### Step 15. Let the agent merge by itself

a) In `.env` set `AUTO_MERGE=true`. If the branch is in `human` mode, run `make protect-branch MODE=auto`, or GitHub will rightly refuse the merge.

b) Run the second ticket:

```bash
make run ISSUE=<n>          # <n>: the second ticket
```

c) After opening the PR, the terminal goes quiet while the agent waits up to `CI_TIMEOUT_S` seconds for GitHub Actions. When checks are green it squash-merges, and the last line reads `issue #<n>: merged`.

d) If something is missing, such as a required check that never reported, GitHub refuses the merge. The agent says so on the issue and doesn't work around it. That's the safety system working.

#### Step 16. Make it fail on purpose

You can't trust a safety net you've never seen catch anything. Try four.

a) **No acceptance criteria.** Create an issue titled "Make it better" with no checklist, then run the agent on it:

```bash
make run ISSUE=<n>
```

Expected: it stops at once and comments that the "Acceptance criteria" section is missing. No model is called.

b) **An untrusted author.** Treat yourself as a stranger by changing the allowlist for one command:
```bash
make run ISSUE=<n> ALLOWED_ISSUE_AUTHORS=somebody-else
```

Expected: the run ends as `failed`, with *no* comment or label, because the agent stays silent towards strangers. The audit trail shows `untrusted_author_refused`.

c) **A token budget that is too small.**

```bash
make dry-run ISSUE=<n> MAX_RUN_TOKENS=3000
```

Expected: the run stops part-way with reason `budget`.

d) **Too few attempts.**

```bash
make dry-run ISSUE=<n> MAX_ATTEMPTS=1
```

Expected: unless the model is right first time, the run ends as `failed`. The Grafana panel "Why runs failed" shows the reasons.

### Part C. Measure, scale up, clean up

#### Step 17. Compare models and retrieval modes

Now let the dashboard tell you something. Start small:

```bash
make bench ISSUES=<n1>,<n2>   # two ticket numbers; models and modes have defaults
```

a) Watch Grafana while it runs. Panels fill in per model and retrieval mode.

b) Then read the dashboard in the order in section 11: success, then tokens and minutes, attempts and failure reasons. The benchmark is a dry run, so it writes nothing to GitHub. It also turns off the response cache so repeats show real variation.

c) Run the full set (five tickets, `--repeat 2`, three retrieval modes) only once the small run works. It's dozens of model runs.

#### Step 18. Let tickets trigger the agent

So far you started each run by hand. In `watch` mode, the ticket starts it:

a) Add the `ai-ready` label to an open ticket, or run `make seed-ready` on a fresh repository to create labelled issues.

b) Start the watcher and leave it running:

```bash
make watch
```

c) Within a minute it picks up the issue and moves its label from `ai-ready` to `ai-in-progress` to `ai-done` (or `ai-failed`). Stop it with Ctrl+C.

#### Step 19. Run the checks in a sandbox

By default, model-written code runs as a process on your machine, with a stripped environment and resource limits. For stronger isolation, run the checks in a throwaway container with no network:

a) Build the sandbox image once:

```bash
make sandbox
```

b) Set `SANDBOX=docker` in `.env` and run `make doctor` again. The sandbox line should show the image.

c) Run any ticket with `make dry-run`. The output looks the same, but `ruff`, `bandit` and `pytest` now run in a container with no network or secrets and capped memory and CPU, which is deleted afterwards. Section 9.3 explains what this does and doesn't protect against.

#### Step 20. Turn the autonomy dial deliberately

Each level of autonomy is a one-line change:

- *Assistant:* `AUTO_MERGE=false`, branch protection in `human` mode. The agent proposes, people decide.
- *Supervised:* `AUTO_MERGE=false`, branch protection in `auto` mode. You click merge, but no second reviewer is needed.
- *Autonomous:* `AUTO_MERGE=true`, branch protection in `auto` mode. The agent merges when every gate is green.

Move one step at a time, when the dashboard and your own reading of the pull requests justify it.

#### Step 21. Stop and clean up

```bash
# Ctrl+C stops `watch` or a running ticket
make down          # stop the metrics stack, keep your history
make down-clean    # stop it and delete all metrics history
make clean-data    # delete the agent's working copies and vector index (make clean does this too)
```

Whatever the agent created on GitHub (branches, pull requests, labels, comments) stays until you delete it.

Section 6 explains *why* each stage works this way, and section 7 walks through the code.

---

## 6. Walkthrough: the life of one ticket

Each part below takes one idea, says why it's there and points to the code.

### 6.1 The ticket is the contract

`Nodes.parse_acceptance_criteria` in `agent/nodes.py` uses a regular expression to find the "Acceptance criteria" section and numbers its checklist lines `AC-1`, `AC-2` and so on. If there's no such section, the agent doesn't guess: it comments on the issue and stops. **Vague input gives vague output**, and rejecting a bad ticket is cheaper than reviewing a bad pull request.

### 6.2 Talking to a local model: structured output

Every model call goes through one class, `LLM` in `agent/llm.py`, which always passes a JSON schema to Ollama:

Ollama then holds the model to that shape while it writes, so our code gets an object (a `Plan`, a list of files, a `Review`) instead of prose. This is probably the biggest reliability win with local models. If an answer still fails validation, the error is sent back and the model gets up to two more tries.

The same class records tokens and speed per call and stage, which feeds the Grafana panels. It also holds the token budget, the context-window check and the optional cache (section 8), and writes every call to the audit trail.

### 6.3 Giving the planner the right code: three ways to retrieve

Before writing code, the planner needs to know what already exists. There are three ways to show it the relevant parts, so you can compare them. Set `RETRIEVAL` in `.env`, or run `make run ISSUE=<n> RETRIEVAL=agentic`.

**`stuff`: paste files until the budget is full.** The baseline. Simple and predictable, and probably enough for five files. It stops working when the repository outgrows the budget.

**`rag`: fetch by similarity.** *Retrieval-augmented generation* [6] puts only the most relevant pieces in the prompt. `agent/rag.py` splits each Python file into whole functions and classes (using `ast`), turns each into an embedding and stores it in Chroma [35]. At planning time the chunks closest to the ticket are added, best first, up to `CONTEXT_BUDGET_TOKENS`. The index is built once per commit and reused.

**`agentic`: the planner chooses what to read.** It gets two tools, `search_code(query)` and `read_file(path)`, and can call them up to `TOOL_MAX_STEPS` times. This loop is the heart of most "agents":

1. We send the model the conversation and a list of tools.
2. It replies with an answer, or *asks* to call a tool with certain arguments. It never runs anything itself.
3. Our code runs the tool, adds the result and asks again.
4. This repeats until the model stops asking or hits the limit. A final structured call produces the plan.

This mix of reasoning and acting is the ReAct pattern [3], and Ollama supports tool calling [19]. The tools are *read-only*, and `read_file` only serves files tracked by git, so asking for `../etc/passwd` returns "file not found" (there's a test for that). The loop is limited, because an agent that can call tools forever eventually will. If the planner model can't use tools, the code records it and falls back to `rag`.

Which is best? I don't claim to know. Agentic retrieval costs more calls and tokens and needs a model that uses tools well. It helps when the ticket text alone doesn't point to the right code. On five files, expect similar results, with `stuff` the cheapest. Section 11 shows how to compare them.

In all modes, retrieved chunks are only extra help. A file the coder must change is read from disk and given in full. Never trust retrieval with the only copy of a file that's about to be rewritten.

### 6.4 Tests come before code

The test writer is also given `app/schemas.py`, so its tests send every required field.

In many agent demos the model writes code and then tests for that code, so the tests tend to confirm whatever it does, bugs included. Here the order is reversed. The test writer sees the ticket, criteria, plan, shared fixtures and existing code, but not the new implementation, because it doesn't exist yet.

The test writer has strict rules (`write_tests` in `agent/nodes.py`): create one new file, never change existing tests, and mark each test with the criterion it proves:

```python
@pytest.mark.ac("AC-2")
def test_missing_item_returns_404(client):
    assert client.get("/items/99").status_code == 404
```

Ordinary code then checks that every criterion has a marked test function (an id in a comment doesn't count). If one is missing, the model is asked again. After three tries the run stops with `test_generation`, since the coder can't edit tests.

The `ac` marker isn't built into pytest. The target repo's `conftest.py` adds it and records each marked test's result in `ac_results.json`, which the coverage check reads.

The catch: tests written first can be *wrong*, and then the coder is chasing a bad target. Smaller models do this. The attempt limit contains the damage (see section 13). I think it's a fair price, because independent tests are the whole point.

### 6.5 Writing the code, inside a fence

The coder gets the ticket, the plan, the files to change, the tests to pass and, after the first attempt, what went wrong last time. It returns whole files, not diffs, because models are much better at writing a file than a patch with correct line numbers.

The fence is in `Workspace.write_files` (`agent/workspace.py`).

The test writer may only write under `tests/` and can't overwrite files. The coder may only write under `app/`. Neither can touch `.github/workflows`, `scripts/`, `requirements.txt` or `conftest.py`. Otherwise a model failing a check could "succeed" by loosening the check. A rejected write is explained to the model so it can try again. The coder also can't remove or rename public names that tests import. All paths are checked before anything is written, so there are no half-done changes.

The same place checks *content* (`agent/security.py`). Each Python file is parsed, which catches syntax errors cheaply. The syntax tree is checked for things this task shouldn't do: import `subprocess`, sockets or network clients, call `eval` or `exec`, or use `pickle`. Odd formatting can't hide a call from a syntax tree. Finally, anything that looks like a credential is rejected (section 9).

The general rule: **don't rely on a prompt to keep an agent safe. Enforce limits in code.**

### 6.6 One gate, used twice

After each attempt, `Workspace.run_checks` lets ruff fix trivial things such as import order, then runs four checks in the cloned repo: `ruff` (style and simple errors), `bandit` (security), `pytest` (tests) and `scripts/check_ac_coverage.py`. The last one fails unless every criterion has at least one test and all its tests pass.

GitHub Actions runs the same script, so the agent can't grade itself by a friendlier rule. If CI fails anyway, it points to a real difference in environment.

Checks run as a subprocess with a timeout, limits on CPU, file size and memory, and no secrets in the environment. This is a light sandbox, not isolation; see sections 9.4 and 9.5.

When checks fail, the coder gets a short version of the output: test names, assertion lines and the summary. It's a cheap way to save tokens (section 8.4).

### 6.7 A reviewer that has not seen the coder's thinking

Once checks pass, a second model reviews the ticket, criteria, diff and check results. It does *not* see the coder's reasoning or failed attempts, because a reviewer who watched the author struggle tends to go easy. A different model, a different prompt and only the evidence mirror a good human review.

The reviewer blocks only for real problems: an unmet criterion, a bug, a security issue, missing validation, a test that doesn't test its criterion, or unrelated changes. It's told **not** to block for style: ruff handles that, and a model that nitpicks names loops forever. It returns approved or not, a summary and concrete problems. A "no" with no problems counts as approval, since there's nothing to fix.

If it rejects, the comments go to the coder and the change goes through checks and review again, within the same attempt limit.

### 6.8 The graph: state, nodes, and loops

`agent/graph.py` ties it all together and is short enough to read in one go. The shared state (`agent/state.py`) is a typed dictionary: ticket, criteria, plan, attempts, last check result, last review and so on. Each step returns only what it changed. Four small routing functions make the decisions:

They're plain `if` statements on facts (section 7.4). LangGraph runs the steps and follows the edges, so you can change the policy without touching a prompt.

### 6.9 The pull request, the status, and the merge

If the reviewer approves, `publish` commits, pushes and opens a pull request. The description lists each criterion as checked, quotes the review summary, names the models and attempts, and starts with `Closes #N` so the ticket closes on merge.

It then sets a **commit status** [29] called `ai-review/approved`:

Why not a normal approval? GitHub won't let you approve your own pull request, and the agent's token is the author. A status lets the automated reviewer vote, and branch protection can require it like CI. So the AI review is a real gate enforced by GitHub.

What happens next depends on one switch:

With `AUTO_MERGE=true`, the agent waits up to `CI_TIMEOUT_S` seconds for GitHub Actions, then asks GitHub to squash-merge. If branch protection refuses, the agent reports it and doesn't work around it. If CI fails, it comments on the ticket and leaves the PR open.

With `AUTO_MERGE=false`, it stops after opening the PR. In `human` mode a person must also approve.

So you can move from "assistant" to "autonomous" without changing the agent. Start with the human gate and loosen it once the dashboard shows the agent has earned it.

### 6.10 The CI workflow

`target-repo/.github/workflows/ci.yml` has four jobs, one per required check: `lint`, `security`, `tests` and `ac-coverage`.

`lint` runs ruff, `security` runs Bandit and `pip-audit`, and `tests` runs pytest and uploads `ac_results.json`. `ac-coverage` reads that file and `.ac/issue-N.json` (the criteria the agent committed) and runs the same coverage script. If an `ai/` branch has no criteria file the job fails, so a run can't skip the gate. Human pull requests pass through.

---

## 7. Code tour: from the entry point, class by class

This section follows a request through the program. Open the files alongside for the details.

### 7.1 How the code is organised, and what to read first

The `agent/` package has three layers:

- **Decisions.** `cli.py` is the entry point, `graph.py` is the workflow and its routing rules, `nodes.py` has one method per step.
- **Services.** `llm.py` talks to Ollama, `workspace.py` handles git, files and checks, `rag.py` searches the code,
  `github_client.py` talks to GitHub.
- **Foundations.** `config.py` (settings), `state.py` (data passed between steps), `security.py` (guardrails), and
  `metrics.py` with `exporter.py` (measurement).

Read them in that order, then the files inside `target-repo/`.

### 7.2 The entry point

`make run ISSUE=<n>` runs `python -m agent run --issue <n>`, which starts in `cli.py`. `run`, `watch` and `bench` all call `execute_run`: `watch` for each `ai-ready` issue, `bench` for each mix of model, retrieval mode and ticket. It:

1. Creates a run id and the services: metrics, model wrapper, GitHub client and working copy.
2. Clones the repository into a new folder and indexes it if retrieval is on.
3. Runs the workflow, starting with just the issue number.
4. Records the result and any failure reason.
5. On an exception, records `budget`, `context_overflow` or `exception` and reports it on the issue, with credentials removed.

It holds no prompts or workflow decisions.

### 7.3 Settings, state and dependencies

`Settings` (`config.py`) is a frozen dataclass filled from `.env` and environment variables (which win). Nothing changes a setting mid-run; benchmarks and tests use modified copies.

`AgentState` (`state.py`) is one run's memory: ticket, criteria, plan, attempts, last check result, last review, status and PR address. It also controls what each role sees: the reviewer never gets earlier attempts in its prompt.

`Deps` (`nodes.py`) bundles the services. Steps receive them instead of creating them, so tests can run the whole workflow with a scripted model and a fake GitHub.

### 7.4 The workflow

The whole control flow is in `graph.py`: eight steps and four small decisions based on facts. The two that drive the loop are:

```python
def route_after_checks(s):
    if s["checks"]["passed"]:
        return "review"
    return "fail" if s["attempts"] >= max_attempts else "code"

def route_after_review(s):
    if s["review"]["approved"]:
        return "done" if d.dry_run else "publish"
    return "fail" if s["attempts"] >= max_attempts else "code"
```

The other two stop early: `intake` goes to `fail` if the ticket is refused, and `write_tests` if a criterion still has no test. LangGraph's recursion limit is a second guard against endless loops.

### 7.5 The steps

Each step is a method of `Nodes`. All prompts are named constants at the top of `nodes.py`, so you can review them in one place.

- **`intake`** reads the issue. The author must be on the allowlist and the ticket must have acceptance criteria, both checked
  before any model call. Then it creates the branch `ai/issue-N-title` and labels the issue.
- **`plan`** collects relevant code (section 6.3) and asks for an approach and the files to change. Files that do not exist
  or are outside `app/` are dropped from the answer.
- **`write_tests`** asks for one new test file and verifies that every criterion has a marked test, with three tries.
- **`code`** builds a prompt from the current `app/` files, the tests and the latest failure, then writes the answer through
  the guarded file writer. After `ESCALATE_AFTER` attempts it switches to the stronger model, if one is configured.
- **`run_checks`** runs the same tools as CI. The verdict comes from the tools, never from a model.
- **`review`** gives a second model the ticket, the diff and the check summary. A rejection without concrete comments counts
  as approval, because there is nothing to send back.
- **`publish`** commits, pushes, opens the pull request and sets the `ai-review/approved` status. With `AUTO_MERGE=true` it waits
  for CI and merges only if everything is green.
- **`fail`** comments the reason on the issue and labels it `ai-failed`. For an untrusted author it does nothing visible.

### 7.6 The services

**`LLM`** is the only way to reach a model, so shared rules live there. Before a call it checks the budget and that the prompt fits. Afterwards it records tokens and time and writes an audit entry with a hash of the prompt, not the text. Answers must match a schema, and the tool loop is capped, with results cut to 4,000 characters.

**`Workspace`** is the agent's hands: the model returns data and this class acts on it. `write_files` checks **all** files before writing **any** (folder, links leading out, content policy, removed names). The GitHub token reaches `git` only through that process's environment, and checks run without it.

**`RepoIndex`** splits Python files into functions and classes, indexes them once per commit and returns the closest to the ticket. Finding (`retrieve`) and fitting the budget (`pack`) are separate, so the budget holds.

**`GitHubClient`** is the only module that knows GitHub. It waits for CI by polling workflow runs and reports refused merges. To support Jira, replace this part.

**`Security`** holds the guardrails: wrapping ticket text as untrusted data, the author check, secret redaction, and a policy
for generated Python that walks the syntax tree (section 9).

**`RunRecorder`** writes run records, per-model and per-stage tokens, and the audit stream to Redis. The exporter, running in
Docker, turns them into Prometheus metrics.

### 7.7 The other half: the files inside `target-repo/`

`conftest.py` records the outcome of every test marked with a criterion into `ac_results.json`.
`scripts/check_ac_coverage.py` compares that file with the criteria and fails unless each one has a passing test.
`.github/workflows/ci.yml` runs the same gate again on GitHub, with job names that branch protection requires.

### 7.8 One run, end to end

1. `execute_run` clones the repository and builds the index.
2. `intake` checks the author and criteria and creates the branch.
3. `plan`, then `write_tests` (tests and `.ac/issue-N.json`).
4. `code` and `run_checks` repeat until the checks pass.
5. `review`; a rejection goes back to step 4.
6. `publish`: push, pull request, status and, optionally, wait for CI and merge.
7. The outcome is stored in Redis and printed.

To see all of this on real services, with each stage explained as it happens, run `make test-e2e` (section 12).

---

## 8. Context windows and token economics

A model's *context window* is the most tokens (prompt plus answer) it can consider at once. Models advertise hundreds of thousands, and it's tempting to use the maximum. For an agent like this that's a mistake. Here's what it costs and how the project stays lean.

### 8.1 Why a bigger window is not free

**It costs memory, per token.** The model stores data for every token in context (the *KV cache*) [37]. For Qwen3-30B-A3B [20] that's about 96 KiB per token at 16-bit: 8k costs about 0.75 GiB, 32k about 3 GiB and 128k about 12 GiB, on top of roughly 19 GB of weights. On a 24 GB card, 32k is already tight; beyond it, part of the model moves to the CPU and slows down several times. Ollama's defaults follow your video memory [16].

`OLLAMA_KV_CACHE_TYPE=q8_0` (with `OLLAMA_FLASH_ATTENTION=1`) roughly halves the cache for a small loss in quality [17][37]. Use it to afford context you need, not to add context you don't.

**It costs time.** The model reads the whole prompt before its first word, and attention work grows with the square of its length. FlashAttention [14] saves memory and time but doesn't change that curve. Generation also slows as the context fills, and an agent calls the model many times per ticket.

**It doesn't buy quality.** Models use long contexts unevenly. "Lost in the Middle" found information in the middle of a prompt is used much worse [11]. RULER found the effective length is often far below the advertised one [12], and "Context Rot" found results get less reliable as input grows [13]. Extra tokens only help if they're the right ones.

**It hides failures.** A prompt longer than the window gets cut, and the answer won't tell you. So the code checks for this.

**Changing it has a price.** A different window size makes Ollama reload the model and drop its cached prompt [36]. That's why `NUM_CTX` is one global value.

### 8.2 What Ollama recommends, and why this project uses less

Ollama suggests at least 64,000 tokens for agents and coding tools [16]. That suits *open-ended* agents whose context grows every turn. Here each step builds a fresh, small prompt, usually a few thousand tokens, so `NUM_CTX=32768` leaves plenty of room. If you turn this into a long-running chat-style agent, revisit it and add compaction.

### 8.3 Guards in the code

`agent/llm.py` enforces four rules:

1. **A prompt that can't fit is refused.** Its size is estimated cautiously (three characters per token) against `NUM_CTX` minus room for the answer. The run stops with `context_overflow` and says what to reduce.
2. **Suspected truncation is flagged.** A prompt that filled the whole window is logged and shown on a Grafana panel that should read zero. It's a smoke alarm, not a measurement.
3. **A token budget per ticket.** `MAX_RUN_TOKENS` covers input and output across all models. When it's gone the run stops with `budget`.
4. **Retrieved code has a budget.** `CONTEXT_BUDGET_TOKENS` caps it, most relevant first, where models use it best [11].

### 8.4 Ways the project saves tokens

These need no extra hardware, and most improve results too.

- **Use code, not the model, for anything with a right answer.** Acceptance criteria are parsed with a regular
  expression. Syntax errors and forbidden constructs are caught by an AST check before any test runs. The
  model is spent only on judgment and writing.
- **Constrained output.** Schema-bound answers remove preambles, apologies and format retries.
- **Compact feedback.** When tests fail, the coder receives test names, assertion lines and the summary, not
  the full log (`Workspace.compact_pytest` in `agent/workspace.py`). Only the latest feedback is sent, not the history of
  every earlier attempt.
- **Early, cheap gates.** Problems found by a static check cost almost nothing; problems found by a full model
  round-trip cost thousands of tokens. Ordering the gates from cheap to expensive is the single best habit.
- **Isolated, minimal contexts.** Each role receives only what it needs. The planner does not see test code, the
  reviewer does not see the coder's attempts. Less context is both cheaper and less distracting.
- **A stable prompt prefix.** Prompts put unchanging material (files, plan, tests) first and the volatile
  part (the latest failure) last. Ollama can reuse the cached prefix of the previous prompt, so a retry only
  processes what changed (efficient KV-cache management is a central concern of LLM serving systems generally [15]), and `OLLAMA_KEEP_ALIVE` keeps the model loaded between calls so the cache survives.
- **Right-sized models, with escalation.** Run the cheapest model that does the job and escalate only after
  repeated failure [9]. The `ESCALATION_MODEL` setting does this.
- **Retrieval instead of paste, when the repo is big.** Fetching five relevant chunks beats pasting fifty files.
  Whether it beats pasting five files is exactly what the benchmark measures.
- **A response cache for development.** `CACHE_LLM=true` stores answers keyed by a hash of model, prompt and
  schema, so re-running the same ticket while you tune the surrounding code costs no tokens. Never leave it on
  when benchmarking, because it would hide the very variance you are trying to measure. The `bench` command
  switches it off for you.
- **Caps everywhere.** Attempts, tokens, tool steps and time are all bounded.

If your coder and reviewer can't both fit in video memory, Ollama swaps them each time the loop alternates, costing seconds to tens of seconds. If "Where the time goes" shows a slow review, check this. A smaller reviewer avoids it.

### 8.5 Measure before you tune

Two Grafana panels, tokens per ticket and prompt tokens per stage, show where tokens go (usually the coder) and let you compare by cost as well as success. Two points more success for double the tokens may not be worth it; a third fewer tokens with the same success is. Lower `CONTEXT_BUDGET_TOKENS` before raising `NUM_CTX`, and raise it only if the truncation panel isn't zero.

---

## 9. Security

An agent that reads tickets, writes code, runs it and merges it turns text into actions, so security is a design topic from the start. This section covers the threats, the controls and what is *not* solved. See OWASP's Top 10 for LLM Applications [22] and for Agentic Applications [23]; the main risks here are prompt injection, data leaks, supply chain, unsafe output, too much agency and runaway consumption.

### 9.1 Threat model

**What we protect:** `master`, the GitHub token, the machine the agent runs on, and people who rely on the merged code.

**Who or what can attack it:**

- *Anyone who can write an issue* (on a public repository, anyone). Instructions hidden in text the model was only meant to read are **indirect prompt injection**.
- *The model itself.* It can misunderstand or produce unsafe code with no attacker at all, so treat its output as untrusted.
- *Repository content and dependencies.* They reach the model as text and the machine as code.
- *The surroundings.* An open Ollama port, a default Grafana password, a token with too many permissions.

### 9.2 The lethal trifecta, and how this design cuts it

Simon Willison named the dangerous combination: private data, untrusted content and a way to send things out. An agent with all three can be tricked into leaking [24]. Models can't reliably separate instructions from data [25], so the defence is in the design: don't give one part all three.

How this project does that:

- *Untrusted content is limited.* Only issues from `ALLOWED_ISSUE_AUTHORS` (by default the owner) are processed. Others are ignored silently, without a model call.
- *The model can't reach private data.* The token never appears in a prompt, in the checks' environment, in `.git/config` or in process arguments.
- *The model can't send anything out.* It has no network tool and only writes files in two folders. PR text is stripped of credentials, and its optional tools only read files.

Injection is still possible, but it's worth much less to an attacker.

### 9.3 Controls, layer by layer

**Input.** The author allowlist (`is_trusted_author` in `agent/security.py`, applied in the `intake` node). Acceptance
criteria are parsed by a regular expression. Tickets without them are rejected.

**Prompt.** Ticket text is wrapped in `<untrusted_ticket>` tags, attempts to close the tag are neutralised, and every system prompt says to treat it as data. This lowers the success of injection [26] but doesn't guarantee it, hence the later layers.

**Output.** Everything the model writes passes through one chokepoint, `Workspace.write_files`, which:

- refuses any path outside the folder allowed for that role (`tests/` for the test writer, `app/` for the coder),
  including traversal tricks, and refuses to overwrite existing test files,
- parses every Python file and rejects syntax errors,
- refuses a change that removes or renames existing public names,
- rejects imports and calls the task has no business using (subprocess, sockets, network clients, `eval`,
  `exec`, `pickle` and similar), using the AST rather than text matching so it cannot be fooled by formatting,
- rejects content that looks like a credential,
- validates *all* files before writing *any*, so a rejection never leaves a half-written change.

Rejections are explained to the model and logged. Because the agent can't touch `.github/`, `scripts/`, `conftest.py` or `requirements.txt`, it can't weaken its checks, change CI or add a malicious dependency. That's the most important control against "fail a check, then edit the check".

**Execution.** By default (`SANDBOX=none`), model-written code runs *as you*, with no tokens in its environment, a timeout and resource limits. That stops accidents but isolates nothing: it can read any file you can. Bandit [30] and the content policy run first. With `SANDBOX=docker` it runs in a throwaway container (`Dockerfile.sandbox`) with no network or secrets, only the working copy mounted, no extra privileges and capped resources. Use it whenever someone else writes tickets. A container still shares your kernel (see 9.5).

**GitHub and CI.** The agent's token covers one repository, with the step 5 permissions and no workflow access. Branch protection [28] requires the checks, the AI review and optionally a human, and applies to admins too. CI has read-only permissions, timeouts, Bandit and `pip-audit` [31]. Dependabot keeps things current [27]. The example uses version tags; in real projects pin actions to commit SHAs.

**Secrets.** PR text, comments and error messages pass through `redact`, which removes the token and common credential formats.

**Resource abuse.** Limits on attempts, tokens, tool calls, processes and CI time each stop a different runaway.

**Audit.** Model calls (hashes only), tool calls, file writes, rejections, reviews, PRs and merges go to a Redis stream named `audit`, so you can ask later why a file was rejected:

```bash
make audit COUNT=50
```

**Surroundings.** Redis, the exporter, Prometheus and Grafana listen on `127.0.0.1` only. Redis has no password, so keep it that way, and change Grafana's `admin` password if others can reach the machine. Ollama has *no authentication*: never set `OLLAMA_HOST=0.0.0.0` without a firewall.

### 9.4 What this does not solve

- **Prompt injection isn't solved.** If strangers can file issues, keep the allowlist and a human merge gate.
- **Passing tests aren't correct code, and a clean scan isn't secure code.** A model wrote the tests, and Bandit misses logic flaws.
- **The default sandbox is light.** `SANDBOX=docker` helps a lot, but a container isn't a virtual machine.
- **The reviewer can be fooled** by the same text that fooled the coder.
- **A trusted author can be wrong or hacked.** Use multi-factor authentication.

### 9.5 If you take this beyond a demo

1. Turn on `SANDBOX=docker` (step 19) and, for anything shared or long-running, run the agent itself under a dedicated unprivileged user or in a virtual machine.
2. Replace the personal access token with a GitHub App using short-lived installation tokens scoped to one repository.
3. Add a `CODEOWNERS` entry so changes to `.github/`, `scripts/` and `conftest.py` always require a human, and use
   repository rulesets rather than a per-branch API call.
4. Turn on secret scanning with push protection and code scanning for the repository.
5. Ship the audit stream to storage the agent cannot modify.
6. Keep human approval for anything that touches authentication, payments or infrastructure, whatever the dashboard says.
7. Apply the *Agents Rule of Two* as a design check: an agent should combine at most two of "processes untrusted input",
   "accesses sensitive systems" and "changes state externally" [38]. This design deliberately keeps the model to the first
   and moves the other two into fixed code.

---

## 10. Watching the agents: metrics and Grafana

Without measurements you only have opinions, so this project records numbers from the first run.

A run is short-lived and Prometheus can only scrape things that stay up. So the agent writes results to Redis (on `localhost:6379`), and a separate exporter container turns them into metrics. History survives restarts as long as the Redis volume does. The code is small: `agent/metrics.py` writes and `agent/exporter.py` reads.

Each run is a small record: model, ticket, retrieval mode, result, failure reason, attempts, criteria met, total time and time per stage. Redis also keeps running totals per model of calls, tokens and generation time.

The dashboard answers the questions you'll care about:

- **Success rate:** how many tickets ended with green tests, all criteria covered and an approving review?
- **First-pass rate:** how often was the coder right with no feedback? Loops can rescue a weak first draft, at the cost of time.
- **Criteria satisfied:** the average share of the checklist done, failed runs included.
- **Generation speed:** tokens per second per model. A better model can still be too slow.
- **Attempts and minutes per ticket:** the cost of getting an answer.
- **Why runs failed:** the reason tells you what to fix:
  - `tests`: pytest kept failing, often a bad generated test or a weak coder
  - `ac_coverage`: a criterion had no passing test
  - `test_generation`: no usable tests were written
  - `guardrail`: every returned file was rejected
  - `ci`: GitHub Actions failed
  - `review`: the reviewer kept rejecting, so check its prompt
  - `lint` / `security`: ruff or Bandit problems persisted
  - `budget` / `context_overflow`: token limit reached, or a prompt didn't fit
  - `exception`: a crash, often a model never giving valid output
- **Where the time goes:** seconds per stage. Checks or indexing often take more than you expect.
- **Tokens per ticket and per stage:** the cost side (section 8).
- **Possible truncation and cache hits:** the first should read zero.
- **A table of every run**, to track down an odd number.

Prometheus stores and queries the data [33], and Grafana's dashboard is loaded from files, so it's ready on first start [34]. Raw metrics are at http://localhost:9090; they all start with `agentflow_`.

---

## 11. Comparing models and retrieval modes

`bench` runs the same tickets with several models and retrieval modes, as dry runs, so nothing goes to GitHub. It turns off the response cache, which would replay old answers and hide the variation you want to measure.

```bash
make bench ISSUES=1,2,3,4,5 RETRIEVALS=stuff,rag,agentic REPEAT=2   # use your own ticket numbers
```

That's 2 models × 3 modes × 5 tickets × 2 repeats = 60 runs, which takes a while. Start with two tickets and `REPEAT=1`. Repeats matter: the same model can pass once and fail the next time. Only the coder and planner change; the reviewer stays fixed for a fair comparison. To test another reviewer, change `REVIEWER_MODEL` and run again.

Results are labelled by model and mode, so they appear side by side. Read them in this order of importance:

1. **Success rate and criteria satisfied.** Does it work at all?
2. **Tokens and minutes per ticket.** What did it cost? The same success for half the tokens is better.
3. **First-pass rate and attempts.** How much did the loops rescue?
4. **Failure reasons.** Bad tests, bad code, a harsh reviewer or a budget stop?

The retrieval modes may land close together. On five files, "`stuff` is cheapest and retrieval isn't needed" is a useful lesson. Then ask what would change at 500 files; that's what retrieval is for.

The five sample tickets get harder, in the order `seed` creates them. 1 and 2 are straightforward. 3 has several error cases. 4 has a classic FastAPI trap: `/items/low-stock` must be declared before `/items/{item_id}`, or "low-stock" is read as an id. 5 involves rounding. I haven't run these models on these tickets, so finding out what passes is your exercise.

To read results fairly:

- Five tickets is a tiny sample; small differences are noise.
- "Success" means the checks and AI reviewer were satisfied, not that the code is perfect. Similar models wrote the tests and the code.
- Weak tests can make a model look good. The coverage check and reviewer reduce this but don't remove it.
- For rigour, add hidden human-written tests per ticket, as SWE-bench does [10].
- A model loading from disk or spilling to CPU looks slower than it is. Run a warm-up ticket and watch `ollama ps`.

---

## 12. Testing the agent itself

Real models are slow and don't repeat themselves. So we test the *workflow and guardrails* with a scripted fake model, and measure the *model* separately in Grafana. `tests/` does the first, with no model, GitHub or Docker:

- **A full loop:** the fake coder forgets the 404 case on ticket 1 and the reviewer rejects once. The test checks that attempt 1 fails checks, attempt 2 fails review and attempt 3 is published. A local Git repository replaces GitHub and an in-memory fake replaces Redis.
- **Control flow:** auto-merge, giving up at the attempt limit, switching to the stronger model, and parsing criteria with Windows line endings or a missing section.
- **Security:** untrusted authors get no model call or comment; dangerous code, syntax errors and credentials are rejected with nothing written; path tricks are refused; secrets are redacted.
- **Setup:** `doctor` reports missing models, and the Docker sandbox command has no network or token (the container isn't started).
- **Tokens and context:** the budget stops a runaway ticket, oversized prompts are refused, truncation is flagged, the cache avoids a second call, the tool loop stays within limits, and failure summaries keep the assertion lines.

Run them with:

```bash
make test
```

`integration/` tests the same parts against real services. `make test-graph`, `test-nodes`, `test-rag`, `test-workspace`, `test-llm` and `test-github-client` each run one area; `make test-integration` runs everything there.

Two are worth reading as documentation: the graph test and the full-cycle test.

### 12.1 The graph drawn from the real code

`integration/graph/test_build_graph.py` (`make test-graph`) builds the real graph, asks LangGraph to draw it (`get_graph().draw_mermaid()`), checks the stages and arrows, and writes [`integration/graph/graph.md`](integration/graph/graph.md), which GitHub renders as a diagram.

So the picture always matches the code. No model is called and GitHub isn't changed, but it needs Ollama, Redis and a token, and is skipped without them.

### 12.2 The full cycle: from upload to merge

[`integration/e2e/test_full_cycle.py`](integration/e2e/test_full_cycle.py) shows everything working together on real GitHub, models and Redis, printing each step:

| Step | What the test does | What you can see on GitHub |
|---|---|---|
| 1. Upload | Creates a throwaway public repository and pushes a clean copy of the service | The code on `master` |
| 2. Protect | Requires the four CI checks and `ai-review/approved` | The rule under Settings, Branches |
| 3. Ticket | Creates the "get a single item by id" issue | The issue and its acceptance criteria |
| 4. Doctor | Checks the environment, as `make doctor` does | |
| 5. Agent | Plans, writes tests and code, reviews, opens a pull request, waits for CI, merges | The pull request and the Actions run |
| 6. Verify | Checks the merge, the review status, the new files and the closed issue | The `ai-done` label |

**It needs:** `make up`, the models, `gh`, and a `GITHUB_TOKEN` with access to all repositories and **Administration** and **Workflows** write access on top of step 5. Remove these extra rights afterwards. `TARGET_REPO` is never touched, and auto-merge is on only inside the test.

**To look at the result on GitHub,** keep the repository:

```bash
make test-e2e IT_KEEP_REPO=1
```

The test prints the repository, issue and PR addresses. Look at the PR, then delete the repository. Without `IT_KEEP_REPO=1` it's deleted for you. The run takes several minutes and can fail for model reasons; the output says why.

Copy this pattern in your own agent projects: test orchestration and safety separately (fast, repeatable) from model quality (slow, statistical). A guardrail you've never seen fail may not work, so every control in section 9 has a test that triggers it.

---

## 13. How it will fail (and why that is fine)

Expect failures and learn to read them. The common ones:

**Wrong tests.** A misread criterion can produce a test no correct code can pass, so `tests` fails however the coder changes its answer. The attempt limit stops it, and the issue comment shows the output. A good improvement would be a step that rewrites tests after two identical failures.

**Fixing one thing, breaking another.** The loop usually corrects it, which is why existing tests run every time.

**A reviewer too strict or too lenient.** Read its comments, then adjust its instructions or use a stronger model.

**Wrong but valid output,** such as a forbidden path. The rejection is explained and the model retries. If it still can't, the run ends with `exception`.

**Slowness.** A 30B model may need minutes per stage. Check "Where the time goes" first. A smaller reviewer or planner helps, as does keeping both models loaded (section 8.4). Lowering `NUM_CTX` rarely helps.

**Budget or context limits.** `budget` and `context_overflow` are the guards working. Check prompt tokens per stage; usually the ticket is too long or the retrieval budget too high. Fix that before raising limits.

**Repeated guardrail rejections.** Look for `policy_violation` in the audit trail (`XRANGE audit`). Suspect the model or prompt, rarely the policy.

**A bad merge.** That's why branch protection exists and `AUTO_MERGE` defaults to `false`. Passing AI-written tests don't prove correctness, so grant autonomy gradually, to low-risk repositories first.

---

## 14. Limits and where to go next

**What this deliberately does not do.**

By default checks run on your machine with limits but no isolation; `SANDBOX=docker` adds a container without network (step 19; see also 9.5). Tools come from your virtual environment or the sandbox image. If a ticket needs a new package, you add it to the target's `requirements.txt` yourself, since the agent can't.

Tickets are handled one by one, and the agent doesn't update a branch when `master` moves on. Conflicting tickets would need a rebase step.

Agentic retrieval needs a planner that supports tool calling; otherwise it falls back to plain retrieval and records that.

**Ideas for extending it,** roughly by value:

- *Hidden human-written tests* per ticket, for honest comparison.
- *Test repair* when the same failure repeats, since bad tests are a common blocker.
- *A stronger sandbox,* such as a virtual machine.
- *Checkpoints and human approval:* LangGraph can save state [21], so a run could pause or resume after a crash.
- *Parallel sub-agents* for large tickets, trading tokens and complexity for speed.
- *The Model Context Protocol* [32] to share tools between agents.
- *Voting:* generate a few solutions and keep the best, when a wrong merge is costly.
- *A Jira adapter:* only `agent/github_client.py` and `intake` know about GitHub Issues.

---

## 15. Troubleshooting

Start with `make doctor`; it names most problems.

**Can't reach Ollama.** Check that it's running (`ollama serve` or the app). If you changed its address, set `OLLAMA_HOST` in `.env`. Keep it on localhost.

**`ModuleNotFoundError`.** Run `make setup`.

**Redis connection refused.** Run `make up`, then `make ps` should show four services up.

**A `.env` setting seems ignored.** Shell variables and `make` arguments win. Check with `env | grep -i -E "CODER|AUTO_MERGE|RETRIEVAL"`.

**`SANDBOX=docker` fails.** Run `make sandbox` and check that Docker is running. The container has no network on purpose.

**"model not found".** The name in `.env` must match `ollama list` exactly, including the tag.

**`exception`, no valid output from the model.** Try another or larger model and avoid reasoning models. If memory is tight, shrink the model rather than the context window (section 8).

**GitHub refuses the merge.** Usually a required check never reported. Job names in `ci.yml` must be `lint`, `security`, `tests` and `ac-coverage`.

**The run waits for CI and times out.** The token needs Actions (read).

**CI fails but local checks passed.** CI uses Python 3.12 and unpinned versions from `requirements.txt`. Compare and pin if needed. `pip-audit` runs only in CI.

**Grafana shows no data.** Only finished runs are exported. Check http://localhost:9100/metrics for `agentflow_` lines.

**Start over.** `make down-clean` and `make clean-data`.

---

## 16. Map of the repository

```
amodel/
  README.md                  this article
  Makefile                   one entry point for every command in this README (`make help`)
  docker-compose.yml         the metrics stack: Redis, exporter, Prometheus, Grafana (loopback only)
  Dockerfile.exporter        image for the exporter (the only part of the agent package that runs in Docker)
  Dockerfile.sandbox         optional throwaway image for running model-written code (SANDBOX=docker)
  requirements.txt           everything the agent needs on your machine, including the target's tools
  .env.example               every setting, with comments; copy to .env
  agent/
    __main__.py              entry point for `python -m agent`
    cli.py                   commands: run, watch, bench, doctor, seed; execute_run
    doctor.py                environment checks behind `python -m agent doctor`
    graph.py                 the LangGraph workflow and its routing rules
    nodes.py                 each step: intake, plan, tests, code, checks, review, publish, fail
    state.py                 the shared state passed between steps
    llm.py                   Ollama wrapper: structured output, token budget, context guard,
                             cache, bounded tool loop, metrics and audit
    rag.py                   chunking, embeddings, Chroma search, budget packing, the "stuff" baseline
    security.py              untrusted-text wrapping, author check, code policy (AST), redaction
    workspace.py             git (token via environment), file writing chokepoint, checks, sandbox
    github_client.py         everything that talks to GitHub's API
    metrics.py               run records, per-stage tokens and the audit stream in Redis
    exporter.py              turns Redis records into Prometheus metrics
    config.py                settings from environment variables
  monitoring/                Prometheus config and the provisioned Grafana dashboard
  scripts/protect_branch.sh  sets branch protection (auto or human mode)
  tests/                     fast tests with a scripted fake model; fixtures/ holds a clean copy of the service
  integration/               real-stack tests: graph, nodes, rag, workspace, llm, github_client, e2e
  target-repo/               the project the agent works on (push this to its own repo)
    app/                     the FastAPI inventory service
    tests/                   baseline tests
    conftest.py              fixtures and the acceptance-criteria tracking plugin
    scripts/check_ac_coverage.py   the acceptance-criteria gate
    .github/workflows/ci.yml       lint, security, tests and ac-coverage jobs (read-only token)
    .github/dependabot.yml         keeps dependencies and actions current
    issues/                  five sample tickets, easy to hard
```


---

## 17. What has and has not been verified

Here is plainly what has been checked and what hasn't.

**Covered by `make test`** with a scripted model and fake services: the retry and review loops, publishing to a local remote, auto-merge, the attempt limit, escalation, the guardrails (section 9) and token limits (section 8).

**Depends on your setup:** real models, GitHub and Actions, Docker and Grafana. `integration/` and `make test-e2e` cover most of this, so run them yourself. Likely problems are model names, token permissions and the dashboard.

The memory figures in section 8 are calculated from the published model configuration [20]; check yours with `ollama show` and `ollama ps`. Claims about model behaviour are modest on purpose: the dashboard lets you find out for yourself instead of taking my word.

---

## 18. References

**Agent design and orchestration**

1. Anthropic. *Building effective agents.* https://www.anthropic.com/engineering/building-effective-agents
2. Anthropic. *Effective context engineering for AI agents.* https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents
3. Yao, S. et al. *ReAct: Synergizing Reasoning and Acting in Language Models.* arXiv:2210.03629. https://arxiv.org/abs/2210.03629
4. Shinn, N. et al. *Reflexion: Language Agents with Verbal Reinforcement Learning.* arXiv:2303.11366. https://arxiv.org/abs/2303.11366
5. Madaan, A. et al. *Self-Refine: Iterative Refinement with Self-Feedback.* arXiv:2303.17651. https://arxiv.org/abs/2303.17651
6. Lewis, P. et al. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* arXiv:2005.11401. https://arxiv.org/abs/2005.11401
7. Zheng, L. et al. *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* arXiv:2306.05685. https://arxiv.org/abs/2306.05685
8. Panickssery, A. et al. *LLM Evaluators Recognize and Favor Their Own Generations.* arXiv:2404.13076. https://arxiv.org/abs/2404.13076
9. Chen, L., Zaharia, M., Zou, J. *FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance.* arXiv:2305.05176. https://arxiv.org/abs/2305.05176
10. Jimenez, C. E. et al. *SWE-bench: Can Language Models Resolve Real-World GitHub Issues?* arXiv:2310.06770. https://arxiv.org/abs/2310.06770

**Context windows, memory and performance**

11. Liu, N. F. et al. *Lost in the Middle: How Language Models Use Long Contexts.* Transactions of the ACL, 12, 2024. arXiv:2307.03172. https://arxiv.org/abs/2307.03172 and https://aclanthology.org/2024.tacl-1.9/
12. Hsieh, C.-P. et al. *RULER: What's the Real Context Size of Your Long-Context Language Models?* arXiv:2404.06654. https://arxiv.org/abs/2404.06654
13. Hong, K., Troynikov, A., Huber, J. *Context Rot: How Increasing Input Tokens Impacts LLM Performance.* Chroma technical report, July 2025. https://trychroma.com/research/context-rot
14. Dao, T. et al. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.* arXiv:2205.14135. https://arxiv.org/abs/2205.14135
15. Kwon, W. et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention.* arXiv:2309.06180. https://arxiv.org/abs/2309.06180
16. Ollama documentation. *Context length.* https://docs.ollama.com/context-length
17. Ollama documentation. *FAQ* (flash attention, KV cache quantization, parallelism). https://docs.ollama.com/faq
18. Ollama documentation. *Structured outputs.* https://docs.ollama.com/capabilities/structured-outputs
19. Ollama documentation. *Tool calling.* https://docs.ollama.com/capabilities/tool-calling
20. Qwen team. *Qwen3-30B-A3B model configuration (config.json).* https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json
21. LangChain. *LangGraph overview.* https://docs.langchain.com/oss/python/langgraph/overview

**Security**

22. OWASP GenAI Security Project. *Top 10 for LLM Applications* (2025 edition; the 2026 edition was published in August 2026). https://genai.owasp.org/llm-top-10/ and https://genai.owasp.org/resource/owasp-genai-llm-top-10-2026/
23. OWASP GenAI Security Project. *Top 10 for Agentic Applications.* https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications/
24. Willison, S. *The lethal trifecta for AI agents: private data, untrusted content, and external communication.* 16 June 2025. https://simonwillison.net/2025/jun/16/the-lethal-trifecta/
25. *Agentic AI and Security.* Article on martinfowler.com. https://martinfowler.com/articles/agentic-ai-security.html
26. Hines, K. et al. *Defending Against Indirect Prompt Injection Attacks With Spotlighting.* arXiv:2403.14720. https://arxiv.org/abs/2403.14720
27. GitHub Docs. *Secure use reference* (GitHub Actions). https://docs.github.com/en/actions/reference/security/secure-use
28. GitHub Docs. *About protected branches.* https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches
29. GitHub Docs. *REST API endpoints for commit statuses.* https://docs.github.com/en/rest/commits/statuses
30. Bandit documentation. https://bandit.readthedocs.io/
31. pip-audit (PyPA). https://github.com/pypa/pip-audit

**Tooling and observability**

32. Model Context Protocol. https://modelcontextprotocol.io
33. Prometheus. *Overview.* https://prometheus.io/docs/introduction/overview/
34. Grafana. *Provisioning.* https://grafana.com/docs/grafana/latest/administration/provisioning/
35. Chroma documentation. https://docs.trychroma.com/

**Practical notes used for specific claims**

36. Apache Camel manual, *Local AI providers* (notes that a different `num_ctx` makes Ollama reload the model and discard the prompt cache). https://camel.apache.org/manual/camel-jbang-ai-providers.html
37. Lyra. *Stop Guessing Your Context Budget: Practical KV Cache Sizing for Local LLMs.* DEV Community (formula for KV-cache size and the effect of 8-bit cache quantization). https://dev.to/lyraalishaikh/stop-guessing-your-context-budget-practical-kv-cache-sizing-for-local-llms-1d0o
38. SC Media. *Operating inside the lethal trifecta: blast radius reduction in AI agent deployments* (describes the Agents Rule of Two). https://www.scworld.com/native/operating-inside-the-lethal-trifecta-blast-radius-reduction-in-ai-agent-deployments

Reference 25 is an article hosted on Martin Fowler's site; check the byline on the page before citing it formally.
