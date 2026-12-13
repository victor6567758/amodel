# =============================================================================
# amodel - one entry point for the commands in README.md
#
#   make                      show every target
#   make setup                create .venv and install requirements.txt
#   make doctor               check git, Redis, Ollama, GitHub and the sandbox
#
# Targets use .venv/bin/python when that virtual environment exists, so no
# activation is needed. Override variables on the command line, for example:
#   make run ISSUE=4
#   make dry-run ISSUE=1 RETRIEVAL=agentic
#   make bench MODELS=qwen3-coder:30b,devstral:24b ISSUES=1,2 RETRIEVALS=stuff,rag
#   make protect-branch MODE=human
#   make test-e2e IT_KEEP_REPO=1
# =============================================================================

SHELL := /bin/bash
.DEFAULT_GOAL := help

VENV := .venv
ifeq ($(wildcard $(VENV)/bin/python),)
PY := python3
else
PY := $(VENV)/bin/python
endif
PYTEST := $(PY) -m pytest
RUFF   := $(PY) -m ruff
# the same interpreter, usable after `cd`
PY_ABS := $(if $(filter python3,$(PY)),python3,$(CURDIR)/$(PY))

# --- defaults (mirror README.md / .env.example) ------------------------------
ISSUE          ?= 1
INTERVAL       ?= 60
MODELS         ?= qwen3-coder:30b,devstral:24b
ISSUES         ?= 1,2
RETRIEVALS     ?= stuff,rag
REPEAT         ?= 1
RETRIEVAL      ?=
COUNT          ?= 20
MODE           ?= auto
CODER_MODEL    ?= $(or $(shell sed -n 's/^CODER_MODEL=//p' .env 2>/dev/null),qwen3-coder:30b)
REVIEWER_MODEL ?= $(or $(shell sed -n 's/^REVIEWER_MODEL=//p' .env 2>/dev/null),devstral:24b)
EMBED_MODEL    ?= $(or $(shell sed -n 's/^EMBED_MODEL=//p' .env 2>/dev/null),nomic-embed-text)
REPO           := $(shell sed -n 's/^TARGET_REPO=//p' .env 2>/dev/null)
BRANCH         := $(or $(shell sed -n 's/^BASE_BRANCH=//p' .env 2>/dev/null),master)

.PHONY: help setup env models publish-target pull-target up down down-clean ps logs sandbox doctor seed inspect test-e2e \
        seed-ready run dry-run watch bench protect-branch audit test test-all \
        test-integration test-graph test-nodes test-rag \
        test-workspace test-llm test-github-client lint check clean clean-data

# --- setup -------------------------------------------------------------------
help:  ## show this help
	@awk 'BEGIN {FS = ":.*## "}; /^[a-zA-Z0-9_-]+:.*## / {printf "  %-18s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup:  ## create .venv and install requirements.txt (README step 2)
	@test -d $(VENV) || python3 -m venv $(VENV)
	$(VENV)/bin/pip install --upgrade pip
	$(VENV)/bin/pip install -r requirements.txt

env:  ## create .env from .env.example if it is missing (README step 7)
	@test -f .env || (cp .env.example .env && echo "created .env from .env.example")

models:  ## pull the Ollama models (README step 3)
	ollama pull $(CODER_MODEL)
	ollama pull $(REVIEWER_MODEL)
	ollama pull $(EMBED_MODEL)

publish-target:  ## push target-repo/ to your empty GitHub repo: make publish-target REPO=owner/name (step 4)
	@test -n "$(REPO)" || { echo "usage: make publish-target REPO=owner/name"; exit 1; }
	cd target-repo && \
	{ test -d .git || git init -b $(BRANCH); } && \
	{ git remote get-url origin >/dev/null 2>&1 || git remote add origin git@github.com:$(REPO).git; } && \
	case "$$(git remote get-url origin)" in *$(REPO)*) ;; *) echo "target-repo/.git points to another repository; change or remove it first"; exit 1;; esac && \
	git add . && { git diff --cached --quiet || git commit -m "Initial inventory service"; } && \
	git push -u origin $(BRANCH)

pull-target:  ## update target-repo/ from GitHub after a merge (README step 14)
	git -C target-repo pull origin $(BRANCH)

# --- infrastructure ----------------------------------------------------------
up:  ## start Redis, exporter, Prometheus, Grafana (README step 8)
	docker compose up -d --build

down:  ## stop the metrics stack, keep stored metrics
	docker compose down

down-clean:  ## stop the metrics stack and delete stored metrics (README step 21)
	docker compose down -v

ps:  ## show the state of the metrics stack
	docker compose ps

logs:  ## follow the logs of the metrics stack
	docker compose logs -f

sandbox:  ## build the no-network sandbox image (README step 19)
	docker build -f Dockerfile.sandbox -t agentflow-sandbox .

# --- the agent ---------------------------------------------------------------
doctor:  ## check git, Redis, Ollama, GitHub and the sandbox (README step 9)
	$(PY) -m agent doctor

seed:  ## create the demo issues in the target repo (README step 10)
	$(PY) -m agent seed

seed-ready:  ## create the demo issues labelled ai-ready (README step 18)
	$(PY) -m agent seed --ready

run:  ## work one ticket: make run ISSUE=1 [RETRIEVAL=agentic] (README step 12)
	$(PY) -m agent run --issue $(ISSUE) $(if $(RETRIEVAL),--retrieval $(RETRIEVAL))

dry-run:  ## plan, code and check without writing to GitHub (README step 11)
	$(PY) -m agent run --issue $(ISSUE) --dry-run $(if $(RETRIEVAL),--retrieval $(RETRIEVAL))

watch:  ## poll for ai-ready issues (README step 18)
	$(PY) -m agent watch --interval $(INTERVAL)

bench:  ## compare models and retrieval modes (README step 17)
	$(PY) -m agent bench --models "$(MODELS)" --issues "$(ISSUES)" --retrieval "$(RETRIEVALS)" --repeat $(REPEAT)

inspect:  ## show what the newest run changed and re-run its tests (README step 12)
	@dir=$$(ls -dt .workspace/*/ 2>/dev/null | head -1); \
	test -n "$$dir" || { echo "no runs yet"; exit 1; }; \
	cd "$$dir" || exit 1; echo "== $$dir"; git status --short; git diff origin/$(BRANCH) -- app/; \
	cat tests/test_issue_*.py 2>/dev/null; $(PY_ABS) -m pytest -q

protect-branch:  ## protect the target branch: make protect-branch MODE=auto|human (README step 6)
	@test -n "$(REPO)" || { echo "TARGET_REPO is empty: set it in .env"; exit 1; }
	scripts/protect_branch.sh "$(REPO)" "$(MODE)" "$(BRANCH)"

audit:  ## print the most recent audit records (README step 12)
	docker compose exec redis redis-cli XREVRANGE audit + - COUNT $(COUNT)

# --- tests -------------------------------------------------------------------
test:  ## unit tests: fake model, fake GitHub, fakeredis (section 12)
	$(PYTEST) -q tests

# Directory discovery, not a hardcoded list: a new integration/<name>/ folder is picked up automatically.
# github_client is included; it skips itself when GITHUB_TOKEN is unset, otherwise it needs admin rights
# and creates (then deletes) throwaway public repositories.
test-integration:  ## every suite under integration/, including real GitHub (slow, needs admin)
	$(PYTEST) -v integration

test-e2e:  ## full cycle on real services: upload, issue, agent, PR, CI, auto-merge (needs admin)
	$(PYTEST) -v -s integration/e2e

test-graph:  ## integration: the LangGraph flow against real Redis
	$(PYTEST) -q integration/graph

test-nodes:  ## integration: nodes against real Redis
	$(PYTEST) -q integration/nodes

test-rag:  ## integration: Chroma and Ollama embeddings
	$(PYTEST) -q integration/rag

test-workspace:  ## integration: git, checks and sandbox on a scratch repo
	$(PYTEST) -q integration/workspace

test-llm:  ## integration: Ollama structured output, cache and budgets
	$(PYTEST) -q integration/llm

test-github-client:  ## integration: real GitHub; needs admin rights and creates repos
	$(PYTEST) -q integration/github_client

test-all:  ## every test in one run: tests + integration, including real GitHub (slow)
	$(PYTEST) -v -s tests integration

# --- housekeeping ------------------------------------------------------------
lint:  ## ruff check agent, tests and integration
	$(RUFF) check agent tests integration

check: lint test  ## what CI would run: lint + unit tests

clean: clean-data  ## remove caches, run clones and the vector index
	find . -path ./.venv -prune -o -type d -name __pycache__ -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache

clean-data:  ## delete workspace clones and the vector index (README step 21)
	rm -rf .workspace .chroma
