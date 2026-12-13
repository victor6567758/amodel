"""Integration test for agent/rag.py, wired exactly like execute_run() in agent/cli.py.

Everything is the PRODUCTION code path and the settings come from your .env:
    get_redis(REDIS_URL) -> RunRecorder -> LLM (OLLAMA_HOST, EMBED_MODEL) -> Workspace -> RepoIndex(CHROMA_DIR)
Only the repository is made up: a tiny sample repo is created under WORKSPACE_DIR and committed with git.

Needs: `docker compose up -d` (Redis) and Ollama with EMBED_MODEL pulled. If either is missing the test is skipped.
Cleanup removes everything the test created: the sample repo folder, its Chroma collection, and its Redis run record.

Run by hand from the project root:

    python -m pytest integration/rag -v -s
"""
import shutil
import subprocess
import uuid
from pathlib import Path

import chromadb
import pytest

from agent.llm import LLM
from agent.metrics import RunRecorder, get_redis
from agent.rag import RepoIndex
from agent.workspace import Workspace

# A tiny repository with three clearly different topics, so "did retrieval find the right
# place?" has an obvious answer. tests/ and scripts/ must NOT be indexed (see RepoIndex.build).
SAMPLE_REPO = {
    "README.md": "# Shop service\nSmall service for stock, prices and logins.\n",
    "app/pricing.py": '''"""Prices and discounts."""


def apply_discount(price: float, percent: float) -> float:
    """Reduce a product price by a percentage discount."""
    return round(price * (1 - percent / 100), 2)


def add_tax(price: float, rate: float = 0.2) -> float:
    """Add sales tax to a net price."""
    return round(price * (1 + rate), 2)


def format_price(price: float) -> str:
    return f"{price:.2f} EUR"
''',
    "app/auth.py": '''"""Passwords and login."""
import hashlib


def hash_password(password: str, salt: str) -> str:
    """Hash a password with a salt before storing it."""
    return hashlib.sha256((salt + password).encode()).hexdigest()


def verify_login(password: str, salt: str, stored_hash: str) -> bool:
    """Check a login attempt against the stored password hash."""
    return hash_password(password, salt) == stored_hash
''',
    "app/stock.py": '''"""Warehouse stock levels."""from agent.rag import RepoIndex


def reduce_stock(stock: dict, item: str, quantity: int) -> None:
    """Reduce the stock quantity of an item when it is sold."""
    if stock.get(item, 0) < quantity:
        raise ValueError("not enough stock")
    stock[item] -= quantity


def low_stock_items(stock: dict, threshold: int = 5) -> list[str]:
    """List items whose quantity is below the reorder threshold."""
    return [name for name, qty in stock.items() if qty < threshold]
''',
    "tests/test_pricing.py": (
        "from app.pricing import apply_discount\n\n\n"
        "def test_discount():\n    assert apply_discount(10, 50) == 5\n"
    ),
    "scripts/seed.py": "def seed_database():\n    pass\n",
}

# question asked in plain language  ->  (file, function) that should come back near the top
QUESTIONS = [
    ("how do I take a percentage off a product price", "app/pricing.py", "apply_discount"),
    ("store a password safely and check a login attempt", "app/auth.py", "hash_password"),
    ("decrease the quantity of an item after a sale", "app/stock.py", "reduce_stock"),
]


def step(title: str) -> None:
    print(f"\n=== {title}")


def first_line(chunk: str) -> str:
    """Retrieved chunks look like '### path' + a code fence + code; show path and first code line."""
    lines = chunk.splitlines()
    return f"{lines[0]}  |  {lines[2] if len(lines) > 2 else ''}"


# ----------------------------------------------------------------------------- setup / cleanup
@pytest.fixture
def run_id():
    return f"it-rag-{uuid.uuid4().hex[:6]}"          # same idea as the run id in cli.execute_run


@pytest.fixture
def redis_client(settings, run_id, services_ready):
    r = get_redis(settings.redis_url)                  # the real Redis from docker compose
    yield r
    r.delete(f"run:{run_id}")                          # cleanup: the record RunRecorder created
    r.srem("runs", run_id)
    print(f"\n[cleanup] removed Redis run record {run_id}")


@pytest.fixture
def recorder(redis_client, settings, run_id):
    return RunRecorder(redis_client, run_id, model=settings.embed_model, retrieval="rag", integration_test=1)


@pytest.fixture
def llm(settings, recorder, redis_client):
    return LLM(settings, recorder, cache=redis_client)    # same constructor call as cli.execute_run


@pytest.fixture
def workspace(settings, run_id, services_ready):
    """A git repository with SAMPLE_REPO committed, wrapped in the same Workspace class the agent uses."""
    root = Path(settings.workspace_dir) / run_id
    for rel, content in SAMPLE_REPO.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(content)
    for cmd in (["init", "-q"], ["add", "-A"],
                ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "sample"]):
        subprocess.run(["git", *cmd], cwd=root, check=True, capture_output=True)
    ws = Workspace(root, settings.target_repo, settings.github_token, settings.base_branch,
                   settings.sandbox, settings.sandbox_image)
    yield ws
    shutil.rmtree(root, ignore_errors=True)               # cleanup: the sample repo
    print(f"\n[cleanup] removed {root}")


@pytest.fixture
def index(settings, llm, workspace, recorder):
    """The production RepoIndex on the real CHROMA_DIR. Its collection is deleted afterwards."""
    idx = RepoIndex(settings.chroma_dir, llm, workspace)
    yield idx
    if idx.collection is not None:
        idx.chroma_client.delete_collection(idx.collection.name)  # cleanup: the sample repo's collection
        print(f"\n[cleanup] deleted Chroma collection {idx.collection.name}")
    chromadb.api.client.SharedSystemClient.clear_system_cache()


# ------------------------------------------------------------------------------------- the test
def test_index_a_repo_and_find_code_by_meaning(settings, services_ready, workspace, llm, index, recorder):
    print(f"\nOllama: {settings.ollama_host}  embed model: {settings.embed_model}  "
          f"Redis: {settings.redis_url}  Chroma: {settings.chroma_dir}")

    # ---- 1. chunking: one chunk per top-level function (pure Python, no model involved)
    step("1. chunk_python splits a file into whole functions")
    pricing_chunks = RepoIndex.chunk_python(SAMPLE_REPO["app/pricing.py"])
    for c in pricing_chunks:
        print("  chunk:", c.splitlines()[0])
    assert len(pricing_chunks) == 4                       # module docstring + 3 functions
    assert any(c.startswith("def apply_discount") for c in pricing_chunks)

    # ---- 2. embeddings: the real model turns text into vectors
    step("2. the embedding model returns one vector per text")
    vectors = llm.embed(["apply a discount", "hash a password"])
    print(f"  {len(vectors)} vectors, {len(vectors[0])} numbers each")
    assert len(vectors) == 2 and len(vectors[0]) > 100 and vectors[0] != vectors[1]

    # ---- 3. build the index for one commit
    step("3. RepoIndex.build embeds every chunk and stores it in Chroma")
    sha = workspace.head_sha()
    with recorder.stage("index"):                         # exactly what cli.execute_run does
        index.build(sha)
    stored = index.collection.get()
    paths = sorted({m["path"] for m in stored["metadatas"]})
    print(f"  collection {index.collection.name!r}: {index.collection.count()} chunks from {paths}")
    expected = sum(len(RepoIndex.chunk_python(t)) if p.endswith(".py") else len(RepoIndex.window_chunks(t))
                   for p, t in SAMPLE_REPO.items() if not p.startswith(("tests/", "scripts/")))
    assert index.collection.count() == expected
    assert paths == ["README.md", "app/auth.py", "app/pricing.py", "app/stock.py"]   # tests/ and scripts/ skipped
    assert index.collection.name == f"repo_{sha[:12]}"                              # keyed by commit

    # ---- 4. retrieval: ask in plain words, no keyword needs to match
    step("4. retrieve finds the right function for a plain-language question")
    for question, want_path, want_function in QUESTIONS:
        results = index.retrieve(question, k=3)
        print(f"  Q: {question}")
        for rank, chunk in enumerate(results, 1):
            print(f"     {rank}. {first_line(chunk)}")
        assert len(results) == 3                                                    # k is respected
        top2 = results[:2]
        assert any(want_path in c and f"def {want_function}" in c for c in top2), \
            f"expected {want_function} in {want_path} within the top 2 for: {question}"
        assert all("tests/" not in c.splitlines()[0] for c in results)              # tests never come back

    # ---- 5. pack: relevance order is kept, and the token budget is a hard limit
    step("5. pack fits the best chunks into a token budget")
    results = index.retrieve(QUESTIONS[0][0], k=6)
    small = RepoIndex.pack(results, budget_tokens=150)
    everything = RepoIndex.pack(results, budget_tokens=100_000)
    print(f"  budget 150 tokens -> {len(small)} chars, unlimited -> {len(everything)} chars")
    assert small and len(small) <= 150 * 3
    assert everything.startswith(results[0]) and len(small) < len(everything)
