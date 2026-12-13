"""Retrieval: give the model the *relevant* slice of the repo instead of all of it.

Chunks are whole top-level functions/classes (via the `ast` module), so a retrieved
chunk is a complete unit of meaning. Chunks are embedded with an Ollama embedding model
and stored in Chroma. The index is keyed by the base commit SHA, so it is built once per
commit and reused by every later run.

Everything lives in one class. The helpers that need no state are static methods, so they can be
used without building an index (the "stuff" retrieval mode has no Chroma at all).
"""
import ast
import itertools

import chromadb

from agent.llm import LLM
from agent.workspace import Workspace


class RepoIndex:

    def __init__(self, chroma_dir: str, llm: LLM, ws: Workspace):
        self.chroma_client = chromadb.PersistentClient(path=chroma_dir)
        self.llm, self.workspace = llm, ws
        self.collection = None

    # ---- public methods ----------------------------------------------------

    def build(self, sha: str) -> None:
        self.collection = self.chroma_client.get_or_create_collection(
            name=f"repo_{sha[:12]}", metadata={"hnsw:space": "cosine"})
        if self.collection.count() > 0:      # already indexed this commit
            return
        ids, docs, metas = [], [], []
        for path in self.workspace.source_files():
            if path.startswith(("tests/", "scripts/")) or path == "conftest.py":
                continue                       # tests are given to the test-writer directly
            text = self.workspace.read(path)
            pieces = self.chunk_python(text) if path.endswith(".py") else self.window_chunks(text)
            for i, piece in enumerate(pieces):
                ids.append(f"{path}#{i}")
                docs.append(piece)
                metas.append({"path": path})
        if docs:
            self.collection.add(ids=ids, documents=docs, metadatas=metas,
                                embeddings=self.llm.embed([f"{m['path']}\n{d}" for m, d in zip(metas, docs)]))

    def retrieve(self, query: str, k: int = 6) -> list[str]:
        """Most relevant chunks first. Returns a list so the caller can pack them into a token budget."""
        res = self.collection.query(query_embeddings=self.llm.embed([query]),
                                    n_results=min(k, self.collection.count()))
        return [f"### {m['path']}\n```python\n{d}\n```" for d, m in zip(res["documents"][0], res["metadatas"][0])]

    # ---- static methods ----------------------------------------------------

    @staticmethod
    def window_chunks(text: str, size: int = 60) -> list[str]:
        lines = text.splitlines()
        return ["\n".join(lines[i:i + size]) for i in range(0, len(lines), size) if lines[i:i + size]]

    @staticmethod
    def chunk_python(text: str) -> list[str]:
        try:
            tree = ast.parse(text)
        except SyntaxError:
            return RepoIndex.window_chunks(text)
        lines = text.splitlines()
        starts = []
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                first = min([node.lineno] + [d.lineno for d in node.decorator_list])
                starts.append(first - 1)
        if not starts:
            return [text] if text.strip() else []
        bounds = [0] + starts if starts[0] > 0 else starts
        bounds.append(len(lines))
        chunks = ["\n".join(lines[a:b]).strip() for a, b in itertools.pairwise(bounds)]
        return [c for c in chunks if c]

    @staticmethod
    def pack(chunks: list[str], budget_tokens: int, chars_per_token: int = 3) -> str:
        """Add chunks in relevance order until the token budget is used up. Relevance order matters:
        models use the start and end of a prompt better than the middle (Liu et al., 2024)."""
        out, used = [], 0
        for chunk in chunks:
            if used + len(chunk) > budget_tokens * chars_per_token:
                break
            out.append(chunk)
            used += len(chunk)
        return "\n\n".join(out)

    @staticmethod
    def stuff_context(ws: Workspace, budget_tokens: int = 4000, chars_per_token: int = 3) -> str:
        """The no-retrieval baseline: paste files into the prompt until the budget runs out."""
        budget_chars = budget_tokens * chars_per_token
        parts, used = [], 0
        for path in sorted(ws.source_files(), key=lambda p: (not p.startswith("app/"), p)):
            if path.startswith(("tests/", "scripts/")) or path == "conftest.py" or not path.endswith(".py"):
                continue
            text = ws.read(path)
            if used + len(text) > budget_chars:
                break
            parts.append(f"### {path}\n```python\n{text}\n```")
            used += len(text)
        return "\n\n".join(parts)