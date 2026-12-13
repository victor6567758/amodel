import os

import pytest

SETTING_NAMES = [
    "GITHUB_TOKEN", "TARGET_REPO", "BASE_BRANCH", "ALLOWED_ISSUE_AUTHORS", "OLLAMA_HOST", "PLANNER_MODEL",
    "CODER_MODEL", "REVIEWER_MODEL", "ESCALATION_MODEL", "ESCALATE_AFTER", "EMBED_MODEL", "OLLAMA_KEEP_ALIVE",
    "REDIS_URL", "WORKSPACE_DIR", "CHROMA_DIR", "MAX_ATTEMPTS", "AUTO_MERGE", "RETRIEVAL", "CI_TIMEOUT_S",
    "NUM_CTX", "CONTEXT_BUDGET_TOKENS", "MAX_RUN_TOKENS", "TOOL_MAX_STEPS", "CACHE_LLM", "SANDBOX", "SANDBOX_IMAGE",
]


@pytest.fixture(autouse=True)
def _isolated_settings(monkeypatch):
    import dotenv
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)   # never read .env
    for name in SETTING_NAMES:                                          # nor the shell environment
        if name in os.environ:
            monkeypatch.delenv(name)