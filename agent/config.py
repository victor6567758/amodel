"""All configuration comes from environment variables (see .env.example)."""
import os
from dataclasses import dataclass


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


RETRIEVAL_MODES = ("stuff", "rag", "agentic")


@dataclass(frozen=True)
class Settings:
    github_token: str
    target_repo: str            # "owner/name"
    base_branch: str
    ollama_host: str
    planner_model: str
    coder_model: str
    reviewer_model: str
    escalation_model: str       # optional bigger model for the last attempts ("" = disabled)
    escalate_after: int         # use the escalation model from this attempt number on
    embed_model: str
    redis_url: str
    workspace_dir: str
    chroma_dir: str
    max_attempts: int           # hard cap on coder invocations per ticket
    auto_merge: bool
    retrieval: str              # stuff | rag | agentic
    ci_timeout_s: int
    # --- context and token economics -------------------------------------------------
    num_ctx: int                # context window we ask Ollama for (keep it identical on every call)
    context_budget_tokens: int  # how many tokens of retrieved code we allow in a prompt
    max_run_tokens: int         # hard budget (prompt + output tokens) for one ticket
    tool_max_steps: int         # cap on tool calls in the agentic retrieval loop
    keep_alive: str             # how long Ollama keeps a model loaded
    cache_llm: bool             # cache identical model calls in Redis (never use while benchmarking)
    # --- security --------------------------------------------------------------------
    allowed_authors: tuple      # GitHub logins whose issues the agent may act on
    sandbox: str                # "none" = run checks as local subprocesses, "docker" = throwaway container
    sandbox_image: str          # image used when sandbox == "docker"


def load_settings() -> Settings:
    try:                       # read the .env file in the project root, if python-dotenv is installed
        from dotenv import load_dotenv
        load_dotenv(override=False)   # real environment variables always win over the file
    except ImportError:
        pass
    coder = os.getenv("CODER_MODEL", "qwen3-coder:30b")
    repo = os.getenv("TARGET_REPO", "")
    owner = repo.split("/")[0] if "/" in repo else ""
    authors = tuple(a.strip() for a in os.getenv("ALLOWED_ISSUE_AUTHORS", owner).split(",") if a.strip())
    retrieval = os.getenv("RETRIEVAL", "rag").strip().lower()
    if os.getenv("SANDBOX", "none").strip().lower() not in ("none", "docker"):
        raise ValueError("SANDBOX must be 'none' or 'docker'")
    if retrieval not in RETRIEVAL_MODES:
        raise ValueError(f"RETRIEVAL must be one of {RETRIEVAL_MODES}, got {retrieval!r}")
    return Settings(
        github_token=os.getenv("GITHUB_TOKEN", ""),
        target_repo=repo,
        base_branch=os.getenv("BASE_BRANCH", "master"),
        ollama_host=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
        planner_model=os.getenv("PLANNER_MODEL", coder),
        coder_model=coder,
        reviewer_model=os.getenv("REVIEWER_MODEL", "devstral:24b"),
        escalation_model=os.getenv("ESCALATION_MODEL", ""),
        escalate_after=int(os.getenv("ESCALATE_AFTER", "3")),
        embed_model=os.getenv("EMBED_MODEL", "nomic-embed-text"),
        redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
        workspace_dir=os.getenv("WORKSPACE_DIR", "./.workspace"),
        chroma_dir=os.getenv("CHROMA_DIR", "./.chroma"),
        max_attempts=int(os.getenv("MAX_ATTEMPTS", "5")),
        auto_merge=_bool("AUTO_MERGE", False),
        retrieval=retrieval,
        ci_timeout_s=int(os.getenv("CI_TIMEOUT_S", "900")),
        num_ctx=int(os.getenv("NUM_CTX", "32768")),
        context_budget_tokens=int(os.getenv("CONTEXT_BUDGET_TOKENS", "6000")),
        max_run_tokens=int(os.getenv("MAX_RUN_TOKENS", "250000")),
        tool_max_steps=int(os.getenv("TOOL_MAX_STEPS", "6")),
        keep_alive=os.getenv("OLLAMA_KEEP_ALIVE", "30m"),
        cache_llm=_bool("CACHE_LLM", False),
        allowed_authors=authors,
        sandbox=os.getenv("SANDBOX", "none").strip().lower(),
        sandbox_image=os.getenv("SANDBOX_IMAGE", "agentflow-sandbox"),
    )
