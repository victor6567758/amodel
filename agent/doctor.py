"""``python -m agent doctor``: verify the whole environment before you spend ten minutes on a run.

Everything lives in one class. Build it with the settings and (optionally) fake clients, then call
``run()``; the tests inject fakes, so no real service is needed.
"""
import shutil
import subprocess

from agent.config import Settings


class Doctor:
    """Environment checks: git, Redis, Ollama models, GitHub access and the sandbox image."""

    def __init__(self, settings: Settings, ollama_client=None, redis_client=None, github_client=None):
        self.settings = settings
        self.ollama_client, self.redis_client, self.github_client = ollama_client, redis_client, github_client

    # ---- public methods ----------------------------------------------------

    def check_redis(self) -> tuple[bool, str]:
        try:
            client = self.redis_client
            if client is None:
                from agent.metrics import get_redis
                client = get_redis(self.settings.redis_url)
            client.ping()
            return True, self.settings.redis_url
        except Exception as exc:  # noqa: BLE001 - any failure is a failed check
            return False, f"cannot reach Redis at {self.settings.redis_url} ({exc.__class__.__name__}). Did you run `docker compose up -d`?"

    def check_ollama(self) -> tuple[bool, str]:
        s = self.settings
        try:
            client = self.ollama_client
            if client is None:
                import ollama
                client = ollama.Client(host=s.ollama_host)
            installed = {m.model for m in client.list().models}
        except Exception as exc:  # noqa: BLE001
            return False, f"cannot reach Ollama at {s.ollama_host} ({exc.__class__.__name__}). Is `ollama serve` running?"
        needed = {s.planner_model, s.coder_model, s.reviewer_model}
        if s.retrieval in ("rag", "agentic"):
            needed.add(s.embed_model)
        if s.escalation_model:
            needed.add(s.escalation_model)
        missing = sorted(n for n in needed if self._with_tag(n) not in installed)
        if missing:
            return False, "missing models: " + ", ".join(f"`ollama pull {m}`" for m in missing)
        return True, f"{s.ollama_host}, models present: {', '.join(sorted(needed))}"

    def check_github(self) -> tuple[bool, str]:
        s = self.settings
        if not s.github_token or not s.target_repo:
            return False, "GITHUB_TOKEN and TARGET_REPO must be set in .env"
        try:
            client = self.github_client
            if client is None:
                from github import Auth, Github
                client = Github(auth=Auth.Token(s.github_token))
            repo = client.get_repo(s.target_repo)
            branch = repo.get_branch(s.base_branch)
        except Exception as exc:  # noqa: BLE001
            return False, f"cannot open {s.target_repo} / branch {s.base_branch} ({exc.__class__.__name__}): check the token's repository access and the names"
        protection = "protected" if getattr(branch, "protected", False) else "NOT protected (see step 6 of the README)"
        return True, f"{s.target_repo}, branch {s.base_branch} is {protection}"

    def check_sandbox(self) -> tuple[bool, str]:
        s = self.settings
        if s.sandbox != "docker":
            return True, "SANDBOX=none: checks run as local subprocesses (see the Security section)"
        try:
            proc = subprocess.run(["docker", "image", "inspect", s.sandbox_image], check=False, capture_output=True)
        except FileNotFoundError:
            return False, "SANDBOX=docker but the docker command was not found"
        if proc.returncode != 0:
            return False, f"image {s.sandbox_image} not found: docker build -f Dockerfile.sandbox -t {s.sandbox_image} ."
        return True, f"docker image {s.sandbox_image} (no network, capped resources)"

    def run(self) -> bool:
        checks = [
            ("git", self.check_git()),
            ("redis", self.check_redis()),
            ("ollama", self.check_ollama()),
            ("github", self.check_github()),
            ("sandbox", self.check_sandbox()),
        ]
        for name, (ok, detail) in checks:
            print(f"  [{'ok' if ok else 'FAIL'}] {name:8} {detail}")
        all_ok = all(ok for _, (ok, _) in checks)
        print("\nEverything looks ready." if all_ok else "\nFix the FAIL lines above, then run doctor again.")
        return all_ok

    # ---- static methods ----------------------------------------------------

    @staticmethod
    def check_git() -> tuple[bool, str]:
        path = shutil.which("git")
        return (bool(path), path or "git is not installed or not on PATH")

    @staticmethod
    def _with_tag(name: str) -> str:
        return name if ":" in name else f"{name}:latest"
