"""Everything that touches the file system and git. Agents never run shell commands themselves."""
import ast
import base64
import json
import os
import re
import resource
import subprocess
import sys
import uuid
from pathlib import Path

from agent.security import PolicyViolation, Security


class PathNotAllowed(PolicyViolation):
    pass




class Workspace:

    def __init__(self, root: Path, repo: str, token: str, base_branch: str,
                 sandbox: str = "none", sandbox_image: str = "agentflow-sandbox"):
        self.root, self.repo, self.token, self.base_branch = root, repo, token, base_branch
        self.sandbox, self.sandbox_image = sandbox, sandbox_image

    # ---- public methods ----------------------------------------------------

    def git(self, *args: str, check: bool = True, auth: bool = False) -> str:
        proc = subprocess.run(["git", *args], check=False, cwd=self.root, capture_output=True, text=True,
                              env=self._auth_env() if auth else None)
        if check and proc.returncode != 0:
            raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
        return proc.stdout

    def clone(self) -> None:
        self.root.parent.mkdir(parents=True, exist_ok=True)
        # No token in the URL and none written to .git/config: it only lives in this process's environment.
        subprocess.run(["git", "clone", "--quiet", "--branch", self.base_branch,
                        f"https://github.com/{self.repo}.git", str(self.root)], check=True, env=self._auth_env())
        self.git("config", "user.name", "agentic-dev-flow")
        self.git("config", "user.email", "agent@users.noreply.github.com")

    def head_sha(self) -> str:
        return self.git("rev-parse", "HEAD").strip()

    def new_branch(self, name: str) -> None:
        self.git("checkout", "-b", name)

    def staged_diff(self) -> str:
        self.git("add", "-A")
        return self.git("diff", "--cached")

    def changed_files(self, prefix: str) -> list[str]:
        """Files under `prefix` that are new or modified compared with the base commit."""
        out = self.git("status", "--porcelain", "--untracked-files=all", "--", prefix)
        return [line[3:].strip() for line in out.splitlines() if line.strip()]

    def protected_names(self) -> dict[str, list[str]]:
        """Names that conftest.py and the tests import from app modules, e.g. {'app/store.py': ['store']}."""
        found: dict[str, set[str]] = {}
        files = [self.root / "conftest.py", *sorted(self.root.glob("tests/**/*.py"))]
        for path in files:
            try:
                tree = ast.parse(path.read_text())
            except (OSError, SyntaxError):
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("app."):
                    found.setdefault(node.module.replace(".", "/") + ".py", set()).update(a.name for a in node.names)
        return {k: sorted(v) for k, v in sorted(found.items())}

    def commit_and_push(self, branch: str, message: str) -> str:
        self.git("add", "-A")
        self.git("commit", "-m", message)
        self.git("push", "--set-upstream", "origin", branch, auth=True)
        return self.head_sha()

    def read(self, rel: str, limit: int = 20000) -> str:
        p = self.root / rel
        return p.read_text()[:limit] if p.is_file() else ""

    def source_files(self) -> list[str]:
        out = self.git("ls-files").splitlines()
        return [f for f in out if f.endswith((".py", ".md", ".toml", ".txt")) and not f.startswith(".ac/")]

    def write_files(self, files: list[dict], allowed_prefixes: tuple[str, ...],
                    allow_overwrite: bool = True) -> list[str]:
        """Write model-produced files and return the paths written.

        This is a guardrail, not politeness: an agent that may only touch app/ or tests/
        cannot edit CI workflows, scripts, or dependencies to make its own work "pass".
        All paths are validated first, so a bad path means nothing is written.
        """
        checked = []
        for f in files:
            rel = os.path.normpath(f["path"]).replace("\\", "/")
            if rel.startswith(("/", "..")) or ".." in rel.split("/"):
                raise PathNotAllowed(f"unsafe path: {f['path']}")
            if not rel.startswith(allowed_prefixes):
                raise PathNotAllowed(f"{rel} is outside the allowed folders {list(allowed_prefixes)}")

            real = (self.root / rel).resolve()
            root = self.root.resolve()
            if not real.is_relative_to(root) or not real.relative_to(root).as_posix().startswith(allowed_prefixes):
                raise PathNotAllowed(f"{rel} is a link that leads outside the allowed folders")
            if not allow_overwrite and (self.root / rel).exists():
                raise PathNotAllowed(f"{rel} already exists; create a NEW file instead of replacing it")

            problems = Security.check_file(rel, f["content"])
            if problems:
                raise PolicyViolation("; ".join(problems))

            if allow_overwrite and rel.endswith(".py") and (self.root / rel).exists():
                old_text = (self.root / rel).read_text()
                gone = Security.removed_public_names(old_text, f["content"])
                if gone:                      # e.g. renaming `store`, which conftest.py imports
                    old = Security.public_definitions(old_text)
                    originals = "; ".join(f"`{old[n]}`" for n in gone)
                    raise PolicyViolation(f"{rel}: you removed or renamed existing names {gone}. The original file has: "
                                          f"{originals}. conftest.py, the tests and other modules import these exact "
                                          "names: keep those lines exactly as they are and only add new code.")
            checked.append((rel, f["content"]))
        for rel, content in checked:
            target = self.root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
        return [rel for rel, _ in checked]

    def write_json(self, rel: str, data: dict) -> None:
        target = self.root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(data, indent=2) + "\n")

    def run_checks(self, issue_number: int) -> dict:
        """Run exactly what CI runs: ruff, bandit, pytest, AC coverage.

        The process gets no secrets (stripped environment) and hard resource limits. This is a
        lightweight sandbox; for hostile input use a separate container without network access.
        """
        env = {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", "/tmp"),
               "PYTHONDONTWRITEBYTECODE": "1"}
        (self.root / "ac_results.json").unlink(missing_ok=True)

        def run(cmd, timeout):
            if self.sandbox == "docker":
                name = f"agentflow-{uuid.uuid4().hex[:8]}"
                full = self._docker_command(cmd, name)
                # the docker client needs a few variables; the container gets only what -e gives it
                run_env = {k: v for k, v in os.environ.items()
                           if k in ("PATH", "HOME", "DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG")}
                preexec = None
            else:
                name, full, run_env, preexec = "", cmd, env, self._limit_resources
            try:
                p = subprocess.run(full, check=False, cwd=self.root, env=run_env, capture_output=True, text=True,
                                   timeout=timeout, preexec_fn=preexec)
                return p.returncode, (p.stdout + p.stderr).strip()
            except subprocess.TimeoutExpired:
                if name:                                  # killing the client does not stop the container
                    subprocess.run(["docker", "rm", "-f", name], check=False, capture_output=True)
                return 1, f"TIMEOUT after {timeout}s: {' '.join(cmd)}"

        run([sys.executable, "-m", "ruff", "check", "--fix", "--quiet", ".", ],60)  # import order etc.: no model needed
        lint_rc, lint_out = run([sys.executable, "-m", "ruff", "check", "."], 60)
        sec_rc, sec_out = run([sys.executable, "-m", "bandit", "-q", "-r", "app", "-ll"], 60)
        test_rc, test_out = run([sys.executable, "-m", "pytest", "-q", "--maxfail=5", "-p", "no:cacheprovider"], 180)
        summary_path = self.root / ".ac_summary.json"
        ac_rc, ac_out = run([sys.executable, "scripts/check_ac_coverage.py", "--ac-file",
                             f".ac/issue-{issue_number}.json", "--summary-json", ".ac_summary.json"], 30)
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else {"total": 0, "passed": 0}
        summary_path.unlink(missing_ok=True)

        failed = [k for k, rc in (("lint", lint_rc), ("security", sec_rc), ("tests", test_rc),
                                  ("ac_coverage", ac_rc)) if rc != 0]
        kind = failed[0] if failed else ""
        report = (f"## ruff\n{lint_out[-1200:]}\n\n## bandit\n{sec_out[-1200:]}\n\n"
                  f"## pytest\n{self.compact_pytest(test_out)}\n\n## acceptance criteria\n{ac_out[-800:]}")
        return {"passed": not failed, "kind": kind, "report": report, "ac": summary}

    # ---- private methods ---------------------------------------------------

    def _auth_env(self) -> dict:
        """Credentials for network git commands, passed through the environment of that one process."""
        if not self.token:
            return dict(os.environ)
        header = base64.b64encode(f"x-access-token:{self.token}".encode()).decode()
        return {**os.environ, "GIT_CONFIG_COUNT": "1",
                "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
                "GIT_CONFIG_VALUE_0": f"AUTHORIZATION: basic {header}", "GIT_TERMINAL_PROMPT": "0"}

    def _docker_command(self, cmd: list[str], name: str) -> list[str]:
        """Wrap a command so it runs in a throwaway container: no network, no secrets, capped resources."""
        inner = ["python" if part == sys.executable else part for part in cmd]
        return ["docker", "run", "--rm", "--name", name,
                "--network", "none", "--memory", "2g", "--cpus", "2", "--pids-limit", "256",
                "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                "--user", f"{os.getuid()}:{os.getgid()}",
                "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "HOME=/tmp",
                "-v", f"{self.root.resolve()}:/work", "-w", "/work", self.sandbox_image, *inner]

    # ---- static methods ----------------------------------------------------

    @staticmethod
    def compact_pytest(output: str, max_lines: int = 60) -> str:
        """Keep what a model needs to fix a failure (names, assertion lines, summary) and drop the noise.
        Passing this to the coder instead of the raw log is one of the cheapest token savings there is."""
        keep = [ln for ln in output.splitlines()
                if ln.startswith(("FAILED", "ERROR", "E  ", "E   ", "____"))
                or re.search(r"\d+ (passed|failed|error)", ln)]
        return "\n".join(keep[:max_lines]) if keep else output[-1500:]

    @staticmethod
    def slugify(text: str, limit: int = 40) -> str:
        return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:limit] or "change"

    @staticmethod
    def _limit_resources() -> None:
        """Applied to every process that runs model-written code: caps CPU time, file size and memory."""
        for res, limit in ((resource.RLIMIT_CPU, 120), (resource.RLIMIT_FSIZE, 50 * 1024 * 1024),
                           (resource.RLIMIT_AS, 6 * 1024 ** 3)):
            try:
                resource.setrlimit(res, (limit, limit))
            except (ValueError, OSError):  # e.g. RLIMIT_AS is not enforced on macOS
                pass
