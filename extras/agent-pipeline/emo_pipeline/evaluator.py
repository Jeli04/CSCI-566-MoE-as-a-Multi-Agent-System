import ast
import re
import subprocess
import tempfile
import time
import uuid
from pathlib import Path


def extract_code(text):
    fences = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL)
    if len(fences) > 1:
        return None
    code = (fences[0] if fences else text).strip()
    return code or None


RUNNER = '''import pathlib, sys, traceback
namespace = {"__name__": "__candidate__"}
try:
    exec(compile(pathlib.Path("/work/candidate.py").read_text(), "candidate.py", "exec"), namespace)
except BaseException:
    traceback.print_exc()
    sys.exit(11)
try:
    exec(compile(pathlib.Path("/work/tests.py").read_text(), "tests.py", "exec"), namespace)
except AssertionError:
    traceback.print_exc()
    sys.exit(10)
except BaseException:
    traceback.print_exc()
    sys.exit(12)
'''


class DockerEvaluator:
    simulated = False

    def __init__(self, image="python:3.11-slim", timeout=10, memory_mb=256):
        self.image, self.timeout, self.memory_mb = image, timeout, memory_mb

    def evaluate(self, text, tests):
        code = extract_code(text)
        if code is None:
            return {"status": "invalid_code", "detail": "Empty or ambiguous program"}
        try:
            ast.parse(code)
        except SyntaxError as exc:
            return {"status": "syntax_error", "detail": str(exc)}
        name = "emo-eval-" + uuid.uuid4().hex
        start = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="emo-eval-") as folder:
            root = Path(folder)
            (root / "candidate.py").write_text(code)
            (root / "tests.py").write_text(tests)
            (root / "runner.py").write_text(RUNNER)
            root.chmod(0o755)
            command = ["docker", "run", "--rm", "--pull=never", "--name", name,
                       "--network=none", "--read-only", "--cap-drop=ALL",
                       "--security-opt=no-new-privileges", "--pids-limit=32",
                       f"--memory={self.memory_mb}m", f"--memory-swap={self.memory_mb}m",
                       "--cpus=1", "--user=65534:65534", "--ulimit", "nofile=64:64",
                       "--tmpfs", "/tmp:rw,noexec,nosuid,size=16m",
                       "--mount", f"type=bind,src={root},dst=/work,readonly",
                       self.image, "python", "-I", "-B", "/work/runner.py"]
            try:
                # Discard candidate output; never buffer unlimited generated output.
                result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                        timeout=self.timeout, check=False)
                status = {0: "passed", 10: "tests_failed", 11: "runtime_error",
                          12: "runtime_error", 137: "resource_limit"}.get(result.returncode, "infrastructure_error")
                return {"status": status, "exit_code": result.returncode,
                        "seconds": time.perf_counter() - start}
            except subprocess.TimeoutExpired:
                # Remove only the unique container owned by this evaluation.
                subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=5, check=False)
                return {"status": "timeout", "seconds": time.perf_counter() - start}
            except OSError as exc:
                return {"status": "infrastructure_error", "detail": str(exc)}


class SimulatedEvaluator:
    """Exercises orchestration only. Does not execute code or claim test outcomes."""
    simulated = True

    def evaluate(self, text, tests):
        return {"status": "simulated", "detail": "No code executed; not research evidence"}
