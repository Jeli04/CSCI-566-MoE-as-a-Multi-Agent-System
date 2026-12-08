import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

LC_RUNNER_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "lc_runner.py"
)
MAX_WRITTEN_FILE_BYTES = 256 * 1024 * 1024
MAX_CHILD_PROCESSES = 512
STDERR_TAIL_BYTES = 2000


def limits_set_in_child(memory_limit_mb):
    def set_limits():
        os.setsid()
        if memory_limit_mb:
            memory_limit_bytes = int(memory_limit_mb) * 1024 * 1024
            resource.setrlimit(
                resource.RLIMIT_AS, (memory_limit_bytes, memory_limit_bytes)
            )
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(
            resource.RLIMIT_FSIZE, (MAX_WRITTEN_FILE_BYTES, MAX_WRITTEN_FILE_BYTES)
        )
        resource.setrlimit(
            resource.RLIMIT_NPROC, (MAX_CHILD_PROCESSES, MAX_CHILD_PROCESSES)
        )

    return set_limits


def child_environment():
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
    }


def kill_process_group(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def tail_of_file(open_file, tail_bytes):
    open_file.seek(0, os.SEEK_END)
    open_file.seek(max(0, open_file.tell() - tail_bytes))
    return open_file.read().decode("utf-8", "replace")


def run_limited(command, timeout, memory_limit_mb=None, stdout_path=None, cwd=None):
    stdout = open(stdout_path, "wb") if stdout_path else subprocess.DEVNULL
    stderr_file = tempfile.TemporaryFile()
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr_file,
            cwd=cwd,
            preexec_fn=limits_set_in_child(memory_limit_mb),
            env=child_environment(),
        )
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            kill_process_group(process)
            return process.returncode, True, ""
        return process.returncode, False, tail_of_file(stderr_file, STDERR_TAIL_BYTES)
    finally:
        stderr_file.close()
        if stdout_path:
            stdout.close()


def run_lc(spec, timeout=30, memory_limit_mb=2048):
    work_dir = tempfile.mkdtemp(prefix="lc_")
    try:
        spec_path = os.path.join(work_dir, "spec.json")
        result_path = os.path.join(work_dir, "result.json")
        with open(spec_path, "w") as spec_file:
            json.dump(spec, spec_file)
        returncode, timed_out, stderr_tail = run_limited(
            [sys.executable, "-s", LC_RUNNER_PATH, spec_path, result_path],
            timeout=timeout,
            memory_limit_mb=memory_limit_mb,
            cwd=work_dir,
        )
        if timed_out:
            return {"status": "timeout", "tests": [], "error": "global timeout"}
        if not os.path.exists(result_path):
            return {
                "status": "runtime_error",
                "tests": [],
                "error": f"runner crashed (rc={returncode}): {stderr_tail[-300:]}",
            }
        with open(result_path) as result_file:
            return json.load(result_file)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def parallel_map(function, items, workers):
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        return list(executor.map(function, items))
