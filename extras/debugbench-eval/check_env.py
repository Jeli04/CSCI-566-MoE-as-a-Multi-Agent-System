#!/usr/bin/env python3
import os
import shutil
import sys

MIN_PYTHON = (3, 9)
TESTED_TRANSFORMERS_VERSION = "4.57.1"
REQUIRED_PACKAGES = (
    "torch",
    "transformers",
    "accelerate",
    "huggingface_hub",
    "pyarrow",
    "sortedcontainers",
)
EMO_BFLOAT16_GB = 27.2
EMO_DOWNLOAD_GB = 54.3
KV_CACHE_GB = 4
SPARE_DISK_GB = 10
MIN_RAM_GB = 32

failed = False


def report(status, message):
    global failed
    failed = failed or status == "FAIL"
    print(f"[{status:>4}] {message}")


def check_python():
    version = sys.version_info
    report(
        "ok" if version >= MIN_PYTHON else "FAIL",
        f"python {version.major}.{version.minor}.{version.micro} (need >= 3.9)",
    )


def check_packages():
    for package in REQUIRED_PACKAGES:
        try:
            version = getattr(__import__(package), "__version__", "?")
        except ImportError:
            report("FAIL", f"{package} not installed (pip install -r requirements.txt)")
            continue
        if package == "transformers" and version != TESTED_TRANSFORMERS_VERSION:
            report(
                "warn",
                f"{package} {version} "
                f"(pipeline was tested with {TESTED_TRANSFORMERS_VERSION})",
            )
        else:
            report("ok", f"{package} {version}")


def check_gpu():
    import torch

    if not torch.cuda.is_available():
        report(
            "FAIL", "no CUDA GPU visible to torch (nvidia-smi? CUDA build of torch?)"
        )
        return
    free_gb = 0
    for gpu in range(torch.cuda.device_count()):
        free_bytes, total_bytes = torch.cuda.mem_get_info(gpu)
        free_gb += free_bytes / 1e9
        report(
            "ok",
            f"GPU {gpu}: {torch.cuda.get_device_name(gpu)}, "
            f"{free_bytes / 1e9:.1f} GB free of {total_bytes / 1e9:.1f} GB",
        )
    needed_gb = EMO_BFLOAT16_GB + KV_CACHE_GB
    if free_gb >= needed_gb:
        report(
            "ok", f"EMO in bfloat16 (~{EMO_BFLOAT16_GB:.0f} GB) + KV cache fits on GPU"
        )
    else:
        report(
            "warn",
            f"only {free_gb:.1f} GB GPU memory free; EMO needs ~{needed_gb:.0f} GB. "
            "It will still run with --max-gpu-mem <N>GiB (rest offloaded to CPU RAM) "
            "but much more slowly.",
        )
    if not torch.cuda.is_bf16_supported():
        report("warn", "GPU lacks bfloat16; use --dtype float16")


def check_local_checkpoint(checkpoint_dir):
    shards = [
        name for name in os.listdir(checkpoint_dir) if name.endswith(".safetensors")
    ]
    has_config = os.path.exists(os.path.join(checkpoint_dir, "config.json"))
    shards_gb = (
        sum(os.path.getsize(os.path.join(checkpoint_dir, name)) for name in shards)
        / 1e9
    )
    report(
        "ok" if has_config and shards else "FAIL",
        f"local EMO checkpoint {checkpoint_dir}: "
        f"config.json {'found' if has_config else 'MISSING'}, "
        f"{len(shards)} safetensors shards, {shards_gb:.1f} GB",
    )


def check_disk():
    hf_home = os.environ.get("HF_HOME") or os.path.expanduser("~/.cache/huggingface")
    os.makedirs(hf_home, exist_ok=True)
    free_gb = shutil.disk_usage(hf_home).free / 1e9
    checkpoint_dir = os.environ.get("EMO_MODEL")
    if checkpoint_dir and os.path.isdir(checkpoint_dir):
        check_local_checkpoint(checkpoint_dir)
        report(
            "ok",
            f"HF cache {hf_home}: {free_gb:.0f} GB free (no model download needed)",
        )
    else:
        report(
            "ok" if free_gb > EMO_DOWNLOAD_GB + SPARE_DISK_GB else "FAIL",
            f"HF cache {hf_home}: {free_gb:.0f} GB free "
            f"(model download is {EMO_DOWNLOAD_GB:.0f} GB)",
        )
    debugbench_json = os.environ.get("DEBUGBENCH_JSON")
    if debugbench_json:
        report(
            "ok" if os.path.exists(debugbench_json) else "FAIL",
            f"DEBUGBENCH_JSON={debugbench_json}",
        )


def check_ram():
    try:
        ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError):
        return
    report(
        "ok" if ram_gb >= MIN_RAM_GB else "warn",
        f"RAM {ram_gb:.0f} GB (loading shards needs ~30 GB headroom)",
    )


def main():
    check_python()
    check_packages()
    try:
        check_gpu()
    except Exception as error:
        report("FAIL", f"torch check failed: {error}")
    check_disk()
    check_ram()
    report("ok", f"CPUs: {os.cpu_count() or 1} (test execution parallelism)")
    print("\nNOT READY - fix the FAIL lines above" if failed else "\nREADY")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
