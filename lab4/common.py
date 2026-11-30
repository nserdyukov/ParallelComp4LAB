"""Общие функции для скриптов замеров ЛР №4."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


def run_mpi(script: Path, procs: int, args: list[str], cwd: Path | None = None,
            timeout: int = 600) -> dict:
    """Запускает python-скрипт через mpiexec и возвращает stdout/stderr/код возврата."""
    cmd = ["mpiexec", "-n", str(procs), "python3", str(script)] + args
    try:
        result = subprocess.run(cmd, cwd=str(cwd or script.parent),
                                capture_output=True, text=True, timeout=timeout)
        return {
            "returncode": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "cmd": " ".join(cmd),
        }
    except subprocess.TimeoutExpired as e:
        return {
            "returncode": -1,
            "stdout": e.stdout.decode() if e.stdout else "",
            "stderr": e.stderr.decode() if e.stderr else "",
            "cmd": " ".join(cmd),
            "timeout": True,
        }


def parse_time_from_output(stdout: str, key: str) -> float | None:
    """Извлекает время из вывода программы по ключу, например 'время ядра: 0.012345 с'."""
    import re
    m = re.search(rf"{re.escape(key)}\s*[:=]\s*([0-9.]+)", stdout)
    if m:
        return float(m.group(1))
    return None


def write_array(path: Path, data: np.ndarray, binary: bool) -> None:
    if binary:
        data.tofile(path)
    else:
        np.savetxt(path, data, fmt="%.8f")


def read_array(path: Path, count: int) -> np.ndarray:
    if path.stat().st_size == count * 8:
        return np.fromfile(path, dtype=np.float64)
    return np.fromfile(path, dtype=np.float64, sep=" ")
