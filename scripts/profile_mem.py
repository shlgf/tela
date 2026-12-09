#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes
import dataclasses
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

MIB = 1024 * 1024
KIB = 1024
NVML_ERROR_INSUFFICIENT_SIZE = 7
NVML_VALUE_NOT_AVAILABLE = (1 << 64) - 1


@dataclasses.dataclass(frozen=True)
class Budget:
    max_wall_s: float | None = None
    max_rss_mb: float | None = None
    max_pss_mb: float | None = None
    max_swap_mb: float | None = None
    max_major_faults: int | None = None
    max_minor_faults: int | None = None
    max_read_mb: float | None = None
    max_write_mb: float | None = None
    max_rchar_mb: float | None = None
    max_wchar_mb: float | None = None
    max_vram_mb: float | None = None
    max_vram_delta_mb: float | None = None
    max_vram_leak_mb: float | None = None
    max_fds: int | None = None
    max_vmas: int | None = None
    max_threads: int | None = None
    max_syscw: int | None = None
    warm_max_write_mb: float | None = None
    warm_max_wall_s: float | None = None
    warm_max_major_faults: int | None = None
    warm_max_read_mb: float | None = None
    warm_max_rss_mb: float | None = None
    forbid_nonzero: bool = False
    forbid_oom: bool = False
    forbid_orphans: bool = False
    timeout_s: float | None = None


@dataclasses.dataclass
class RunMetrics:
    run_index: int
    label: str
    exit_code: int
    signal_name: str | None
    status: str
    timed_out: bool
    oom_killed: bool
    cgroup_oom_kills: int
    wall_s: float
    cpu_user_s: float
    cpu_sys_s: float
    peak_rss_mb: float
    peak_pss_mb: float | None
    peak_private_dirty_mb: float | None
    peak_swap_mb: float
    peak_vm_mb: float
    cgroup_peak_mb: float | None
    major_faults: int
    minor_faults: int
    read_mb: float
    write_mb: float
    cancelled_write_mb: float
    rchar_mb: float
    wchar_mb: float
    syscr: int
    syscw: int
    fs_in_mb: float
    fs_out_mb: float
    cgroup_io_read_mb: float | None
    cgroup_io_write_mb: float | None
    peak_fds: int
    peak_vmas: int
    peak_threads: int
    orphan_pids: list[int]
    orphan_count: int
    gpu_available: bool
    gpu_index: int | None
    baseline_vram_mb: float | None
    peak_vram_mb: float | None
    peak_gpu_delta_mb: float | None
    peak_gpu_total_mb: float | None
    vram_leak_mb: float | None
    failures: list[str] = dataclasses.field(default_factory=list)


class _NvmlMemInfo(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlProcInfo(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
        ("gpuInstanceId", ctypes.c_uint),
        ("computeInstanceId", ctypes.c_uint),
    ]


class GpuMonitor:
    def __init__(self, gpu_index: int | None) -> None:
        self.available = False
        self.index: int | None = None
        self.total_bytes = 0
        self._nvml: ctypes.CDLL | None = None
        self._handle = ctypes.c_void_p()
        self._proc_fn: Any = None
        self._gfx_fn: Any = None
        self._use_smi = False

        idx = resolve_gpu_index(gpu_index)
        if idx is None:
            return
        if self._init_nvml(idx) or self._init_smi(idx):
            self.available = True
            self.index = idx

    def _init_nvml(self, idx: int) -> bool:
        for libname in ("libnvidia-ml.so.1", "libnvidia-ml.so"):
            try:
                nvml = ctypes.CDLL(libname)
            except OSError:
                continue
            if nvml.nvmlInit_v2() != 0:
                continue
            handle = ctypes.c_void_p()
            if nvml.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(idx), ctypes.byref(handle)) != 0:
                nvml.nvmlShutdown()
                return False
            mem = _NvmlMemInfo()
            if nvml.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem)) != 0:
                nvml.nvmlShutdown()
                return False
            self._nvml = nvml
            self._handle = handle
            self.total_bytes = int(mem.total)
            for fn_name in ("nvmlDeviceGetComputeRunningProcesses_v3", "nvmlDeviceGetComputeRunningProcesses_v2"):
                if hasattr(nvml, fn_name):
                    self._proc_fn = getattr(nvml, fn_name)
                    break
            if hasattr(nvml, "nvmlDeviceGetGraphicsRunningProcesses_v3"):
                self._gfx_fn = nvml.nvmlDeviceGetGraphicsRunningProcesses_v3
            return True
        return False

    def _init_smi(self, idx: int) -> bool:
        if shutil.which("nvidia-smi") is None:
            return False
        res = subprocess.run(
            ["nvidia-smi", "-i", str(idx), "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        if res.returncode != 0:
            return False
        try:
            self.total_bytes = int(float(res.stdout.strip().splitlines()[0]) * MIB)
        except (ValueError, IndexError):
            return False
        self._use_smi = True
        return True

    def close(self) -> None:
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml = None

    def _query_nvml_procs(self, fn: Any) -> dict[int, int]:
        if fn is None:
            return {}
        cap = 64
        for _ in range(3):
            cnt = ctypes.c_uint(cap)
            arr = (_NvmlProcInfo * cap)()
            rc = fn(self._handle, ctypes.byref(cnt), arr)
            if rc == NVML_ERROR_INSUFFICIENT_SIZE:
                cap = max(cap * 2, int(cnt.value) + 8)
                continue
            if rc != 0:
                return {}
            out: dict[int, int] = {}
            for i in range(int(cnt.value)):
                used = int(arr[i].usedGpuMemory)
                if used != NVML_VALUE_NOT_AVAILABLE and (self.total_bytes == 0 or used <= self.total_bytes):
                    pid = int(arr[i].pid)
                    out[pid] = max(out.get(pid, 0), used)
            return out
        return {}

    def sample(self) -> tuple[float, dict[int, float]]:
        if not self.available:
            return 0.0, {}
        if self._nvml is not None:
            mem = _NvmlMemInfo()
            used_mb = 0.0
            if self._nvml.nvmlDeviceGetMemoryInfo(self._handle, ctypes.byref(mem)) == 0:
                used_mb = mem.used / MIB
            procs = self._query_nvml_procs(self._proc_fn)
            for pid, b in self._query_nvml_procs(self._gfx_fn).items():
                procs[pid] = max(procs.get(pid, 0), b)
            return used_mb, {p: b / MIB for p, b in procs.items()}
        if self._use_smi:
            return self._sample_smi()
        return 0.0, {}

    def _sample_smi(self) -> tuple[float, dict[int, float]]:
        assert self.index is not None
        used_mb = 0.0
        procs: dict[int, float] = {}
        try:
            r1 = subprocess.run(
                ["nvidia-smi", "-i", str(self.index), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=3.0,
            )
            if r1.returncode == 0 and r1.stdout.strip():
                used_mb = float(r1.stdout.strip().splitlines()[0])
            r2 = subprocess.run(
                [
                    "nvidia-smi",
                    "-i",
                    str(self.index),
                    "--query-compute-apps=pid,used_gpu_memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3.0,
            )
            if r2.returncode == 0:
                for line in r2.stdout.splitlines():
                    parts = [x.strip() for x in line.split(",")]
                    if len(parts) == 2 and parts[0].isdigit():
                        try:
                            procs[int(parts[0])] = float(parts[1])
                        except ValueError:
                            pass
        except (OSError, subprocess.SubprocessError):
            pass
        return used_mb, procs


def resolve_gpu_index(explicit: int | None) -> int | None:
    if explicit is not None:
        return explicit if explicit >= 0 else None
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis is None:
        return 0
    vis = vis.strip()
    if vis in ("", "-1", "NoDevFiles"):
        return None
    first = vis.split(",")[0].strip()
    if first.isdigit():
        return int(first)
    return 0


class BalloonGuard:
    def __init__(self, leave_mib: int | None, balloon_bin: str | None, gpu_index: int) -> None:
        self._leave_mib = leave_mib
        self._balloon_bin = balloon_bin
        self._gpu_index = gpu_index
        self._proc: subprocess.Popen[str] | None = None

    def __enter__(self) -> BalloonGuard:
        if self._leave_mib is None:
            return self
        exe = self._balloon_bin or shutil.which("vram_balloon")
        if not exe or not Path(exe).is_file():
            raise RuntimeError(f"vram_balloon binary not found: {exe!r} (pass --balloon-bin)")
        self._proc = subprocess.Popen(
            [str(exe), "--leave-mib", str(self._leave_mib), "--device", str(self._gpu_index)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert self._proc.stdout is not None
        line = self._proc.stdout.readline()
        if not line.startswith("READY "):
            err = self._proc.stderr.read() if self._proc.stderr else ""
            self.close()
            raise RuntimeError(f"vram_balloon failed to become READY: {line!r} {err.strip()}")
        return self

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            self._proc.terminate()
            self._proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait(timeout=5.0)
        except OSError:
            pass
        self._proc = None

    def __exit__(self, *_: object) -> None:
        self.close()


def detect_systemd_mode() -> str | None:
    if shutil.which("systemd-run") is None:
        return None
    r_user = subprocess.run(
        ["systemd-run", "--user", "--scope", "--quiet", "-p", "MemoryAccounting=yes", "--", "/bin/true"],
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    if r_user.returncode == 0:
        return "user"
    if shutil.which("sudo") is not None:
        r_sys = subprocess.run(
            [
                "sudo",
                "-n",
                "systemd-run",
                "--scope",
                "--quiet",
                f"--uid={os.getuid()}",
                f"--gid={os.getgid()}",
                "-p",
                "MemoryAccounting=yes",
                "--",
                "/bin/true",
            ],
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        if r_sys.returncode == 0:
            return "sudo-system"
    return None


CG_SNAP_SH = (
    "out=$1; hint=$2; shift 2; "
    "dump_cg() { "
    'cg=""; if [ -r "$hint/memory.events" ]; then cg="$hint"; else '
    'rel=""; while IFS= read -r line; do case "$line" in 0::*) rel=${line#0::};; esac; done < /proc/self/cgroup; '
    'if [ -n "$rel" ] && [ "$rel" != "/" ] && [ -r "/sys/fs/cgroup${rel}/memory.events" ]; then cg="/sys/fs/cgroup${rel}"; fi; fi; '
    'if [ -n "$cg" ]; then '
    '{ for f in memory.peak memory.swap.peak memory.events memory.events.local io.stat; do '
    'if [ -r "$cg/$f" ]; then printf "@@@%s\\n" "$f"; '
    'while IFS= read -r ln || [ -n "$ln" ]; do printf "%s\\n" "$ln"; done < "$cg/$f"; fi; '
    'done; } > "$out" 2>/dev/null; fi; '
    "}; "
    "trap 'dump_cg; exit 143' TERM; "
    '"$@"; rc=$?; dump_cg; exit $rc'
)


def wrap_ram_cap(cmd: list[str], ram_cap: str, mode: str, unit: str, snap_path: Path) -> tuple[list[str], Path]:
    props = [
        "-p",
        "MemoryAccounting=yes",
        "-p",
        "IOAccounting=yes",
        "-p",
        f"MemoryMax={ram_cap}",
        "-p",
        "MemorySwapMax=0",
    ]
    uid = os.getuid()
    if mode == "user":
        cg_hint = Path(f"/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/{unit}")
        inner = ["/bin/sh", "-c", CG_SNAP_SH, "profmem_cg", str(snap_path), str(cg_hint), *cmd]
        wrapped = ["systemd-run", "--user", "--scope", "--quiet", f"--unit={unit}", *props, "--", *inner]
        return wrapped, cg_hint
    cg_hint = Path(f"/sys/fs/cgroup/system.slice/{unit}")
    inner = ["/bin/sh", "-c", CG_SNAP_SH, "profmem_cg", str(snap_path), str(cg_hint), *cmd]
    wrapped = [
        "sudo",
        "-n",
        "systemd-run",
        "--scope",
        "--quiet",
        f"--unit={unit}",
        f"--uid={uid}",
        f"--gid={os.getgid()}",
        *props,
        "--",
        *inner,
    ]
    return wrapped, cg_hint


def read_text_safe(path: Path | str) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def parse_proc_stat(pid: int) -> tuple[int, int, int, int, int, int, int, int] | None:
    raw = read_text_safe(f"/proc/{pid}/stat")
    if not raw:
        return None
    rparen = raw.rfind(")")
    if rparen < 0:
        return None
    fields = raw[rparen + 2 :].split()
    if len(fields) < 20:
        return None
    try:
        ppid = int(fields[1])
        pgrp = int(fields[2])
        sid = int(fields[3])
        minflt = int(fields[7])
        cminflt = int(fields[8])
        majflt = int(fields[9])
        cmajflt = int(fields[10])
        starttime = int(fields[19])
        return ppid, pgrp, sid, minflt, cminflt, majflt, cmajflt, starttime
    except ValueError:
        return None


def parse_proc_status(pid: int) -> dict[str, int]:
    raw = read_text_safe(f"/proc/{pid}/status")
    if not raw:
        return {}
    out: dict[str, int] = {}
    wanted = ("VmPeak:", "VmSize:", "VmHWM:", "VmRSS:", "VmSwap:", "Threads:")
    for line in raw.splitlines():
        for key in wanted:
            if line.startswith(key):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    val = int(parts[1])
                    out[key[:-1]] = val * KIB if key != "Threads:" else val
                break
    return out


def parse_smaps_rollup(pid: int) -> tuple[int, int] | None:
    raw = read_text_safe(f"/proc/{pid}/smaps_rollup")
    if not raw:
        return None
    pss = 0
    priv_dirty = 0
    seen = False
    for line in raw.splitlines():
        if line.startswith("Pss:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                pss = int(parts[1]) * KIB
                seen = True
        elif line.startswith("Private_Dirty:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                priv_dirty = int(parts[1]) * KIB
                seen = True
    return (pss, priv_dirty) if seen else None


def parse_proc_io(pid: int) -> dict[str, int]:
    raw = read_text_safe(f"/proc/{pid}/io")
    if not raw:
        return {}
    out: dict[str, int] = {}
    for line in raw.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        v = v.strip()
        if v.isdigit():
            out[k.strip()] = int(v)
    return out


def count_fds(pid: int) -> int:
    try:
        return len(os.listdir(f"/proc/{pid}/fd"))
    except OSError:
        return 0


def count_vmas(pid: int) -> int:
    raw = read_text_safe(f"/proc/{pid}/maps")
    return raw.count("\n") if raw else 0


def discover_cgroup_dir(pid: int, unit: str, hint: Path) -> Path | None:
    if hint.is_dir():
        return hint
    raw = read_text_safe(f"/proc/{pid}/cgroup")
    if raw:
        for line in raw.splitlines():
            if "::" in line:
                rel = line.split("::", 1)[1].lstrip("/")
                if unit in rel:
                    cand = Path("/sys/fs/cgroup") / rel
                    if cand.is_dir():
                        return cand
    return None


def parse_cgroup_fields(sections: dict[str, str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for key, fname in (("memory_peak", "memory.peak"), ("swap_peak", "memory.swap.peak")):
        raw = sections.get(fname)
        if raw and raw.strip().isdigit():
            out[key] = int(raw.strip())
    for ev_key in ("memory.events", "memory.events.local"):
        ev = sections.get(ev_key)
        if not ev:
            continue
        for line in ev.splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1].isdigit():
                if parts[0] == "oom_kill":
                    out["oom_kill"] = max(out.get("oom_kill", 0), int(parts[1]))
                elif parts[0] == "oom_group_kill":
                    out["oom_group_kill"] = max(out.get("oom_group_kill", 0), int(parts[1]))
    io_raw = sections.get("io.stat")
    if io_raw is not None:
        rbytes = 0
        wbytes = 0
        for line in io_raw.splitlines():
            for tok in line.split()[1:]:
                if tok.startswith("rbytes="):
                    rbytes += int(tok.split("=", 1)[1])
                elif tok.startswith("wbytes="):
                    wbytes += int(tok.split("=", 1)[1])
        out["io_rbytes"] = rbytes
        out["io_wbytes"] = wbytes
    return out


def read_cgroup_stats(cg_dir: Path | None) -> dict[str, int]:
    if cg_dir is None or not cg_dir.is_dir():
        return {}
    sections: dict[str, str] = {}
    for fname in ("memory.peak", "memory.swap.peak", "memory.events", "memory.events.local", "io.stat"):
        raw = read_text_safe(cg_dir / fname)
        if raw is not None:
            sections[fname] = raw
    return parse_cgroup_fields(sections)


def parse_cgroup_snapshot(path: Path | None) -> dict[str, int]:
    if path is None:
        return {}
    raw = read_text_safe(path)
    if not raw:
        return {}
    sections: dict[str, list[str]] = {}
    cur: str | None = None
    for line in raw.splitlines():
        if line.startswith("@@@"):
            cur = line[3:].strip()
            sections[cur] = []
        elif cur is not None:
            sections[cur].append(line)
    return parse_cgroup_fields({k: "\n".join(v) for k, v in sections.items()})


def read_cgroup_pids(cg_dir: Path | None) -> set[int]:
    if cg_dir is None:
        return set()
    raw = read_text_safe(cg_dir / "cgroup.procs")
    if not raw:
        return set()
    return {int(x) for x in raw.split() if x.isdigit()}


def discover_tree(
    root_pid: int,
    known_start: dict[int, int],
    cg_dir: Path | None,
) -> tuple[set[int], dict[int, tuple[int, int, int, int, int, int, int, int]]]:
    stats: dict[int, tuple[int, int, int, int, int, int, int, int]] = {}
    children_of: dict[int, list[int]] = {}
    try:
        entries = os.listdir("/proc")
    except OSError:
        return set(), {}
    for name in entries:
        if not name.isdigit():
            continue
        pid = int(name)
        st = parse_proc_stat(pid)
        if st is None:
            continue
        stats[pid] = st
        children_of.setdefault(st[0], []).append(pid)

    live: set[int] = set()
    if root_pid in stats:
        live.add(root_pid)
    for pid, st in stats.items():
        if st[1] == root_pid or st[2] == root_pid:
            live.add(pid)
        elif pid in known_start and st[7] == known_start[pid]:
            live.add(pid)
    for pid in read_cgroup_pids(cg_dir):
        if pid in stats:
            live.add(pid)

    stack = list(live)
    while stack:
        cur = stack.pop()
        for ch in children_of.get(cur, ()):
            if ch not in live:
                live.add(ch)
                stack.append(ch)
    for pid in live:
        if pid in stats and pid not in known_start:
            known_start[pid] = stats[pid][7]
    return live, stats


def kill_pids(root_pid: int, pids: set[int], sig: int) -> None:
    try:
        os.killpg(root_pid, sig)
    except OSError:
        pass
    for pid in pids:
        try:
            os.kill(pid, sig)
        except OSError:
            pass


def classify_exit(status: int, timed_out: bool, oom_killed: bool) -> tuple[int, str | None, str]:
    if os.WIFEXITED(status):
        code = os.WEXITSTATUS(status)
        sig_name: str | None = None
        if 128 < code <= 192:
            try:
                sig_name = signal.Signals(code - 128).name
            except ValueError:
                sig_name = None
        if timed_out:
            return code, sig_name, "TIMEOUT"
        if oom_killed:
            return code, sig_name or "SIGKILL", "OOM_KILL"
        if code == 0:
            return 0, None, "OK"
        if sig_name is not None:
            return code, sig_name, sig_name
        return code, None, f"EXIT({code})"
    if os.WIFSIGNALED(status):
        sig = os.WTERMSIG(status)
        try:
            sig_name = signal.Signals(sig).name
        except ValueError:
            sig_name = f"SIG{sig}"
        code = 128 + sig
        if timed_out:
            return code, sig_name, "TIMEOUT"
        if oom_killed:
            return code, sig_name, "OOM_KILL"
        return code, sig_name, sig_name
    return 1, None, "UNKNOWN"


def evaluate_gates(m: RunMetrics, budget: Budget, is_warm: bool) -> list[str]:
    fails: list[str] = []
    if m.timed_out:
        fails.append(f"timeout-s: timed out after {m.wall_s:.2f}s (limit {budget.timeout_s}s)")
    if budget.forbid_oom and m.oom_killed:
        fails.append(f"forbid-oom: cgroup OOM kill detected (oom_kill={m.cgroup_oom_kills})")
    if budget.forbid_nonzero and m.exit_code != 0:
        fails.append(f"forbid-nonzero: process exited with {m.status} (code {m.exit_code})")
    if budget.forbid_orphans and m.orphan_count > 0:
        fails.append(f"forbid-orphans: {m.orphan_count} surviving orphan pid(s) {m.orphan_pids}")

    checks: list[tuple[str, float | int | None, float | int | None, str]] = [
        ("max-wall-s", m.wall_s, budget.max_wall_s, "s"),
        ("max-rss-mb", m.peak_rss_mb, budget.max_rss_mb, "MB"),
        ("max-pss-mb", m.peak_pss_mb, budget.max_pss_mb, "MB"),
        ("max-swap-mb", m.peak_swap_mb, budget.max_swap_mb, "MB"),
        ("max-major-faults", m.major_faults, budget.max_major_faults, ""),
        ("max-minor-faults", m.minor_faults, budget.max_minor_faults, ""),
        ("max-read-mb", m.read_mb, budget.max_read_mb, "MB"),
        ("max-write-mb", m.write_mb, budget.max_write_mb, "MB"),
        ("max-rchar-mb", m.rchar_mb, budget.max_rchar_mb, "MB"),
        ("max-wchar-mb", m.wchar_mb, budget.max_wchar_mb, "MB"),
        ("max-vram-mb", m.peak_vram_mb, budget.max_vram_mb, "MiB"),
        ("max-vram-delta-mb", m.peak_gpu_delta_mb, budget.max_vram_delta_mb, "MiB"),
        ("max-vram-leak-mb", m.vram_leak_mb, budget.max_vram_leak_mb, "MiB"),
        ("max-fds", m.peak_fds, budget.max_fds, ""),
        ("max-vmas", m.peak_vmas, budget.max_vmas, ""),
        ("max-threads", m.peak_threads, budget.max_threads, ""),
        ("max-syscw", m.syscw, budget.max_syscw, ""),
    ]
    if is_warm:
        checks.extend(
            [
                ("warm-max-write-mb", m.write_mb, budget.warm_max_write_mb, "MB"),
                ("warm-max-wall-s", m.wall_s, budget.warm_max_wall_s, "s"),
                ("warm-max-major-faults", m.major_faults, budget.warm_max_major_faults, ""),
                ("warm-max-read-mb", m.read_mb, budget.warm_max_read_mb, "MB"),
                ("warm-max-rss-mb", m.peak_rss_mb, budget.warm_max_rss_mb, "MB"),
            ]
        )

    for name, val, limit, unit in checks:
        if limit is None or val is None:
            continue
        if val > limit:
            suffix = f" {unit}" if unit else ""
            if isinstance(limit, int) and isinstance(val, int):
                fails.append(f"{name}: {val}{suffix} > {limit}{suffix}")
            else:
                fails.append(f"{name}: {val:.2f}{suffix} > {limit:.2f}{suffix}")
    return fails


def run_once(
    cmd: list[str],
    *,
    run_index: int,
    label: str,
    budget: Budget,
    gpu: GpuMonitor,
    ram_cap: str | None,
    systemd_mode: str | None,
    poll_ms: int,
    quiet_cmd: bool,
    keep_orphans: bool,
) -> RunMetrics:
    cg_unit = ""
    cg_hint: Path | None = None
    cg_snap_dir: Path | None = None
    cg_snap: Path | None = None
    launch_cmd = cmd
    if ram_cap is not None:
        assert systemd_mode is not None
        cg_unit = f"profmem-{os.getpid()}-{run_index}-{int(time.monotonic() * 1000)}.scope"
        cg_snap_dir = Path(tempfile.mkdtemp(prefix="profmem_cg_"))
        os.chmod(cg_snap_dir, 0o755)
        cg_snap = cg_snap_dir / "snap"
        cg_snap.touch()
        os.chmod(cg_snap, 0o666)
        launch_cmd, cg_hint = wrap_ram_cap(cmd, ram_cap, systemd_mode, cg_unit, cg_snap)

    try:
        return _run_once_inner(
            launch_cmd=launch_cmd,
            run_index=run_index,
            label=label,
            budget=budget,
            gpu=gpu,
            cg_unit=cg_unit,
            cg_hint=cg_hint,
            cg_snap=cg_snap,
            poll_ms=poll_ms,
            quiet_cmd=quiet_cmd,
            keep_orphans=keep_orphans,
        )
    finally:
        if cg_snap_dir is not None:
            shutil.rmtree(cg_snap_dir, ignore_errors=True)


def _run_once_inner(
    *,
    launch_cmd: list[str],
    run_index: int,
    label: str,
    budget: Budget,
    gpu: GpuMonitor,
    cg_unit: str,
    cg_hint: Path | None,
    cg_snap: Path | None,
    poll_ms: int,
    quiet_cmd: bool,
    keep_orphans: bool,
) -> RunMetrics:

    baseline_vram_mb: float | None = None
    if gpu.available:
        baseline_vram_mb, _ = gpu.sample()

    devnull = subprocess.DEVNULL if quiet_cmd else None
    t0 = time.monotonic()
    proc = subprocess.Popen(
        launch_cmd,
        stdout=devnull,
        stderr=devnull,
        start_new_session=True,
    )
    root_pid = proc.pid

    known_start: dict[int, int] = {}
    parent_of: dict[int, int] = {}
    last_io_by_pid: dict[int, dict[str, int]] = {}
    dead_unfolded_io: dict[str, int] = {}
    peak_tree_io: dict[str, int] = {}
    prev_live_pids: set[int] = set()
    faults_by_pid: dict[int, tuple[int, int]] = {}
    root_cum_minflt = 0
    root_cum_majflt = 0

    peak_vmhwm_b = 0
    peak_tree_rss_b = 0
    peak_pss_b: int | None = None
    peak_priv_dirty_b: int | None = None
    peak_swap_b = 0
    peak_vm_b = 0
    peak_fds = 0
    peak_vmas = 0
    peak_threads = 0

    cg_dir: Path | None = None
    cg_stats: dict[str, int] = {}

    peak_pid_vram_mb = 0.0
    peak_gpu_total_mb = baseline_vram_mb or 0.0
    peak_gpu_delta_mb = 0.0

    timed_out = False
    wait_status = 0
    rusage: Any = None
    poll_s = max(0.005, poll_ms / 1000.0)
    last_gpu_poll = 0.0
    gpu_poll_s = poll_s if gpu._nvml is not None else max(0.06, poll_s)

    while True:
        if cg_hint is not None and cg_dir is None:
            cg_dir = discover_cgroup_dir(root_pid, cg_unit, cg_hint)

        live_pids, stat_map = discover_tree(root_pid, known_start, cg_dir)
        tree_rss = 0
        tree_pss = 0
        tree_pd = 0
        saw_smaps = False
        tree_swap = 0
        tree_vm = 0
        tree_fds = 0
        tree_vmas = 0
        tree_threads = 0

        for gone in prev_live_pids - live_pids:
            # Linux folds a reaped child's /proc/<pid>/io into its parent on wait().
            # Only preserve a dead PID's I/O separately if its parent is no longer tracked.
            ppid = parent_of.get(gone, -1)
            if ppid not in live_pids and ppid != root_pid:
                for k, v in last_io_by_pid.get(gone, {}).items():
                    dead_unfolded_io[k] = dead_unfolded_io.get(k, 0) + v

        live_io_sum: dict[str, int] = {}
        for pid in live_pids:
            st = stat_map.get(pid)
            if st is not None:
                parent_of[pid] = st[0]
                prev = faults_by_pid.get(pid, (0, 0))
                faults_by_pid[pid] = (max(prev[0], st[3]), max(prev[1], st[5]))
                if pid == root_pid:
                    root_cum_minflt = max(root_cum_minflt, st[3] + st[4])
                    root_cum_majflt = max(root_cum_majflt, st[5] + st[6])

            status_kv = parse_proc_status(pid)
            if status_kv:
                tree_rss += status_kv.get("VmRSS", 0)
                tree_swap += status_kv.get("VmSwap", 0)
                tree_vm += status_kv.get("VmSize", 0)
                peak_vm_b = max(peak_vm_b, status_kv.get("VmPeak", 0))
                peak_vmhwm_b = max(peak_vmhwm_b, status_kv.get("VmHWM", 0))
                tree_threads += status_kv.get("Threads", 0)

            sm = parse_smaps_rollup(pid)
            if sm is not None:
                saw_smaps = True
                tree_pss += sm[0]
                tree_pd += sm[1]

            io_kv = parse_proc_io(pid)
            if io_kv:
                prev_io = last_io_by_pid.setdefault(pid, {})
                for k, v in io_kv.items():
                    if v > prev_io.get(k, 0):
                        prev_io[k] = v
            for k, v in last_io_by_pid.get(pid, {}).items():
                live_io_sum[k] = live_io_sum.get(k, 0) + v

            tree_fds += count_fds(pid)
            tree_vmas += count_vmas(pid)

        for k in set(live_io_sum) | set(dead_unfolded_io):
            tot_k = live_io_sum.get(k, 0) + dead_unfolded_io.get(k, 0)
            if tot_k > peak_tree_io.get(k, 0):
                peak_tree_io[k] = tot_k
        prev_live_pids = live_pids

        peak_tree_rss_b = max(peak_tree_rss_b, tree_rss)
        if saw_smaps:
            peak_pss_b = tree_pss if peak_pss_b is None else max(peak_pss_b, tree_pss)
            peak_priv_dirty_b = tree_pd if peak_priv_dirty_b is None else max(peak_priv_dirty_b, tree_pd)
        peak_swap_b = max(peak_swap_b, tree_swap)
        peak_vm_b = max(peak_vm_b, tree_vm)
        peak_fds = max(peak_fds, tree_fds)
        peak_vmas = max(peak_vmas, tree_vmas)
        peak_threads = max(peak_threads, tree_threads)

        if cg_dir is not None:
            for k, v in read_cgroup_stats(cg_dir).items():
                cg_stats[k] = max(cg_stats.get(k, 0), v)

        now = time.monotonic()
        if gpu.available and (now - last_gpu_poll >= gpu_poll_s or last_gpu_poll == 0.0):
            last_gpu_poll = now
            tot_mb, proc_vram = gpu.sample()
            peak_gpu_total_mb = max(peak_gpu_total_mb, tot_mb)
            if baseline_vram_mb is not None:
                peak_gpu_delta_mb = max(peak_gpu_delta_mb, max(0.0, tot_mb - baseline_vram_mb))
            pid_sum = sum(proc_vram.get(p, 0.0) for p in live_pids)
            peak_pid_vram_mb = max(peak_pid_vram_mb, pid_sum)

        wpid, st_val, ru = os.wait4(root_pid, os.WNOHANG)
        if wpid == root_pid:
            wait_status = st_val
            rusage = ru
            proc.returncode = classify_exit(wait_status, timed_out, False)[0]
            break

        if budget.timeout_s is not None and (now - t0) >= budget.timeout_s:
            timed_out = True
            kill_pids(root_pid, live_pids, signal.SIGTERM)
            grace_end = time.monotonic() + 0.5
            reaped = False
            while time.monotonic() < grace_end:
                wpid, st_val, ru = os.wait4(root_pid, os.WNOHANG)
                if wpid == root_pid:
                    wait_status, rusage, reaped = st_val, ru, True
                    break
                time.sleep(0.01)
            if not reaped:
                extra_live, _ = discover_tree(root_pid, known_start, cg_dir)
                kill_pids(root_pid, live_pids | extra_live, signal.SIGKILL)
                _, wait_status, rusage = os.wait4(root_pid, 0)
            proc.returncode = classify_exit(wait_status, timed_out, False)[0]
            break

        elapsed = now - t0
        time.sleep(0.002 if elapsed < 0.04 else poll_s)

    wall_s = time.monotonic() - t0

    if cg_hint is not None and cg_dir is None and cg_hint.is_dir():
        cg_dir = cg_hint
    if cg_dir is not None:
        for k, v in read_cgroup_stats(cg_dir).items():
            cg_stats[k] = max(cg_stats.get(k, 0), v)
    if cg_snap is not None:
        for k, v in parse_cgroup_snapshot(cg_snap).items():
            cg_stats[k] = max(cg_stats.get(k, 0), v)

    time.sleep(0.03)
    surviving, _ = discover_tree(root_pid, known_start, cg_dir)
    surviving.discard(root_pid)
    orphan_pids = sorted(surviving)

    vram_leak_mb: float | None = None
    if gpu.available and baseline_vram_mb is not None:
        # Poll briefly after exit so normal driver context teardown settles before leak check.
        deadline = time.monotonic() + 0.5
        leak = 0.0
        while True:
            post_tot, post_procs = gpu.sample()
            orphan_vram = sum(post_procs.get(p, 0.0) for p in orphan_pids)
            delta = max(0.0, post_tot - baseline_vram_mb)
            leak = max(orphan_vram, delta)
            if orphan_vram > 0.0 or delta <= 4.0 or time.monotonic() >= deadline:
                break
            time.sleep(0.04)
        vram_leak_mb = leak

    if orphan_pids and not keep_orphans:
        kill_pids(root_pid, set(orphan_pids), signal.SIGTERM)
        time.sleep(0.05)
        kill_pids(root_pid, set(orphan_pids), signal.SIGKILL)

    cgroup_oom_kills = cg_stats.get("oom_kill", 0) + cg_stats.get("oom_group_kill", 0)
    oom_killed = cgroup_oom_kills > 0
    exit_code, signal_name, status_label = classify_exit(wait_status, timed_out, oom_killed)

    ru_maxrss_b = int(rusage.ru_maxrss) * KIB if rusage is not None else 0
    ru_majflt = int(rusage.ru_majflt) if rusage is not None else 0
    ru_minflt = int(rusage.ru_minflt) if rusage is not None else 0
    ru_utime = float(rusage.ru_utime) if rusage is not None else 0.0
    ru_stime = float(rusage.ru_stime) if rusage is not None else 0.0
    fs_in_b = int(rusage.ru_inblock) * 512 if rusage is not None else 0
    fs_out_b = int(rusage.ru_oublock) * 512 if rusage is not None else 0

    tree_minflt = sum(v[0] for v in faults_by_pid.values())
    tree_majflt = sum(v[1] for v in faults_by_pid.values())
    major_faults = max(ru_majflt, tree_majflt, root_cum_majflt)
    minor_faults = max(ru_minflt, tree_minflt, root_cum_minflt)

    def sum_io(key: str) -> int:
        return peak_tree_io.get(key, 0)

    cg_rbytes = cg_stats.get("io_rbytes")
    cg_wbytes = cg_stats.get("io_wbytes")
    read_b = max(sum_io("read_bytes"), fs_in_b, cg_rbytes or 0)
    write_b = max(sum_io("write_bytes"), fs_out_b, cg_wbytes or 0)
    cancelled_b = sum_io("cancelled_write_bytes")
    rchar_b = sum_io("rchar")
    wchar_b = max(sum_io("wchar"), write_b)
    syscr = sum_io("syscr")
    syscw = sum_io("syscw")

    peak_rss_b = max(ru_maxrss_b, peak_vmhwm_b, peak_tree_rss_b)
    peak_swap_b = max(peak_swap_b, cg_stats.get("swap_peak", 0))
    cg_peak_mb = cg_stats["memory_peak"] / MIB if "memory_peak" in cg_stats else None

    metrics = RunMetrics(
        run_index=run_index,
        label=label,
        exit_code=exit_code,
        signal_name=signal_name,
        status=status_label,
        timed_out=timed_out,
        oom_killed=oom_killed,
        cgroup_oom_kills=cgroup_oom_kills,
        wall_s=round(wall_s, 4),
        cpu_user_s=round(ru_utime, 4),
        cpu_sys_s=round(ru_stime, 4),
        peak_rss_mb=round(peak_rss_b / MIB, 2),
        peak_pss_mb=round(peak_pss_b / MIB, 2) if peak_pss_b is not None else None,
        peak_private_dirty_mb=round(peak_priv_dirty_b / MIB, 2) if peak_priv_dirty_b is not None else None,
        peak_swap_mb=round(peak_swap_b / MIB, 2),
        peak_vm_mb=round(peak_vm_b / MIB, 2),
        cgroup_peak_mb=round(cg_peak_mb, 2) if cg_peak_mb is not None else None,
        major_faults=major_faults,
        minor_faults=minor_faults,
        read_mb=round(read_b / MIB, 2),
        write_mb=round(write_b / MIB, 2),
        cancelled_write_mb=round(cancelled_b / MIB, 2),
        rchar_mb=round(rchar_b / MIB, 2),
        wchar_mb=round(wchar_b / MIB, 2),
        syscr=syscr,
        syscw=syscw,
        fs_in_mb=round(fs_in_b / MIB, 2),
        fs_out_mb=round(fs_out_b / MIB, 2),
        cgroup_io_read_mb=round(cg_rbytes / MIB, 2) if cg_rbytes is not None else None,
        cgroup_io_write_mb=round(cg_wbytes / MIB, 2) if cg_wbytes is not None else None,
        peak_fds=peak_fds,
        peak_vmas=peak_vmas,
        peak_threads=peak_threads,
        orphan_pids=orphan_pids,
        orphan_count=len(orphan_pids),
        gpu_available=gpu.available,
        gpu_index=gpu.index,
        baseline_vram_mb=round(baseline_vram_mb, 1) if baseline_vram_mb is not None else None,
        peak_vram_mb=round(peak_pid_vram_mb, 1) if gpu.available else None,
        peak_gpu_delta_mb=round(peak_gpu_delta_mb, 1) if gpu.available else None,
        peak_gpu_total_mb=round(peak_gpu_total_mb, 1) if gpu.available else None,
        vram_leak_mb=round(vram_leak_mb, 1) if vram_leak_mb is not None else None,
    )
    metrics.failures = evaluate_gates(metrics, budget, is_warm=(run_index >= 2))
    return metrics


def fmt_opt(val: float | None, unit: str = "") -> str:
    if val is None:
        return "n/a"
    return f"{val:.2f} {unit}".strip() if unit else f"{val:.2f}"


def print_scorecard(runs: list[RunMetrics], cmd: list[str], ram_cap: str | None, vram_leave: int | None) -> None:
    caps = []
    if ram_cap:
        caps.append(f"ram-cap={ram_cap}")
    if vram_leave is not None:
        caps.append(f"vram-leave={vram_leave}MiB")
    cap_str = f" [{', '.join(caps)}]" if caps else ""
    print(f"\n=== profile_mem scorecard{cap_str} ===")
    print(f"Command: {' '.join(cmd)}")
    for m in runs:
        verdict = "PASS" if not m.failures else "FAIL"
        print(f"\n--- Run {m.run_index} ({m.label}) : {verdict} [{m.status}, exit={m.exit_code}] ---")
        rows = [
            ("Wall / CPU (user + sys)", f"{m.wall_s:.3f} s  (user {m.cpu_user_s:.3f} s, sys {m.cpu_sys_s:.3f} s)"),
            (
                "Host RAM (Peak RSS / PSS / PrivDirty)",
                f"{m.peak_rss_mb:.2f} MB  /  {fmt_opt(m.peak_pss_mb, 'MB')}  /  {fmt_opt(m.peak_private_dirty_mb, 'MB')}",
            ),
            (
                "Swap / Virtual / Cgroup Peak",
                f"{m.peak_swap_mb:.2f} MB  /  {m.peak_vm_mb:.2f} MB  /  {fmt_opt(m.cgroup_peak_mb, 'MB')}",
            ),
            ("Page Faults (Major [disk] / Minor)", f"{m.major_faults}  /  {m.minor_faults}"),
            (
                "Disk I/O (Read / Write / Cancelled)",
                f"{m.read_mb:.2f} MB  /  {m.write_mb:.2f} MB  /  {m.cancelled_write_mb:.2f} MB",
            ),
            (
                "Syscall I/O (rchar / wchar / syscr / syscw)",
                f"{m.rchar_mb:.2f} MB / {m.wchar_mb:.2f} MB / {m.syscr} / {m.syscw}",
            ),
            (
                "Process Hygiene (FDs / VMAs / Threads / Orphans)",
                f"{m.peak_fds} / {m.peak_vmas} / {m.peak_threads} / {m.orphan_count}",
            ),
        ]
        if m.gpu_available:
            rows.append(
                (
                    f"GPU[{m.gpu_index}] VRAM (Base / Peak PID / Delta / Leak)",
                    f"{fmt_opt(m.baseline_vram_mb, 'MiB')} / {fmt_opt(m.peak_vram_mb, 'MiB')} "
                    f"/ {fmt_opt(m.peak_gpu_delta_mb, 'MiB')} / {fmt_opt(m.vram_leak_mb, 'MiB')}",
                )
            )
        else:
            rows.append(("GPU VRAM", "n/a (no GPU visible)"))
        if m.cgroup_io_read_mb is not None or m.cgroup_io_write_mb is not None:
            rows.append(
                (
                    "Cgroup io.stat (Read / Write)",
                    f"{fmt_opt(m.cgroup_io_read_mb, 'MB')}  /  {fmt_opt(m.cgroup_io_write_mb, 'MB')}",
                )
            )
        if m.oom_killed:
            rows.append(("Cgroup OOM Kills", str(m.cgroup_oom_kills)))
        for k, v in rows:
            print(f"  {k:<48s} : {v}")
        if m.failures:
            for f in m.failures:
                print(f"  FAIL -> {f}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Measure OS/kernel/GPU memory, page faults, disk I/O, process hygiene, and VRAM with pass/fail gates."
    )
    ap.add_argument("--ram-cap", default=None, help="Hard host RAM cap via systemd-run cgroup (e.g. 16G, 256M)")
    ap.add_argument("--vram-leave-mib", type=int, default=None, help="Hold GPU VRAM via vram_balloon leaving N MiB free")
    ap.add_argument("--balloon-bin", default=None, help="Path to vram_balloon binary (default: search PATH)")
    ap.add_argument("--gpu-index", type=int, default=None, help="NVIDIA GPU index to monitor (default: auto/0)")
    ap.add_argument("--poll-ms", type=int, default=20, help="/proc & NVML sampling interval in ms (default: 20)")
    ap.add_argument("--repeat", type=int, default=1, help="Run command N times (run 1=cold, runs 2..N=warm)")
    ap.add_argument("--timeout-s", type=float, default=None, help="Fail and kill process group after N seconds")
    ap.add_argument("--json", dest="json_path", type=Path, default=None, help="Write full JSON report to path")
    ap.add_argument("--quiet-cmd", action="store_true", help="Suppress target command stdout/stderr")
    ap.add_argument("--keep-orphans", action="store_true", help="Do not kill surviving orphan child processes after exit")

    ap.add_argument("--max-wall-s", type=float, default=None)
    ap.add_argument("--max-rss-mb", type=float, default=None)
    ap.add_argument("--max-pss-mb", type=float, default=None)
    ap.add_argument("--max-swap-mb", type=float, default=None)
    ap.add_argument("--max-major-faults", type=int, default=None)
    ap.add_argument("--max-minor-faults", type=int, default=None)
    ap.add_argument("--max-read-mb", type=float, default=None)
    ap.add_argument("--max-write-mb", type=float, default=None)
    ap.add_argument("--max-rchar-mb", type=float, default=None)
    ap.add_argument("--max-wchar-mb", type=float, default=None)
    ap.add_argument("--max-vram-mb", type=float, default=None)
    ap.add_argument("--max-vram-delta-mb", type=float, default=None)
    ap.add_argument("--max-vram-leak-mb", type=float, default=None)
    ap.add_argument("--max-fds", type=int, default=None)
    ap.add_argument("--max-vmas", type=int, default=None)
    ap.add_argument("--max-threads", type=int, default=None)
    ap.add_argument("--max-syscw", type=int, default=None)

    ap.add_argument("--warm-max-write-mb", type=float, default=None)
    ap.add_argument("--warm-max-wall-s", type=float, default=None)
    ap.add_argument("--warm-max-major-faults", type=int, default=None)
    ap.add_argument("--warm-max-read-mb", type=float, default=None)
    ap.add_argument("--warm-max-rss-mb", type=float, default=None)

    ap.add_argument("--forbid-nonzero", action="store_true")
    ap.add_argument("--forbid-oom", action="store_true")
    ap.add_argument("--forbid-orphans", action="store_true")

    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="Target command (prefix with --)")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        ap.error("missing target command (pass after --)")
    if args.repeat < 1:
        ap.error("--repeat must be >= 1")
    if platform.system() != "Linux":
        print("profile_mem.py requires Linux (/proc).", file=sys.stderr)
        return 2

    systemd_mode: str | None = None
    if args.ram_cap is not None:
        systemd_mode = detect_systemd_mode()
        if systemd_mode is None:
            print("error: --ram-cap requires systemd-run (--user or passwordless sudo)", file=sys.stderr)
            return 2

    budget = Budget(**{f.name: getattr(args, f.name) for f in dataclasses.fields(Budget)})

    gpu = GpuMonitor(args.gpu_index)
    runs: list[RunMetrics] = []
    try:
        with BalloonGuard(args.vram_leave_mib, args.balloon_bin, gpu.index or 0):
            for idx in range(1, args.repeat + 1):
                label = "single" if args.repeat == 1 else ("cold" if idx == 1 else f"warm-{idx - 1}")
                m = run_once(
                    cmd,
                    run_index=idx,
                    label=label,
                    budget=budget,
                    gpu=gpu,
                    ram_cap=args.ram_cap,
                    systemd_mode=systemd_mode,
                    poll_ms=args.poll_ms,
                    quiet_cmd=args.quiet_cmd,
                    keep_orphans=args.keep_orphans,
                )
                runs.append(m)
    finally:
        gpu.close()

    all_failures = [f"run {m.run_index} ({m.label}): {f}" for m in runs for f in m.failures]
    passed = len(all_failures) == 0

    print_scorecard(runs, cmd, args.ram_cap, args.vram_leave_mib)

    if args.json_path is not None:
        payload = {
            "schema_version": 1,
            "command": cmd,
            "ram_cap": args.ram_cap,
            "vram_leave_mib": args.vram_leave_mib,
            "gpu_available": gpu.available,
            "gpu_index": gpu.index,
            "passed": passed,
            "failures": all_failures,
            "runs": [dataclasses.asdict(m) for m in runs],
        }
        args.json_path.parent.mkdir(parents=True, exist_ok=True)
        args.json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if not passed:
        return 1
    for m in runs:
        if m.exit_code != 0:
            return m.exit_code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
