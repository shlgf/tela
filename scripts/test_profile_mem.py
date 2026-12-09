#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROFILER = ROOT / "profile_mem.py"


@dataclass
class CaseResult:
    cid: str
    category: str
    name: str
    passed: bool
    detail: str
    wall_s: float


def pick_disk_tmp() -> Path:
    mounts: list[tuple[str, str]] = []
    try:
        for line in Path("/proc/mounts").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 3:
                mounts.append((parts[1], parts[2]))
    except OSError:
        pass

    def fstype_of(p: Path) -> str:
        s = str(p.resolve())
        best = ""
        best_fs = ""
        for mp, fs in mounts:
            if s == mp or s.startswith(mp.rstrip("/") + "/") or mp == "/":
                if len(mp) > len(best):
                    best = mp
                    best_fs = fs
        return best_fs

    for cand in (Path("/var/tmp"), Path("/tmp")):
        if cand.is_dir() and os.access(cand, os.W_OK) and fstype_of(cand) != "tmpfs":
            return cand
    return Path(tempfile.gettempdir())


def run_profiler(
    prof_args: list[str],
    target_code: str,
    *,
    work_dir: Path,
    extra_env: dict[str, str] | None = None,
    use_gpu: bool = False,
) -> tuple[int, dict[str, object], str]:
    json_path = work_dir / f"rep_{time.monotonic_ns()}.json"
    cmd = [
        sys.executable,
        str(PROFILER),
        "--quiet-cmd",
        "--poll-ms",
        "15",
        "--json",
        str(json_path),
        *prof_args,
        "--",
        sys.executable,
        "-c",
        target_code,
    ]
    env = dict(os.environ)
    if not use_gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    if extra_env:
        env.update(extra_env)
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60.0)
    data: dict[str, object] = {}
    if json_path.is_file():
        data = json.loads(json_path.read_text(encoding="utf-8"))
        json_path.unlink(missing_ok=True)
    return res.returncode, data, res.stdout + "\n" + res.stderr


def has_failure(data: dict[str, object], needle: str) -> bool:
    fails = data.get("failures", [])
    return any(needle in str(f) for f in fails) if isinstance(fails, list) else False


def first_run(data: dict[str, object]) -> dict[str, object]:
    runs = data.get("runs", [])
    assert isinstance(runs, list) and len(runs) >= 1
    assert isinstance(runs[0], dict)
    return runs[0]


def second_run(data: dict[str, object]) -> dict[str, object]:
    runs = data.get("runs", [])
    assert isinstance(runs, list) and len(runs) >= 2
    assert isinstance(runs[1], dict)
    return runs[1]


def build_host_cases(disk_dir: Path) -> list[tuple[str, str, str, object]]:
    d = str(disk_dir)

    def a01_steady_rss_leak() -> str:
        rc, data, out = run_profiler(
            ["--max-rss-mb", "60"],
            "chunks = []\nfor _ in range(12): chunks.append(bytearray(10<<20))\nimport time; time.sleep(0.1)",
            work_dir=disk_dir,
        )
        assert rc == 1 and has_failure(data, "max-rss-mb"), out
        return f"peak_rss={first_run(data)['peak_rss_mb']} MB"

    def a02_transient_rss_spike() -> str:
        code = (
            "import mmap, time\n"
            "m = mmap.mmap(-1, 128<<20)\n"
            "m[:] = b'\\x01' * (128<<20)\n"
            "time.sleep(0.12)\n"
            "m.close()\n"
            "time.sleep(0.08)\n"
        )
        rc, data, out = run_profiler(["--max-rss-mb", "64"], code, work_dir=disk_dir)
        assert rc == 1 and has_failure(data, "max-rss-mb"), out
        return f"peak_rss={first_run(data)['peak_rss_mb']} MB"

    def a03_touched_vs_untouched_mmap() -> str:
        untouched = "import mmap, time\nm = mmap.mmap(-1, 256<<20)\ntime.sleep(0.08)\nm.close()\n"
        rc_ok, d_ok, out_ok = run_profiler(["--max-rss-mb", "64"], untouched, work_dir=disk_dir)
        assert rc_ok == 0, out_ok
        touched = "import mmap, time\nm = mmap.mmap(-1, 256<<20)\nm[:128<<20] = b'\\x02' * (128<<20)\ntime.sleep(0.08)\nm.close()\n"
        rc_bad, d_bad, out_bad = run_profiler(["--max-rss-mb", "64"], touched, work_dir=disk_dir)
        assert rc_bad == 1 and has_failure(d_bad, "max-rss-mb"), out_bad
        return f"untouched={first_run(d_ok)['peak_rss_mb']} MB vs touched={first_run(d_bad)['peak_rss_mb']} MB"

    def a04_child_rss_spike() -> str:
        code = (
            "import subprocess, sys\n"
            "subprocess.check_call([sys.executable, '-c', "
            "'import time; b = bytearray(120<<20); b[::4096] = b\"\\x01\" * ((120<<20)//4096); time.sleep(0.12)'])\n"
        )
        rc, data, out = run_profiler(["--max-rss-mb", "64"], code, work_dir=disk_dir)
        assert rc == 1 and has_failure(data, "max-rss-mb"), out
        return f"tree_rss={first_run(data)['peak_rss_mb']} MB"

    def a05_multithread_heap_bloat() -> str:
        code = (
            "import threading, time\n"
            "bar = threading.Barrier(16)\n"
            "def work():\n"
            "  b = bytearray(8<<20)\n"
            "  for i in range(0, len(b), 4096): b[i] = 1\n"
            "  bar.wait(); time.sleep(0.12)\n"
            "ts = [threading.Thread(target=work) for _ in range(16)]\n"
            "for t in ts: t.start()\n"
            "for t in ts: t.join()\n"
        )
        rc, data, out = run_profiler(["--max-rss-mb", "70"], code, work_dir=disk_dir)
        assert rc == 1 and has_failure(data, "max-rss-mb"), out
        return f"mt_rss={first_run(data)['peak_rss_mb']} MB"

    def a06_malloc_without_free() -> str:
        code = (
            "import ctypes, time\n"
            "libc = ctypes.CDLL('libc.so.6')\n"
            "libc.malloc.restype = ctypes.c_void_p\n"
            "for _ in range(12):\n"
            "  p = libc.malloc(ctypes.c_size_t(10<<20))\n"
            "  assert p\n"
            "  ctypes.memset(p, 7, 10<<20)\n"
            "time.sleep(0.1)\n"
        )
        rc, data, out = run_profiler(["--max-rss-mb", "64"], code, work_dir=disk_dir)
        assert rc == 1 and has_failure(data, "max-rss-mb"), out
        return f"leak_rss={first_run(data)['peak_rss_mb']} MB"

    def a07_buffer_copy_amplification() -> str:
        code = "import time\na = bytearray(80<<20)\nb = bytes(a)\ntime.sleep(0.1)\nassert len(b) == len(a)\n"
        rc, data, out = run_profiler(["--max-rss-mb", "120"], code, work_dir=disk_dir)
        assert rc == 1 and has_failure(data, "max-rss-mb"), out
        return f"2x_rss={first_run(data)['peak_rss_mb']} MB"

    def a08_private_dirty_pss_bloat() -> str:
        code = "import time\nb = bytearray(100<<20)\nb[::4096] = b'\\x03' * ((100<<20)//4096)\ntime.sleep(0.12)\n"
        rc, data, out = run_profiler(["--max-pss-mb", "55"], code, work_dir=disk_dir)
        assert rc == 1 and has_failure(data, "max-pss-mb"), out
        r = first_run(data)
        return f"pss={r['peak_pss_mb']} MB priv_dirty={r['peak_private_dirty_mb']} MB"

    def b09_cold_warm_rewrite_bug() -> str:
        p = str(disk_dir / "b09_cache.bin")
        code = (
            f"import os, time\n"
            f"with open({p!r}, 'wb') as f:\n"
            f"  f.write(b'A' * (20<<20)); f.flush(); os.fsync(f.fileno())\n"
            f"time.sleep(0.05)\n"
        )
        rc, data, out = run_profiler(["--repeat", "2", "--warm-max-write-mb", "2"], code, work_dir=disk_dir)
        Path(p).unlink(missing_ok=True)
        assert rc == 1 and has_failure(data, "warm-max-write-mb"), out
        assert not first_run(data)["failures"], out
        return f"cold={first_run(data)['write_mb']} MB warm={second_run(data)['write_mb']} MB"

    def b10_buffered_write_fsync() -> str:
        p = str(disk_dir / "b10_fsync.bin")
        code = (
            f"import os, time\n"
            f"with open({p!r}, 'wb') as f:\n"
            f"  f.write(b'B' * (28<<20)); f.flush(); os.fsync(f.fileno())\n"
            f"time.sleep(0.05)\n"
        )
        rc, data, out = run_profiler(["--max-write-mb", "10"], code, work_dir=disk_dir)
        Path(p).unlink(missing_ok=True)
        assert rc == 1 and has_failure(data, "max-write-mb"), out
        return f"write={first_run(data)['write_mb']} MB"

    def b11_osync_write_storm() -> str:
        p = str(disk_dir / "b11_osync.bin")
        code = (
            f"import os\n"
            f"fd = os.open({p!r}, os.O_CREAT | os.O_WRONLY | os.O_TRUNC | os.O_SYNC, 0o600)\n"
            f"blk = b'C' * 65536\n"
            f"for _ in range(160): os.write(fd, blk)\n"
            f"os.close(fd)\n"
        )
        rc, data, out = run_profiler(["--max-write-mb", "4", "--max-syscw", "100"], code, work_dir=disk_dir)
        Path(p).unlink(missing_ok=True)
        assert rc == 1 and has_failure(data, "max-write-mb") and has_failure(data, "max-syscw"), out
        r = first_run(data)
        return f"write={r['write_mb']} MB syscw={r['syscw']} wall={r['wall_s']}s"

    def b12_odirect_write_storm() -> str:
        p = str(disk_dir / "b12_odirect.bin")
        code = (
            f"import mmap, os, time\n"
            f"fd = os.open({p!r}, os.O_CREAT | os.O_WRONLY | os.O_TRUNC | os.O_DIRECT, 0o600)\n"
            f"buf = mmap.mmap(-1, 1<<20)\n"
            f"buf[:] = b'D' * (1<<20)\n"
            f"for _ in range(16): os.write(fd, buf)\n"
            f"os.close(fd); buf.close(); time.sleep(0.05)\n"
        )
        rc, data, out = run_profiler(["--max-write-mb", "6"], code, work_dir=disk_dir)
        Path(p).unlink(missing_ok=True)
        assert rc == 1 and has_failure(data, "max-write-mb"), out
        return f"odirect_write={first_run(data)['write_mb']} MB"

    def b13_write_then_unlink_spill() -> str:
        p = str(disk_dir / "b13_spill.bin")
        code = (
            f"import os, time\n"
            f"fd = os.open({p!r}, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)\n"
            f"os.write(fd, b'E' * (24<<20))\n"
            f"os.unlink({p!r})\n"
            f"time.sleep(0.08)\n"
            f"os.close(fd)\n"
        )
        rc, data, out = run_profiler(["--max-write-mb", "8", "--max-wchar-mb", "8"], code, work_dir=disk_dir)
        Path(p).unlink(missing_ok=True)
        assert rc == 1 and has_failure(data, "max-write-mb") and has_failure(data, "max-wchar-mb"), out
        r = first_run(data)
        return f"write={r['write_mb']} MB cancelled={r['cancelled_write_mb']} MB wchar={r['wchar_mb']} MB"

    def b14_tiny_write_syscall_storm() -> str:
        p = str(disk_dir / "b14_tiny.bin")
        code = (
            f"import os, time\n"
            f"fd = os.open({p!r}, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)\n"
            f"for _ in range(12000): os.write(fd, b'x')\n"
            f"os.close(fd); time.sleep(0.05)\n"
        )
        rc, data, out = run_profiler(["--max-syscw", "3000"], code, work_dir=disk_dir)
        Path(p).unlink(missing_ok=True)
        assert rc == 1 and has_failure(data, "max-syscw"), out
        return f"syscw={first_run(data)['syscw']}"

    def b15_child_hidden_disk_write() -> str:
        p = str(disk_dir / "b15_child.bin")
        child = f"import os, time; f = open({p!r}, 'wb'); f.write(b'F'*(24<<20)); f.flush(); os.fsync(f.fileno()); f.close(); time.sleep(0.06)"
        code = f"import subprocess, sys; subprocess.check_call([sys.executable, '-c', {child!r}])"
        rc, data, out = run_profiler(["--max-write-mb", "8"], code, work_dir=disk_dir)
        Path(p).unlink(missing_ok=True)
        assert rc == 1 and has_failure(data, "max-write-mb"), out
        return f"child_write={first_run(data)['write_mb']} MB"

    def b16_fdatasync_stall() -> str:
        p = str(disk_dir / "b16_sync.bin")
        code = (
            f"import os, time\n"
            f"fd = os.open({p!r}, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)\n"
            f"t0 = time.monotonic()\n"
            f"while time.monotonic() - t0 < 0.35:\n"
            f"  os.write(fd, b'G' * 4096); os.fdatasync(fd)\n"
            f"os.close(fd)\n"
        )
        rc, data, out = run_profiler(["--max-wall-s", "0.20"], code, work_dir=disk_dir)
        Path(p).unlink(missing_ok=True)
        assert rc == 1 and has_failure(data, "max-wall-s"), out
        return f"wall={first_run(data)['wall_s']}s"

    def c17_major_faults_random() -> str:
        p = str(disk_dir / "c17_rand.bin")
        with open(p, "wb") as f:
            f.write(b"\x5a" * (16 << 20))
            f.flush()
            os.fsync(f.fileno())
        code = (
            f"import ctypes, mmap, os, random\n"
            f"libc = ctypes.CDLL('libc.so.6')\n"
            f"fd = os.open({p!r}, os.O_RDONLY)\n"
            f"sz = 16 << 20\n"
            f"assert libc.posix_fadvise(fd, ctypes.c_longlong(0), ctypes.c_longlong(sz), ctypes.c_int(4)) == 0\n"
            f"mm = mmap.mmap(fd, sz, access=mmap.ACCESS_READ)\n"
            f"mm.madvise(mmap.MADV_RANDOM)\n"
            f"rng = random.Random(42)\n"
            f"offs = [rng.randrange(0, sz // 4096) * 4096 for _ in range(128)]\n"
            f"s = sum(mm[o] for o in offs)\n"
            f"mm.close(); os.close(fd); assert s > 0\n"
        )
        rc, data, out = run_profiler(["--max-major-faults", "5"], code, work_dir=disk_dir)
        Path(p).unlink(missing_ok=True)
        assert rc == 1 and has_failure(data, "max-major-faults"), out
        return f"majflt={first_run(data)['major_faults']}"

    def c18_major_faults_sequential() -> str:
        p = str(disk_dir / "c18_seq.bin")
        with open(p, "wb") as f:
            f.write(b"\x3c" * (24 << 20))
            f.flush()
            os.fsync(f.fileno())
        code = (
            f"import ctypes, mmap, os\n"
            f"libc = ctypes.CDLL('libc.so.6')\n"
            f"fd = os.open({p!r}, os.O_RDONLY)\n"
            f"sz = 24 << 20\n"
            f"assert libc.posix_fadvise(fd, ctypes.c_longlong(0), ctypes.c_longlong(sz), ctypes.c_int(4)) == 0\n"
            f"mm = mmap.mmap(fd, sz, access=mmap.ACCESS_READ)\n"
            f"s = sum(mm[o] for o in range(0, sz, 524288))\n"
            f"mm.close(); os.close(fd); assert s > 0\n"
        )
        rc, data, out = run_profiler(["--max-major-faults", "5"], code, work_dir=disk_dir)
        Path(p).unlink(missing_ok=True)
        assert rc == 1 and has_failure(data, "max-major-faults"), out
        return f"majflt={first_run(data)['major_faults']}"

    def c19_warm_mmap_eviction_regression() -> str:
        p = str(disk_dir / "c19_warm.bin")
        with open(p, "wb") as f:
            f.write(b"\x7e" * (16 << 20))
            f.flush()
            os.fsync(f.fileno())
        code = (
            f"import ctypes, mmap, os\n"
            f"libc = ctypes.CDLL('libc.so.6')\n"
            f"fd = os.open({p!r}, os.O_RDONLY)\n"
            f"sz = 16 << 20\n"
            f"assert libc.posix_fadvise(fd, ctypes.c_longlong(0), ctypes.c_longlong(sz), ctypes.c_int(4)) == 0\n"
            f"mm = mmap.mmap(fd, sz, access=mmap.ACCESS_READ)\n"
            f"mm.madvise(mmap.MADV_RANDOM)\n"
            f"s = sum(mm[o] for o in range(0, sz, 65536))\n"
            f"mm.close(); os.close(fd); assert s > 0\n"
        )
        rc, data, out = run_profiler(["--repeat", "2", "--warm-max-major-faults", "2"], code, work_dir=disk_dir)
        Path(p).unlink(missing_ok=True)
        assert rc == 1 and has_failure(data, "warm-max-major-faults"), out
        assert not first_run(data)["failures"], out
        return f"cold={first_run(data)['major_faults']} warm={second_run(data)['major_faults']}"

    def c20_minor_fault_storm() -> str:
        code = "b = bytearray(200<<20)\nb[::4096] = b'\\x01' * ((200<<20)//4096)\n"
        rc, data, out = run_profiler(["--max-minor-faults", "15000"], code, work_dir=disk_dir)
        assert rc == 1 and has_failure(data, "max-minor-faults"), out
        return f"minflt={first_run(data)['minor_faults']}"

    def c21_mmap_munmap_churn() -> str:
        code = (
            "import mmap\n"
            "for _ in range(400):\n"
            "  m = mmap.mmap(-1, 512<<10)\n"
            "  m[::4096] = b'\\x01' * 128\n"
            "  m.close()\n"
        )
        rc, data, out = run_profiler(["--max-minor-faults", "15000"], code, work_dir=disk_dir)
        assert rc == 1 and has_failure(data, "max-minor-faults"), out
        return f"churn_minflt={first_run(data)['minor_faults']}"

    def c22_madvise_dontneed_refault() -> str:
        code = (
            "import mmap\n"
            "sz = 32<<20\n"
            "m = mmap.mmap(-1, sz)\n"
            "pat = b'\\x01' * (sz // 4096)\n"
            "for _ in range(6):\n"
            "  m[::4096] = pat\n"
            "  m.madvise(mmap.MADV_DONTNEED)\n"
            "m.close()\n"
        )
        rc, data, out = run_profiler(["--max-minor-faults", "20000"], code, work_dir=disk_dir)
        assert rc == 1 and has_failure(data, "max-minor-faults"), out
        return f"refault_minflt={first_run(data)['minor_faults']}"

    def c23_physical_disk_read_storm() -> str:
        p = str(disk_dir / "c23_read.bin")
        with open(p, "wb") as f:
            f.write(b"\x99" * (28 << 20))
            f.flush()
            os.fsync(f.fileno())
        code = (
            f"import ctypes, os, time\n"
            f"libc = ctypes.CDLL('libc.so.6')\n"
            f"fd = os.open({p!r}, os.O_RDONLY)\n"
            f"sz = 28 << 20\n"
            f"assert libc.posix_fadvise(fd, ctypes.c_longlong(0), ctypes.c_longlong(sz), ctypes.c_int(4)) == 0\n"
            f"tot = 0\n"
            f"for off in range(0, sz, 1<<20): tot += len(os.pread(fd, 1<<20, off))\n"
            f"os.close(fd); time.sleep(0.05); assert tot == sz\n"
        )
        rc, data, out = run_profiler(["--max-read-mb", "8"], code, work_dir=disk_dir)
        Path(p).unlink(missing_ok=True)
        assert rc == 1 and has_failure(data, "max-read-mb"), out
        return f"read={first_run(data)['read_mb']} MB"

    def d24_unclosed_file_fd_leak() -> str:
        code = (
            "import time\n"
            "fds = [open('/dev/null', 'rb') for _ in range(200)]\n"
            "time.sleep(0.12)\n"
            "for f in fds: f.close()\n"
        )
        rc, data, out = run_profiler(["--max-fds", "100"], code, work_dir=disk_dir)
        assert rc == 1 and has_failure(data, "max-fds"), out
        return f"peak_fds={first_run(data)['peak_fds']}"

    def d25_pipe_fd_leak() -> str:
        code = (
            "import os, time\n"
            "ps = [os.pipe() for _ in range(100)]\n"
            "time.sleep(0.12)\n"
            "for r, w in ps: os.close(r); os.close(w)\n"
        )
        rc, data, out = run_profiler(["--max-fds", "100"], code, work_dir=disk_dir)
        assert rc == 1 and has_failure(data, "max-fds"), out
        return f"pipe_fds={first_run(data)['peak_fds']}"

    def d26_socketpair_fd_leak() -> str:
        code = (
            "import socket, time\n"
            "ss = [socket.socketpair() for _ in range(100)]\n"
            "time.sleep(0.12)\n"
            "for a, b in ss: a.close(); b.close()\n"
        )
        rc, data, out = run_profiler(["--max-fds", "100"], code, work_dir=disk_dir)
        assert rc == 1 and has_failure(data, "max-fds"), out
        return f"sock_fds={first_run(data)['peak_fds']}"

    def d27_vma_fragmentation_leak() -> str:
        code = (
            "import mmap, time\n"
            "ms = []\n"
            "for i in range(320):\n"
            "  prot = mmap.PROT_READ if i % 2 == 0 else (mmap.PROT_READ | mmap.PROT_WRITE)\n"
            "  ms.append(mmap.mmap(-1, 4096, prot=prot))\n"
            "time.sleep(0.12)\n"
            "for m in ms: m.close()\n"
        )
        rc, data, out = run_profiler(["--max-vmas", "200"], code, work_dir=disk_dir)
        assert rc == 1 and has_failure(data, "max-vmas"), out
        return f"peak_vmas={first_run(data)['peak_vmas']}"

    def d28_thread_explosion() -> str:
        code = (
            "import threading, time\n"
            "bar = threading.Barrier(64)\n"
            "def w(): bar.wait(); time.sleep(0.12)\n"
            "ts = [threading.Thread(target=w) for _ in range(64)]\n"
            "for t in ts: t.start()\n"
            "for t in ts: t.join()\n"
        )
        rc, data, out = run_profiler(["--max-threads", "32"], code, work_dir=disk_dir)
        assert rc == 1 and has_failure(data, "max-threads"), out
        return f"peak_threads={first_run(data)['peak_threads']}"

    def d29_orphan_child_surviving() -> str:
        code = (
            "import subprocess, sys, time\n"
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
            "time.sleep(0.06)\n"
        )
        rc, data, out = run_profiler(["--forbid-orphans"], code, work_dir=disk_dir)
        assert rc == 1 and has_failure(data, "forbid-orphans"), out
        r = first_run(data)
        opids = r["orphan_pids"]
        assert isinstance(opids, list) and len(opids) >= 1
        time.sleep(0.05)
        for pid in opids:
            try:
                os.kill(int(pid), 0)
                raise AssertionError(f"orphan pid {pid} was not cleaned up!")
            except ProcessLookupError:
                pass
        return f"orphans={opids} (cleaned)"

    def d30_spill_file_plus_fd_leak() -> str:
        code = (
            f"import os, tempfile, time\n"
            f"files = []\n"
            f"for i in range(150):\n"
            f"  f = tempfile.NamedTemporaryFile(dir={d!r}, prefix='d30_', delete=False)\n"
            f"  if i < 16: f.write(b'H' * (1<<20)); f.flush(); os.fsync(f.fileno())\n"
            f"  files.append(f)\n"
            f"time.sleep(0.12)\n"
            f"for f in files:\n"
            f"  name = f.name; f.close(); os.unlink(name)\n"
        )
        rc, data, out = run_profiler(["--max-fds", "100", "--max-write-mb", "6"], code, work_dir=disk_dir)
        assert rc == 1 and has_failure(data, "max-fds") and has_failure(data, "max-write-mb"), out
        r = first_run(data)
        return f"fds={r['peak_fds']} write={r['write_mb']} MB"

    def e31_cgroup_oom_parent() -> str:
        code = "import time; time.sleep(0.04); b = bytearray(128<<20)\nfor i in range(0, len(b), 4096): b[i] = 1\n"
        rc, data, out = run_profiler(["--ram-cap", "64M", "--forbid-oom"], code, work_dir=disk_dir)
        assert rc == 1 and has_failure(data, "forbid-oom"), out
        r = first_run(data)
        assert r["oom_killed"] is True and int(r["cgroup_oom_kills"]) >= 1 and r["status"] == "OOM_KILL", r
        return f"status={r['status']} oom_kills={r['cgroup_oom_kills']} cg_peak={r['cgroup_peak_mb']} MB"

    def e32_cgroup_oom_child() -> str:
        child = "b = bytearray(128<<20)\nfor i in range(0, len(b), 4096): b[i] = 1"
        code = (
            f"import subprocess, sys, time\n"
            f"time.sleep(0.04)\n"
            f"subprocess.run([sys.executable, '-c', {child!r}])\n"
            f"sys.exit(0)\n"
        )
        rc, data, out = run_profiler(["--ram-cap", "64M", "--forbid-oom"], code, work_dir=disk_dir)
        assert rc == 1 and has_failure(data, "forbid-oom"), out
        r = first_run(data)
        assert r["oom_killed"] is True and int(r["cgroup_oom_kills"]) >= 1, r
        return f"child_oom_kills={r['cgroup_oom_kills']} parent_rc={r['exit_code']}"

    def e33_cgroup_memory_peak_accuracy() -> str:
        code = "import time\nb = bytearray(72<<20)\nb[::4096] = b'\\x01' * ((72<<20)//4096)\ntime.sleep(0.1)\n"
        rc_ok, d_ok, out_ok = run_profiler(
            ["--ram-cap", "160M", "--forbid-oom", "--max-rss-mb", "130"], code, work_dir=disk_dir
        )
        assert rc_ok == 0, out_ok
        r_ok = first_run(d_ok)
        assert r_ok["cgroup_peak_mb"] is not None and float(r_ok["cgroup_peak_mb"]) >= 60.0, r_ok
        rc_bad, d_bad, out_bad = run_profiler(
            ["--ram-cap", "160M", "--forbid-oom", "--max-rss-mb", "40"], code, work_dir=disk_dir
        )
        assert rc_bad == 1 and has_failure(d_bad, "max-rss-mb"), out_bad
        return f"cg_peak={r_ok['cgroup_peak_mb']} MB rss={r_ok['peak_rss_mb']} MB"

    def e34_cgroup_scope_disk_write() -> str:
        p = str(disk_dir / "e34_cg_io.bin")
        code = (
            f"import os, time\n"
            f"with open({p!r}, 'wb') as f:\n"
            f"  f.write(b'I' * (24<<20)); f.flush(); os.fsync(f.fileno())\n"
            f"time.sleep(0.06)\n"
        )
        rc, data, out = run_profiler(
            ["--ram-cap", "256M", "--forbid-oom", "--max-write-mb", "8"], code, work_dir=disk_dir
        )
        Path(p).unlink(missing_ok=True)
        assert rc == 1 and has_failure(data, "max-write-mb"), out
        return f"cg_scope_write={first_run(data)['write_mb']} MB"

    def e35_sigkill_vs_oom_distinction() -> str:
        code = "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"
        rc, data, out = run_profiler(["--forbid-nonzero"], code, work_dir=disk_dir)
        assert rc == 1 and has_failure(data, "forbid-nonzero"), out
        r = first_run(data)
        assert r["status"] == "SIGKILL" and r["oom_killed"] is False and r["signal_name"] == "SIGKILL", r
        return f"status={r['status']} oom_killed={r['oom_killed']}"

    def f36_sigfpe_div_zero() -> str:
        code = "import os, signal; os.kill(os.getpid(), signal.SIGFPE)"
        rc, data, out = run_profiler(["--forbid-nonzero"], code, work_dir=disk_dir)
        assert rc == 1 and has_failure(data, "forbid-nonzero"), out
        r = first_run(data)
        assert r["signal_name"] == "SIGFPE" and r["status"] == "SIGFPE", r
        return f"status={r['status']} code={r['exit_code']}"

    def f37_sigsegv_null_deref() -> str:
        code = "import ctypes; ctypes.c_int.from_address(0).value"
        rc, data, out = run_profiler(["--forbid-nonzero"], code, work_dir=disk_dir)
        assert rc == 1 and has_failure(data, "forbid-nonzero"), out
        r = first_run(data)
        assert r["signal_name"] == "SIGSEGV" and r["status"] == "SIGSEGV", r
        return f"status={r['status']} code={r['exit_code']}"

    def f38_sigabrt_abort() -> str:
        code = "import ctypes; ctypes.CDLL('libc.so.6').abort()"
        rc, data, out = run_profiler(["--forbid-nonzero"], code, work_dir=disk_dir)
        assert rc == 1 and has_failure(data, "forbid-nonzero"), out
        r = first_run(data)
        assert r["signal_name"] == "SIGABRT" and r["status"] == "SIGABRT", r
        return f"status={r['status']} code={r['exit_code']}"

    def f39_nonzero_exit_code() -> str:
        rc, data, out = run_profiler(["--forbid-nonzero"], "import sys; sys.exit(1)", work_dir=disk_dir)
        assert rc == 1 and has_failure(data, "forbid-nonzero"), out
        r = first_run(data)
        assert r["exit_code"] == 1 and r["status"] == "EXIT(1)", r
        return f"status={r['status']}"

    def f40_hang_timeout_reaped() -> str:
        pid_file = disk_dir / "f40_child.pid"
        code = (
            f"import subprocess, sys, time\n"
            f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
            f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
            f"time.sleep(30)\n"
        )
        rc, data, out = run_profiler(["--timeout-s", "0.35"], code, work_dir=disk_dir)
        assert rc == 1 and has_failure(data, "timeout-s"), out
        r = first_run(data)
        assert r["timed_out"] is True and r["status"] == "TIMEOUT", r
        if pid_file.is_file():
            cpid = int(pid_file.read_text().strip())
            pid_file.unlink(missing_ok=True)
            time.sleep(0.05)
            try:
                os.kill(cpid, 0)
                raise AssertionError(f"timed-out child pid {cpid} survived!")
            except ProcessLookupError:
                pass
        return f"status={r['status']} wall={r['wall_s']}s"

    return [
        ("A01", "A.HostRAM", "Steady RSS leak", a01_steady_rss_leak),
        ("A02", "A.HostRAM", "Transient mid-run RSS spike freed before exit", a02_transient_rss_spike),
        ("A03", "A.HostRAM", "Zero-page touched vs untouched huge mmap", a03_touched_vs_untouched_mmap),
        ("A04", "A.HostRAM", "Forked child RSS spike (tree aggregation)", a04_child_rss_spike),
        ("A05", "A.HostRAM", "Multi-thread heap arena bloat", a05_multithread_heap_bloat),
        ("A06", "A.HostRAM", "libc malloc without free across loop", a06_malloc_without_free),
        ("A07", "A.HostRAM", "Buffer copy amplification (2x peak)", a07_buffer_copy_amplification),
        ("A08", "A.HostRAM", "High private-dirty PSS bloat", a08_private_dirty_pss_bloat),
        ("B09", "B.DiskIO", "#190 cold+warm cache rewrite bug", b09_cold_warm_rewrite_bug),
        ("B10", "B.DiskIO", "Large buffered write + fsync hitting SSD", b10_buffered_write_fsync),
        ("B11", "B.DiskIO", "O_SYNC synchronous write storm", b11_osync_write_storm),
        ("B12", "B.DiskIO", "O_DIRECT aligned write storm", b12_odirect_write_storm),
        ("B13", "B.DiskIO", "Write-then-unlink temp spill file", b13_write_then_unlink_spill),
        ("B14", "B.DiskIO", "Tiny-write syscall storm (12k x 1B)", b14_tiny_write_syscall_storm),
        ("B15", "B.DiskIO", "Child process hidden disk write", b15_child_hidden_disk_write),
        ("B16", "B.DiskIO", "Repeated fdatasync latency stall", b16_fdatasync_stall),
        ("C17", "C.Faults", "Random mmap major page faults (DONTNEED)", c17_major_faults_random),
        ("C18", "C.Faults", "Sequential cold-file mmap major faults", c18_major_faults_sequential),
        ("C19", "C.Faults", "Warm-run mmap cache eviction regression", c19_warm_mmap_eviction_regression),
        ("C20", "C.Faults", "Massive anonymous minor page fault storm", c20_minor_fault_storm),
        ("C21", "C.Faults", "Repeated mmap/munmap churn", c21_mmap_munmap_churn),
        ("C22", "C.Faults", "madvise(MADV_DONTNEED) re-fault storm", c22_madvise_dontneed_refault),
        ("C23", "C.Faults", "Large physical disk pread storm", c23_physical_disk_read_storm),
        ("D24", "D.Hygiene", "Unclosed file descriptor leak (200 files)", d24_unclosed_file_fd_leak),
        ("D25", "D.Hygiene", "Pipe FD leak (100 os.pipe)", d25_pipe_fd_leak),
        ("D26", "D.Hygiene", "Socketpair FD leak (100 socketpairs)", d26_socketpair_fd_leak),
        ("D27", "D.Hygiene", "VMA fragmentation leak (320 disjoint mmaps)", d27_vma_fragmentation_leak),
        ("D28", "D.Hygiene", "Thread explosion (64 concurrent threads)", d28_thread_explosion),
        ("D29", "D.Hygiene", "Orphan background child surviving exit", d29_orphan_child_surviving),
        ("D30", "D.Hygiene", "Temp spill write + open FD leak combined", d30_spill_file_plus_fd_leak),
        ("E31", "E.Cgroup", "Parent allocation exceeding --ram-cap OOM kill", e31_cgroup_oom_parent),
        ("E32", "E.Cgroup", "Child process exceeding --ram-cap OOM kill", e32_cgroup_oom_child),
        ("E33", "E.Cgroup", "Cgroup memory.peak measurement under --ram-cap", e33_cgroup_memory_peak_accuracy),
        ("E34", "E.Cgroup", "Disk write burst inside --ram-cap scope", e34_cgroup_scope_disk_write),
        ("E35", "E.Cgroup", "SIGKILL clearly distinguished from OOM & OK", e35_sigkill_vs_oom_distinction),
        ("F36", "F.Crash", "SIGFPE divide-by-zero (#187 signal)", f36_sigfpe_div_zero),
        ("F37", "F.Crash", "SIGSEGV hardware null dereference", f37_sigsegv_null_deref),
        ("F38", "F.Crash", "SIGABRT libc abort()", f38_sigabrt_abort),
        ("F39", "F.Crash", "Non-zero exit code (exit 1)", f39_nonzero_exit_code),
        ("F40", "F.Crash", "Hung process + child killed on --timeout-s", f40_hang_timeout_reaped),
    ]


def build_gpu_cases(disk_dir: Path, gpu_index: int) -> list[tuple[str, str, str, object]]:
    gflags = ["--gpu-index", str(gpu_index)]

    def g41_steady_vram() -> str:
        code = (
            "import ctypes, time\n"
            "rt = ctypes.CDLL('libcudart.so')\n"
            "p = ctypes.c_void_p()\n"
            "assert rt.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(1024<<20)) == 0\n"
            "time.sleep(0.25)\n"
            "rt.cudaFree(p)\n"
        )
        rc, data, out = run_profiler([*gflags, "--max-vram-mb", "600"], code, work_dir=disk_dir, use_gpu=True)
        assert rc == 1 and has_failure(data, "max-vram-mb"), out
        return f"peak_vram={first_run(data)['peak_vram_mb']} MiB"

    def g42_transient_vram_spike() -> str:
        code = (
            "import ctypes, time\n"
            "rt = ctypes.CDLL('libcudart.so')\n"
            "p = ctypes.c_void_p()\n"
            "assert rt.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(1536<<20)) == 0\n"
            "time.sleep(0.30)\n"
            "assert rt.cudaFree(p) == 0\n"
            "time.sleep(0.20)\n"
        )
        rc, data, out = run_profiler([*gflags, "--max-vram-mb", "1024"], code, work_dir=disk_dir, use_gpu=True)
        assert rc == 1 and has_failure(data, "max-vram-mb"), out
        r = first_run(data)
        return f"peak_vram={r['peak_vram_mb']} MiB leak={r['vram_leak_mb']} MiB"

    def g43_cudamalloc_oom() -> str:
        code = (
            "import ctypes, sys\n"
            "rt = ctypes.CDLL('libcudart.so')\n"
            "p = ctypes.c_void_p()\n"
            "err = rt.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(256<<30))\n"
            "sys.exit(int(err))\n"
        )
        rc, data, out = run_profiler([*gflags, "--forbid-nonzero"], code, work_dir=disk_dir, use_gpu=True)
        assert rc == 1 and has_failure(data, "forbid-nonzero"), out
        return f"cuda_oom_rc={first_run(data)['exit_code']}"

    def g44_vram_fragmentation_multiblock() -> str:
        code = (
            "import ctypes, time\n"
            "rt = ctypes.CDLL('libcudart.so')\n"
            "ptrs = []\n"
            "for _ in range(50):\n"
            "  p = ctypes.c_void_p()\n"
            "  assert rt.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(32<<20)) == 0\n"
            "  ptrs.append(p)\n"
            "time.sleep(0.25)\n"
            "for p in ptrs: rt.cudaFree(p)\n"
        )
        rc, data, out = run_profiler([*gflags, "--max-vram-mb", "1024"], code, work_dir=disk_dir, use_gpu=True)
        assert rc == 1 and has_failure(data, "max-vram-mb"), out
        return f"50x32MiB peak_vram={first_run(data)['peak_vram_mb']} MiB"

    def g45_cuda_cublas_context_overhead() -> str:
        code = (
            "import ctypes, time\n"
            "rt = ctypes.CDLL('libcudart.so')\n"
            "assert rt.cudaFree(ctypes.c_void_p(0)) == 0\n"
            "for name in ('libcublas.so', 'libcublas.so.12', 'libcublas.so.11'):\n"
            "  try:\n"
            "    bl = ctypes.CDLL(name)\n"
            "    h = ctypes.c_void_p()\n"
            "    if bl.cublasCreate_v2(ctypes.byref(h)) == 0:\n"
            "      time.sleep(0.20)\n"
            "      bl.cublasDestroy_v2(h)\n"
            "      break\n"
            "  except OSError:\n"
            "    continue\n"
            "else:\n"
            "  time.sleep(0.20)\n"
        )
        rc, data, out = run_profiler([*gflags, "--max-vram-mb", "50"], code, work_dir=disk_dir, use_gpu=True)
        assert rc == 1 and has_failure(data, "max-vram-mb"), out
        return f"ctx_vram={first_run(data)['peak_vram_mb']} MiB"

    def g46_pinned_host_rss_spike() -> str:
        code = (
            "import ctypes, time\n"
            "rt = ctypes.CDLL('libcudart.so')\n"
            "p = ctypes.c_void_p()\n"
            "assert rt.cudaHostAlloc(ctypes.byref(p), ctypes.c_size_t(256<<20), ctypes.c_uint(0)) == 0\n"
            "ctypes.memset(p.value, 1, 256<<20)\n"
            "time.sleep(0.15)\n"
            "rt.cudaFreeHost(p)\n"
        )
        rc, data, out = run_profiler([*gflags, "--max-rss-mb", "150"], code, work_dir=disk_dir, use_gpu=True)
        assert rc == 1 and has_failure(data, "max-rss-mb"), out
        return f"pinned_rss={first_run(data)['peak_rss_mb']} MB"

    def g47_pinned_host_ram_cap_oom() -> str:
        code = (
            "import ctypes, sys, time\n"
            "time.sleep(0.04)\n"
            "rt = ctypes.CDLL('libcudart.so')\n"
            "p = ctypes.c_void_p()\n"
            "err = rt.cudaHostAlloc(ctypes.byref(p), ctypes.c_size_t(160<<20), ctypes.c_uint(0))\n"
            "if err == 0:\n"
            "  ctypes.memset(p.value, 1, 160<<20)\n"
            "  rt.cudaFreeHost(p)\n"
            "sys.exit(int(err))\n"
        )
        rc, data, out = run_profiler(
            [*gflags, "--ram-cap", "64M", "--forbid-oom", "--forbid-nonzero"], code, work_dir=disk_dir, use_gpu=True
        )
        assert rc == 1 and (has_failure(data, "forbid-oom") or has_failure(data, "forbid-nonzero")), out
        r = first_run(data)
        return f"status={r['status']} oom_kills={r['cgroup_oom_kills']}"

    def g48_child_gpu_vram_spike() -> str:
        child = (
            "import ctypes, time; rt = ctypes.CDLL('libcudart.so'); p = ctypes.c_void_p(); "
            "assert rt.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(1024<<20)) == 0; time.sleep(0.25); rt.cudaFree(p)"
        )
        code = f"import subprocess, sys; subprocess.check_call([sys.executable, '-c', {child!r}])"
        rc, data, out = run_profiler([*gflags, "--max-vram-mb", "600"], code, work_dir=disk_dir, use_gpu=True)
        assert rc == 1 and has_failure(data, "max-vram-mb"), out
        return f"child_vram={first_run(data)['peak_vram_mb']} MiB"

    def g49_triple_threat_vram_ram_ssd() -> str:
        p = str(disk_dir / "g49_combo.bin")
        code = (
            f"import ctypes, os, time\n"
            f"rt = ctypes.CDLL('libcudart.so')\n"
            f"gp = ctypes.c_void_p()\n"
            f"assert rt.cudaMalloc(ctypes.byref(gp), ctypes.c_size_t(1024<<20)) == 0\n"
            f"ram = bytearray(160<<20)\n"
            f"ram[::4096] = b'\\x01' * ((160<<20)//4096)\n"
            f"with open({p!r}, 'wb') as f:\n"
            f"  f.write(b'Z' * (24<<20)); f.flush(); os.fsync(f.fileno())\n"
            f"time.sleep(0.25)\n"
            f"rt.cudaFree(gp)\n"
        )
        rc, data, out = run_profiler(
            [*gflags, "--max-vram-mb", "600", "--max-rss-mb", "100", "--max-write-mb", "8"],
            code,
            work_dir=disk_dir,
            use_gpu=True,
        )
        Path(p).unlink(missing_ok=True)
        assert (
            rc == 1
            and has_failure(data, "max-vram-mb")
            and has_failure(data, "max-rss-mb")
            and has_failure(data, "max-write-mb")
        ), out
        r = first_run(data)
        return f"vram={r['peak_vram_mb']} MiB rss={r['peak_rss_mb']} MB write={r['write_mb']} MB"

    def g50_orphan_gpu_vram_leak() -> str:
        ready = disk_dir / "g50_ready"
        pidf = disk_dir / "g50_pid"
        holder = (
            f"import ctypes, os, time\n"
            f"rt = ctypes.CDLL('libcudart.so')\n"
            f"p = ctypes.c_void_p()\n"
            f"assert rt.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(512<<20)) == 0\n"
            f"open({str(pidf)!r}, 'w').write(str(os.getpid()))\n"
            f"open({str(ready)!r}, 'w').write('ok')\n"
            f"time.sleep(30)\n"
        )
        code = (
            f"import os, subprocess, sys, time\n"
            f"subprocess.Popen([sys.executable, '-c', {holder!r}])\n"
            f"for _ in range(200):\n"
            f"  if os.path.exists({str(ready)!r}): break\n"
            f"  time.sleep(0.02)\n"
        )
        try:
            rc, data, out = run_profiler(
                [*gflags, "--max-vram-leak-mb", "100", "--forbid-orphans"], code, work_dir=disk_dir, use_gpu=True
            )
            assert rc == 1 and has_failure(data, "max-vram-leak-mb") and has_failure(data, "forbid-orphans"), out
            r = first_run(data)
            return f"vram_leak={r['vram_leak_mb']} MiB orphans={r['orphan_pids']} (cleaned)"
        finally:
            if pidf.is_file():
                try:
                    os.kill(int(pidf.read_text().strip()), 9)
                except OSError:
                    pass
                pidf.unlink(missing_ok=True)
            ready.unlink(missing_ok=True)

    return [
        ("G41", "G.GPU", "Steady VRAM allocation exceeding --max-vram-mb", g41_steady_vram),
        ("G42", "G.GPU", "Transient mid-run VRAM spike freed before exit", g42_transient_vram_spike),
        ("G43", "G.GPU", "cudaMalloc OOM failure caught", g43_cudamalloc_oom),
        ("G44", "G.GPU", "VRAM fragmentation (50 x 32 MiB blocks)", g44_vram_fragmentation_multiblock),
        ("G45", "G.GPU", "CUDA context + cuBLAS init overhead visibility", g45_cuda_cublas_context_overhead),
        ("G46", "G.GPU", "Pinned host memory (cudaHostAlloc) RSS spike", g46_pinned_host_rss_spike),
        ("G47", "G.GPU", "Pinned host memory hitting --ram-cap OOM", g47_pinned_host_ram_cap_oom),
        ("G48", "G.GPU", "Child GPU process VRAM spike (tree tracking)", g48_child_gpu_vram_spike),
        ("G49", "G.GPU", "Simultaneous VRAM + host RAM + SSD write combo", g49_triple_threat_vram_ram_ssd),
        ("G50", "G.GPU", "Persistent orphan GPU VRAM holder leak", g50_orphan_gpu_vram_leak),
    ]


def build_negative_controls(disk_dir: Path, use_gpu: bool, gpu_index: int) -> list[tuple[str, str, str, object]]:
    def c01_clean_cpu() -> str:
        code = "import time; x = sum(range(10000)); time.sleep(0.05); assert x > 0"
        rc, data, out = run_profiler(
            [
                "--max-wall-s",
                "5",
                "--max-rss-mb",
                "128",
                "--max-pss-mb",
                "128",
                "--max-major-faults",
                "0",
                "--max-minor-faults",
                "20000",
                "--max-write-mb",
                "1",
                "--max-fds",
                "64",
                "--max-vmas",
                "250",
                "--max-threads",
                "8",
                "--forbid-nonzero",
                "--forbid-oom",
                "--forbid-orphans",
            ],
            code,
            work_dir=disk_dir,
        )
        assert rc == 0 and data.get("passed") is True, out
        r = first_run(data)
        return f"rss={r['peak_rss_mb']} MB write={r['write_mb']} MB majflt={r['major_faults']}"

    def c02_clean_cold_warm_cache() -> str:
        p = str(disk_dir / "c02_good_cache.bin")
        code = (
            f"import os, time\n"
            f"if not os.path.exists({p!r}):\n"
            f"  with open({p!r}, 'wb') as f: f.write(b'K' * (12<<20)); f.flush(); os.fsync(f.fileno())\n"
            f"else:\n"
            f"  with open({p!r}, 'rb') as f: assert len(f.read()) == (12<<20)\n"
            f"time.sleep(0.04)\n"
        )
        rc, data, out = run_profiler(
            ["--repeat", "2", "--warm-max-write-mb", "1", "--warm-max-major-faults", "0", "--forbid-nonzero"],
            code,
            work_dir=disk_dir,
        )
        Path(p).unlink(missing_ok=True)
        assert rc == 0 and data.get("passed") is True, out
        return f"cold_write={first_run(data)['write_mb']} MB warm_write={second_run(data)['write_mb']} MB"

    def c03_clean_ram_cap() -> str:
        code = "import time; b = bytearray(24<<20); b[::4096] = b'\\x01'*((24<<20)//4096); time.sleep(0.06)"
        rc, data, out = run_profiler(
            ["--ram-cap", "256M", "--forbid-oom", "--forbid-nonzero", "--max-rss-mb", "128"],
            code,
            work_dir=disk_dir,
        )
        assert rc == 0 and data.get("passed") is True, out
        r = first_run(data)
        return f"rss={r['peak_rss_mb']} MB cg_peak={r['cgroup_peak_mb']} MB"

    controls: list[tuple[str, str, str, object]] = [
        ("N01", "Control", "Clean CPU workload (0 false positives)", c01_clean_cpu),
        ("N02", "Control", "Clean cold+warm cached workload", c02_clean_cold_warm_cache),
        ("N03", "Control", "Clean --ram-cap 256M workload", c03_clean_ram_cap),
    ]

    if use_gpu:
        def c04_clean_gpu() -> str:
            code = (
                "import ctypes, time\n"
                "rt = ctypes.CDLL('libcudart.so')\n"
                "p = ctypes.c_void_p()\n"
                "assert rt.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(256<<20)) == 0\n"
                "time.sleep(0.15)\n"
                "assert rt.cudaFree(p) == 0\n"
            )
            rc, data, out = run_profiler(
                [
                    "--gpu-index",
                    str(gpu_index),
                    "--max-vram-mb",
                    "1500",
                    "--max-vram-leak-mb",
                    "32",
                    "--forbid-oom",
                    "--forbid-orphans",
                    "--forbid-nonzero",
                ],
                code,
                work_dir=disk_dir,
                use_gpu=True,
            )
            assert rc == 0 and data.get("passed") is True, out
            r = first_run(data)
            return f"vram={r['peak_vram_mb']} MiB leak={r['vram_leak_mb']} MiB"

        controls.append(("N04", "Control", "Clean GPU CUDA alloc/free within budget", c04_clean_gpu))

    return controls


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify profile_mem.py detects 50 real OS/kernel/GPU bugs with 0 false positives.")
    ap.add_argument("--gpu", action="store_true", help="Include the 10 real CUDA/VRAM bug scenarios + GPU clean control")
    ap.add_argument("--gpu-index", type=int, default=0, help="GPU index for --gpu scenarios (default: 0)")
    args = ap.parse_args(argv)

    disk_root = pick_disk_tmp()
    work_dir = Path(tempfile.mkdtemp(prefix="test_profile_mem_", dir=str(disk_root)))
    results: list[CaseResult] = []
    t_all = time.monotonic()
    try:
        cases = build_host_cases(work_dir)
        if args.gpu:
            cases.extend(build_gpu_cases(work_dir, args.gpu_index))
        cases.extend(build_negative_controls(work_dir, args.gpu, args.gpu_index))

        for cid, cat, name, fn in cases:
            t0 = time.monotonic()
            try:
                detail = str(fn())  # type: ignore[operator]
                dt = time.monotonic() - t0
                results.append(CaseResult(cid, cat, name, True, detail, dt))
                print(f"PASS  {cid} [{cat:<9s}] {name:<48s} {dt:5.2f}s  ({detail})", flush=True)
            except Exception as exc:
                dt = time.monotonic() - t0
                results.append(CaseResult(cid, cat, name, False, str(exc), dt))
                print(f"FAIL  {cid} [{cat:<9s}] {name:<48s} {dt:5.2f}s  ({exc})", file=sys.stderr, flush=True)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    total_dt = time.monotonic() - t_all
    bugs = [r for r in results if r.category != "Control"]
    ctrls = [r for r in results if r.category == "Control"]
    bugs_ok = sum(1 for r in bugs if r.passed)
    ctrls_ok = sum(1 for r in ctrls if r.passed)
    fp = len(ctrls) - ctrls_ok
    print(
        f"\nSummary: {bugs_ok}/{len(bugs)} real bugs detected, "
        f"{ctrls_ok}/{len(ctrls)} clean controls passed ({fp} false positives) in {total_dt:.2f}s"
    )
    return 0 if (bugs_ok == len(bugs) and fp == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
