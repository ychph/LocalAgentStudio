"""Run and stop a command as a unit. Windows starts it behind a Job Object gate."""

import ctypes
from ctypes import wintypes
import json
import os
import signal
import subprocess
import sys
from time import monotonic


class _BasicLimits(ctypes.Structure):
    _fields_ = [
        ("per_process_time", ctypes.c_longlong), ("per_job_time", ctypes.c_longlong),
        ("flags", wintypes.DWORD), ("min_working_set", ctypes.c_size_t),
        ("max_working_set", ctypes.c_size_t), ("active_processes", wintypes.DWORD),
        ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD),
        ("scheduling", wintypes.DWORD),
    ]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [("basic", _BasicLimits), ("io", ctypes.c_ulonglong * 6),
                ("memory", ctypes.c_size_t * 4)]


class _WindowsJob:
    def __init__(self, *, workspace_limits=False):
        api = ctypes.WinDLL("kernel32", use_last_error=True)
        self.create = api.CreateJobObjectW
        self.create.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        self.create.restype = wintypes.HANDLE
        self.configure = api.SetInformationJobObject
        self.configure.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        self.assign = api.AssignProcessToJobObject
        self.assign.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        self.close = api.CloseHandle
        self.close.argtypes = [wintypes.HANDLE]
        self.handle = self.create(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = _ExtendedLimits()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if workspace_limits:
            limits.basic.flags |= 0x8 | 0x200  # Active process and job memory limits.
            limits.basic.active_processes = 16
            limits.memory[1] = 512 * 1024 * 1024  # JobMemoryLimit.
        if not self.configure(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            error = ctypes.get_last_error()
            self.close(self.handle)
            raise ctypes.WinError(error)

    def attach(self, process):
        self.attach_handle(int(process._handle))

    def attach_handle(self, handle):
        if not self.assign(self.handle, handle):
            raise ctypes.WinError(ctypes.get_last_error())


_GATE = (
    "import json, subprocess, sys;"
    "line = sys.stdin.buffer.readline();"
    "sys.exit(subprocess.call(json.loads(line), stdin=subprocess.DEVNULL) if line else 125)"
)


def run_process(command, *, cwd, env, stdout, stderr, seconds: float,
                cancelled=lambda: False) -> tuple[int | None, str]:
    if cancelled():
        return None, "revoked"
    if seconds <= 0:
        return None, "timeout"
    deadline = monotonic() + seconds
    windows = os.name == "nt"
    job = _WindowsJob() if windows else None
    process = None
    try:
        process = subprocess.Popen(
            [sys.executable, "-I", "-c", _GATE] if windows else command, cwd=cwd, env=env,
            stdin=subprocess.PIPE if windows else subprocess.DEVNULL, stdout=stdout, stderr=stderr,
            start_new_session=not windows, creationflags=subprocess.CREATE_NO_WINDOW if windows else 0,
        )
        if job is not None:
            job.attach(process)
            if cancelled():
                return None, "revoked"
            with process.stdin:
                process.stdin.write(json.dumps(command).encode("ascii") + b"\n")
        while True:
            if cancelled():
                return None, "revoked"
            remaining = deadline - monotonic()
            if remaining <= 0:
                return None, "timeout"
            try:
                return process.wait(timeout=min(0.1, remaining)), ""
            except subprocess.TimeoutExpired:
                continue
    finally:
        if job is not None:
            job.close(job.handle)
        if process is not None:
            if windows:
                # Covers failed Job attachment. The gate has not started the command.
                if process.poll() is None:
                    process.kill()
                if process.stdin and not process.stdin.closed:
                    process.stdin.close()
            else:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            process.wait()
