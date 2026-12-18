"""Launch workspace Python in a per-command Windows AppContainer with no network capabilities."""

import ctypes as c
from ctypes import wintypes as w
import os
from pathlib import Path
import subprocess
from uuid import uuid4
import msvcrt
from time import monotonic

from agentproject.runtime.audit import record
from agentproject.tools.command_process import _WindowsJob
from agentproject.tools.workspace_container import validate_workspace

k = c.WinDLL("kernel32", use_last_error=True)
u = c.WinDLL("userenv", use_last_error=True)
a = c.WinDLL("advapi32", use_last_error=True)
ptr = c.c_void_p
size = c.c_size_t


class Startup(c.Structure):
    _fields_ = [(n, t) for n, t in [
        ("cb", w.DWORD), ("reserved", w.LPWSTR), ("desktop", w.LPWSTR), ("title", w.LPWSTR),
        *[(n, w.DWORD) for n in ("x", "y", "xsize", "ysize", "xchars", "ychars", "fill", "flags")],
        ("show", w.WORD), ("reserved_len", w.WORD), ("reserved2", ptr),
        ("stdin", w.HANDLE), ("stdout", w.HANDLE), ("stderr", w.HANDLE),
    ]]


class StartupEx(c.Structure):
    _fields_ = [("info", Startup), ("attrs", ptr)]


class Process(c.Structure):
    _fields_ = [("process", w.HANDLE), ("thread", w.HANDLE), ("pid", w.DWORD), ("tid", w.DWORD)]


class Capabilities(c.Structure):
    _fields_ = [("sid", ptr), ("capabilities", ptr), ("count", w.DWORD), ("reserved", w.DWORD)]


def fn(lib, name, types, result):
    f = getattr(lib, name)
    f.argtypes = types
    f.restype = result
    return f


create_profile = fn(u, "CreateAppContainerProfile", [w.LPCWSTR, w.LPCWSTR, w.LPCWSTR, ptr, w.DWORD, c.POINTER(ptr)], w.LONG)
delete_profile = fn(u, "DeleteAppContainerProfile", [w.LPCWSTR], w.LONG)
sid_text = fn(a, "ConvertSidToStringSidW", [ptr, c.POINTER(w.LPWSTR)], w.BOOL)
init = fn(k, "InitializeProcThreadAttributeList", [ptr, w.DWORD, w.DWORD, c.POINTER(size)], w.BOOL)
update = fn(k, "UpdateProcThreadAttribute", [ptr, w.DWORD, size, ptr, size, ptr, ptr], w.BOOL)
delete_attrs = fn(k, "DeleteProcThreadAttributeList", [ptr], None)
create = fn(k, "CreateProcessW", [w.LPCWSTR, w.LPWSTR, ptr, ptr, w.BOOL, w.DWORD, ptr, w.LPCWSTR,
                                  c.POINTER(StartupEx), c.POINTER(Process)], w.BOOL)
wait = fn(k, "WaitForSingleObject", [w.HANDLE, w.DWORD], w.DWORD)
exit_code = fn(k, "GetExitCodeProcess", [w.HANDLE, c.POINTER(w.DWORD)], w.BOOL)
close = fn(k, "CloseHandle", [w.HANDLE], w.BOOL)
terminate = fn(k, "TerminateProcess", [w.HANDLE,w.DWORD], w.BOOL)
free = fn(k, "LocalFree", [ptr], ptr)
free_sid = fn(a, "FreeSid", [ptr], ptr)


def safe(ok):
    if not ok:
        raise c.WinError(c.get_last_error())



resume = fn(k, "ResumeThread", [w.HANDLE], w.DWORD)

# SECURITY_CAPABILITIES, HANDLE_LIST and process flags from the Windows SDK.
SECURITY_CAPABILITIES = 0x20009
HANDLE_LIST = 0x20002
CREATE_SUSPENDED = 0x4
CREATE_UNICODE_ENVIRONMENT = 0x400
EXTENDED_STARTUPINFO_PRESENT = 0x80000
STARTF_USESTDHANDLES = 0x100


def change_acl(path: Path, operation: str, identity: str):
    utility = Path(os.environ["SystemRoot"]) / "System32" / "icacls.exe"
    subprocess.run([str(utility), str(path), operation, identity, "/L"], capture_output=True,
                   timeout=8, check=True, creationflags=subprocess.CREATE_NO_WINDOW)


def isolated_python(python: Path, args: list[str], cwd: Path, root: Path, sid, stdout, stderr,
                    deadline: float, permission) -> tuple[int | None, str]:
    length = size()
    init(None, 2, 0, c.byref(length))
    buffer = c.create_string_buffer(length.value)
    safe(init(buffer, 2, 0, c.byref(length)))
    job = None
    process = Process()
    try:
        capabilities = Capabilities(sid, None, 0, 0)
        safe(update(buffer, 0, SECURITY_CAPABILITIES, c.byref(capabilities), c.sizeof(capabilities), None, None))
        with open(os.devnull, "rb") as stdin, os.fdopen(os.dup(stdout.fileno()), "wb") as out, \
                os.fdopen(os.dup(stderr.fileno()), "wb") as err:
            handles = (w.HANDLE * 3)(*(msvcrt.get_osfhandle(stream.fileno()) for stream in (stdin, out, err)))
            for handle in handles:
                os.set_handle_inheritable(handle, True)
            safe(update(buffer, 0, HANDLE_LIST, c.byref(handles), c.sizeof(handles), None, None))
            startup = StartupEx()
            startup.info.cb = c.sizeof(startup)
            startup.attrs = c.cast(buffer, ptr)
            startup.info.flags = STARTF_USESTDHANDLES
            startup.info.stdin, startup.info.stdout, startup.info.stderr = handles
            env = {key: os.environ[key] for key in ("APPDATA", "LOCALAPPDATA", "ProgramData", "SystemDrive",
                                                    "SystemRoot", "USERPROFILE", "USERNAME", "WINDIR")
                   if key in os.environ}
            env.update(TEMP=str(root), TMP=str(root))
            environ = c.create_unicode_buffer("\0".join(f"{key}={env[key]}" for key in sorted(env)) + "\0\0")
            command = c.create_unicode_buffer(subprocess.list2cmdline(
                [str(python), "-E", "-B", "-X", "utf8", *args]))
            flags = (subprocess.CREATE_NO_WINDOW | CREATE_SUSPENDED |
                     CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT)
            job = _WindowsJob(workspace_limits=True)
            safe(create(str(python), command, None, None, True, flags, environ, str(cwd),
                        c.byref(startup), c.byref(process)))
            job.attach_handle(process.process)
            if permission.cancelled:
                return None, "revoked"
            if monotonic() >= deadline:
                return None, "timeout"
            safe(resume(process.thread) != 0xFFFFFFFF)
            while not permission.cancelled and monotonic() < deadline:
                status = wait(process.process, 50)
                if status == 0:
                    code = w.DWORD()
                    safe(exit_code(process.process, c.byref(code)))
                    return code.value, ""
                safe(status == 258)
            return None, "revoked" if permission.cancelled else "timeout"
    finally:
        if job:
            job.close(job.handle)
        if process.process:
            # Also covers a failed Job attachment while the primary thread is suspended.
            if wait(process.process, 0) != 0:
                terminate(process.process, 1)
                wait(process.process, 2000)
            close(process.process)
        if process.thread:
            close(process.thread)
        delete_attrs(buffer)


def run_windows_workspace(settings, permission, args, cwd: Path, stdout, stderr, seconds: float):
    python = settings.workspace_windows_python
    if args.program != "python":
        raise PermissionError("Windows 工作区隔离只提供预配置的 Python。")
    if (not python or not python.is_absolute() or not python.is_file()
            or python.name.lower() != "python.exe"):
        raise PermissionError("Windows 隔离需要预配置的独立 python.exe 绝对路径。")
    python = python.resolve()
    root = permission.root
    runtime = python.parent
    if not (runtime / ".v13-workspace-runtime").is_file():
        raise PermissionError("请先使用项目的 Windows 工作区准备脚本创建独立 Python。")
    if runtime.is_relative_to(root) or root.is_relative_to(runtime):
        raise PermissionError("Windows 隔离解释器必须放在项目工作区之外的专用目录。")
    deadline = monotonic() + seconds
    if reason := validate_workspace(permission, deadline):
        return None, reason
    name = "V13Workspace." + uuid4().hex
    sid = ptr()
    result = create_profile(name, name, name, None, 0, c.byref(sid))
    if result:
        stderr.write(f"无法创建 Windows AppContainer ({result & 0xffffffff:#x})。\n".encode("utf-8"))
        return None, "isolation_unavailable"
    label = w.LPWSTR()
    granted = []
    try:
        safe(sid_text(sid, c.byref(label)))
        identity = "*" + label.value
        for path, access in ((runtime, "(OI)(CI)(RX)"), (root, "(OI)(CI)(M)")):
            granted.append(path)
            change_acl(path, "/grant", identity + ":" + access)
        return isolated_python(python, args.args, cwd, root, sid, stdout, stderr, deadline, permission)
    except (OSError, subprocess.SubprocessError) as exc:
        stderr.write(f"Windows AppContainer 执行环境不可用（{type(exc).__name__}）。\n".encode("utf-8"))
        return None, "isolation_unavailable"
    finally:
        for path in reversed(granted):
            try:
                change_acl(path, "/remove:g", identity)
            except (OSError, subprocess.SubprocessError):
                record(settings, "permission.container_cleanup", container=name, status="failed",
                       reason="AppContainer ACL cleanup was not confirmed")
        if label:
            free(label)
        free_sid(sid)
        if delete_profile(name):
            record(settings, "permission.container_cleanup", container=name, status="failed",
                   reason="AppContainer profile removal was not confirmed")
