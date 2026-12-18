"""Run project Python inside a disposable, local Linux Docker container."""

import os
from pathlib import Path
import re
import stat
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4

from agentproject.permissions import SERVICE_ROOT, Permission, is_reparse
from agentproject.runtime.audit import record
from agentproject.tools.command_process import run_process


def validate_workspace(permission: Permission, deadline: float) -> str:
    root = permission.root
    if root == root.parent or SERVICE_ROOT.is_relative_to(root):
        raise PermissionError("命令工作区请使用专用项目目录，避免授权 Agent 服务及其配置。")
    def walk_error(error):
        raise error

    for parent, folders, files in os.walk(root, onerror=walk_error):
        for part in [*folders, *files]:
            if permission.cancelled:
                return "revoked"
            if monotonic() >= deadline:
                return "timeout"
            path = Path(parent) / part
            info = path.lstat()
            if (is_reparse(info) or (stat.S_ISDIR(info.st_mode) and path.is_mount())
                    or (not stat.S_ISDIR(info.st_mode)
                        and (not stat.S_ISREG(info.st_mode) or info.st_nlink > 1))):
                raise PermissionError("命令工作区不能包含符号链接、重解析点或多重硬链接。")
    return ""


def run_container(settings, permission: Permission, args, cwd: Path, env, stdout, stderr, seconds):
    root = permission.root
    docker = settings.workspace_docker_executable
    if not docker or not docker.is_absolute() or not docker.is_file():
        raise PermissionError("Docker 可执行文件必须是已安装程序的绝对路径。")
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", settings.workspace_container_image):
        raise PermissionError("隔离镜像必须使用本机已安装镜像的完整 sha256 ID。")
    if args.program != "python":
        raise PermissionError("当前工作区容器只提供镜像内的 Python 命令。")
    if any(char in str(root) for char in (',', '"', '\r', '\n')) or str(root).startswith("\\\\"):
        raise PermissionError("容器工作区不支持 UNC 或含挂载分隔字符的路径。")

    deadline = monotonic() + seconds
    if reason := validate_workspace(permission, deadline):
        return None, reason

    host = "npipe:////./pipe/docker_engine" if os.name == "nt" else "unix:///var/run/docker.sock"
    name = "agent-v13-" + uuid4().hex
    relative = cwd.relative_to(root).as_posix()
    uid = os.getuid() if hasattr(os, "getuid") else 0
    user = f"{uid}:{os.getgid()}" if uid else "65534:65534"
    with TemporaryDirectory(prefix="agent-docker-") as config:
        cli = [str(docker), "--config", config, "--host", host]
        create = [
            *cli, "create", "--name", name, "--rm", "--platform", "linux", "--pull", "never",
            "--network", "none", "--read-only", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges", "--user", user,
            "--pids-limit", "64", "--memory", "512m", "--cpus", "1",
            "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=64m",
            "--mount", f"type=bind,source={root.as_posix()},target=/workspace,bind-recursive=disabled",
            "--workdir", "/workspace" + ("/" + relative if relative != "." else ""),
            "--entrypoint", "/usr/bin/timeout", settings.workspace_container_image,
            "--signal=KILL", str(max(1, int(seconds))), "python", "-E", "-B", "-X", "utf8", *args.args,
        ]
        try:
            code, reason = run_process(create, cwd=None, env=env, stdout=subprocess.DEVNULL, stderr=stderr,
                                       seconds=deadline - monotonic(), cancelled=lambda: permission.cancelled)
            if code != 0 or reason:
                return code, reason or "isolation_unavailable"
            return run_process([*cli, "start", "--attach", name], cwd=None, env=env, stdout=stdout,
                               stderr=stderr, seconds=deadline - monotonic(), cancelled=lambda: permission.cancelled)
        finally:
            # If the client or service is interrupted, the in-container deadline
            # also stops the command. Never retry against a different engine.
            for _ in range(2):
                try:
                    cleanup = subprocess.run([*cli, "rm", "--force", name], env=env,
                                             capture_output=True, timeout=3, check=False)
                except (OSError, subprocess.TimeoutExpired):
                    continue
                if cleanup.returncode == 0 or b"No such container" in cleanup.stderr:
                    break
            else:
                record(settings, "permission.container_cleanup", container=name,
                       status="failed", reason="Docker did not confirm removal")
