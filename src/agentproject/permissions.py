"""Server-side grants, live task leases, and filesystem authorization."""

from dataclasses import dataclass, field
import os
from pathlib import Path, PureWindowsPath
from secrets import compare_digest, token_urlsafe
from threading import Event, Lock
from typing import Literal
from urllib.parse import urlsplit
import stat

from agentproject.config import Settings

PermissionMode = Literal["restricted", "workspace", "full-access"]
LEVEL = {"restricted": 0, "workspace": 1, "full-access": 2}
FILE_TOOLS = frozenset({
    "list_files", "search_text", "file_outline", "read_file", "read_document", "write_file", "apply_patch", "git_diff",
})
LOCAL_TOOLS = FILE_TOOLS | {"run_command"}
SKIP = {"node_modules", "__pycache__", "log", "logs", "venv", "dist", "build"}
SECRET_NAMES = {"id_rsa", "id_ed25519", "credentials.json", "secrets.json"}
SERVICE_ROOT = Path(__file__).resolve().parents[2]


def workspace_commands_configured(settings: Settings) -> bool:
    if os.name == "nt" and settings.workspace_windows_python is not None:
        return settings.workspace_windows_python.is_file()
    return bool(settings.workspace_docker_executable and settings.workspace_container_image)


def hidden(part: str) -> bool:
    name = part.casefold()
    return (name.startswith(".") or name in SKIP or name in SECRET_NAMES
            or name.endswith((".env", ".egg-info", ".pem", ".key", ".pfx", ".p12")))


def equal_token(expected: str, actual: str) -> bool:
    return bool(expected and actual and compare_digest(expected.encode(), actual.encode()))


def local_model(settings: Settings) -> bool:
    return (settings.provider == "lm_studio"
            and urlsplit(settings.base_url).hostname in {"localhost", "127.0.0.1", "::1"})


def is_reparse(info) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def normal_path(value: str) -> Path:
    windows = PureWindowsPath(value)
    if windows.drive and not windows.is_absolute():
        raise PermissionError("不允许驱动器相对路径。")
    parts = windows.parts[1:] if windows.anchor else windows.parts
    if (value.replace("\\", "/").startswith(("//?/", "//./"))
            or any(PureWindowsPath(part).is_reserved() or ":" in part for part in parts)):
        raise PermissionError("不支持设备路径、备用数据流或保留文件名。")
    return Path(value.replace("\\", "/"))


def checked_directory(value: str) -> Path:
    path = normal_path(value)
    if not path.is_absolute():
        raise PermissionError("工作目录必须是已存在的绝对路径。")
    resolved = path.resolve(strict=True)
    if not resolved.is_dir():
        raise PermissionError("工作目录必须是已存在的绝对路径。")
    return resolved


def workspace_path(root: Path, path: Path) -> Path:
    """Reject reparse points, junctions, hard-link aliases and protected components."""
    if not path.is_relative_to(root):
        raise PermissionError("路径不在授权工作区内。")
    current = root
    if is_reparse(current.lstat()) or current.resolve(strict=True) != root:
        raise PermissionError("授权根目录已变化或包含链接。")
    for part in path.relative_to(root).parts:
        if hidden(part) or part.endswith((" ", ".")):
            raise PermissionError("路径包含受保护或不明确的名称。")
        current /= part
        try:
            info = current.lstat()
        except FileNotFoundError:
            continue
        if is_reparse(info) or (not stat.S_ISDIR(info.st_mode)
                               and (not stat.S_ISREG(info.st_mode) or info.st_nlink > 1)):
            raise PermissionError("工作区不允许链接、重解析点或特殊文件。")
    actual = path.resolve()
    if not actual.is_relative_to(root):
        raise PermissionError("实际路径不在授权工作区内。")
    relative = actual.relative_to(root)
    anchor = actual.parents[len(relative.parts) - 1] if relative.parts else actual
    if not anchor.samefile(root):
        raise PermissionError("实际路径不在授权工作区内。")
    if any(hidden(part) for part in relative.parts):
        raise PermissionError("实际路径位于受保护的位置。")
    return actual


@dataclass(frozen=True)
class Grant:
    mode: PermissionMode = "restricted"
    root: Path | None = None
    token: str = field(default="", repr=False)
    revoked: Event = field(default_factory=Event, repr=False, compare=False)


@dataclass(frozen=True)
class Permission:
    requested: PermissionMode = "restricted"
    grant: Grant = field(default_factory=Grant)
    root: Path | None = None
    closed: Event = field(default_factory=Event, repr=False, compare=False)

    @property
    def cancelled(self) -> bool:
        return self.grant.revoked.is_set() or self.closed.is_set()

    @property
    def mode(self) -> PermissionMode:
        return "restricted" if self.cancelled else self.requested

    def commands_available(self, settings: Settings) -> bool:
        return self.mode == "full-access" or (self.mode == "workspace" and workspace_commands_configured(settings))

    def check(self, tool: str, settings: Settings) -> None:
        if self.cancelled:
            raise PermissionError("本轮权限已撤销或任务已结束。")
        if tool in LOCAL_TOOLS and (self.mode == "restricted" or self.root is None):
            raise PermissionError("当前模式没有本地文件或项目命令权限。")
        if tool == "run_command" and not self.commands_available(settings):
            raise PermissionError("工作区命令需要已配置的 Docker 或 Windows AppContainer 隔离执行环境。")

    def path(self, value: str, *, base: Path | None = None) -> Path:
        if self.cancelled or self.mode == "restricted" or self.root is None:
            raise PermissionError("本轮没有本地路径访问权限。")
        name = normal_path(value)
        if self.requested == "workspace" and (".." in name.parts or (name.anchor and not name.is_absolute())):
            raise PermissionError("工作区路径不允许目录穿越或盘符省略。")
        path = (base or self.root) / name
        resolved = workspace_path(self.root, path) if self.requested == "workspace" else path.resolve()
        if self.cancelled:
            raise PermissionError("本轮权限已撤销。")
        return resolved


class PermissionManager:
    def __init__(self):
        self._grants: dict[str, Grant] = {}
        self._lock = Lock()

    def change(self, settings: Settings, session: str, mode: PermissionMode, workdir: str | None,
               admin_token: str, *, local_web_confirmed: bool = False) -> Grant:
        if not (settings.permission_local_web and local_web_confirmed) and not equal_token(
                settings.permission_admin_token.get_secret_value(), admin_token):
            raise PermissionError("需要有效的服务端管理员授权。")
        root = None
        if LEVEL[mode] > LEVEL[settings.permission_max_mode]:
            raise PermissionError("请求的模式超过服务端允许的最高权限。")
        if mode == "workspace":
            if not workdir:
                raise PermissionError("工作区授权必须指定绝对目录。")
            root = checked_directory(workdir)
            supplied = normal_path(workdir).absolute()
            if ".." in supplied.parts or any(is_reparse(p.lstat()) for p in [supplied, *supplied.parents]):
                raise PermissionError("工作区授权目录不得经由链接或目录穿越。")
            allowed = [p.resolve(strict=True) for p in settings.workspace_roots if p.is_absolute() and p.is_dir()]
            for candidate in allowed:
                try:
                    workspace_path(candidate, root)
                except PermissionError:
                    continue
                break
            else:
                raise PermissionError("目录未列入服务端授权范围或位于受保护的位置。")
        elif workdir is not None:
            raise PermissionError("只有 workspace 授权接受绑定目录。")
        with self._lock:
            if old := self._grants.pop(session, None):
                old.revoked.set()
            grant = Grant(mode, root, token_urlsafe(32) if mode != "restricted" else "")
            if grant.token:
                self._grants[session] = grant
            return grant

    def revoke_all(self) -> None:
        with self._lock:
            for grant in self._grants.values():
                grant.revoked.set()
            self._grants.clear()

    def revoke(self, session: str, token: str | None = None) -> None:
        with self._lock:
            grant = self._grants.get(session)
            if grant and token is not None and not equal_token(grant.token, token):
                raise PermissionError("当前令牌不能撤销这项授权。")
            if grant:
                del self._grants[session]
                grant.revoked.set()

    def start(self, settings: Settings, session: str, mode: PermissionMode, workdir: str | None,
              token: str = "") -> Permission:
        if mode == "restricted":
            if workdir:
                raise PermissionError("restricted 模式不能指定本地工作目录。")
            return Permission()
        with self._lock:
            grant = self._grants.get(session)
            if (grant is None or LEVEL[mode] > LEVEL[grant.mode]
                    or LEVEL[mode] > LEVEL[settings.permission_max_mode]
                    or not equal_token(grant.token, token)):
                raise PermissionError("当前会话没有有效的所请求权限授权。")
        if mode == "workspace":
            if grant.root is None:
                raise PermissionError("需要单独授予绑定目录的 workspace 权限。")
            if workdir:
                supplied = normal_path(workdir)
                if not supplied.is_absolute() or ".." in supplied.parts:
                    raise PermissionError("工作目录必须是授权范围内的绝对路径。")
                if any(is_reparse(p.lstat()) for p in [supplied, *supplied.parents]):
                    raise PermissionError("工作目录不得包含符号链接或重解析点。")
                directory = workspace_path(grant.root, checked_directory(workdir))
            else:
                directory = workspace_path(grant.root, grant.root)
            if not directory.is_dir():
                raise PermissionError("工作目录不存在。")
        else:
            directory = checked_directory(workdir) if workdir else SERVICE_ROOT
        if grant.revoked.is_set():
            raise PermissionError("授权已撤销，请使用当前授权。")
        return Permission(mode, grant, directory)


permissions = PermissionManager()
