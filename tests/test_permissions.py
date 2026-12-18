import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
from unittest import TestCase
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from agentproject.config import Settings
from agentproject.main import app
from agentproject.permissions import PermissionManager
from agentproject.runtime.functions import WORKSPACE
from agentproject.tools.development import DevelopmentWorkspace


class PermissionTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "project"
        self.root.mkdir()
        self.outside = self.base / "outside"
        self.outside.mkdir()
        self.secret = self.outside / "note.txt"
        self.secret.write_text("outside", encoding="utf-8")
        self.admin = "isolated-permission-admin"
        self.settings = Settings(_env_file=None, permission_max_mode="full-access",
                                 permission_admin_token=self.admin, workspace_roots=[self.root],
                                 database_path=self.base / "agent.sqlite3", log_enabled=True, log_dir=self.base / "logs")
        self.manager = PermissionManager()

    def start(self, mode):
        grant = self.manager.change(self.settings, "session", mode,
                                    str(self.root) if mode == "workspace" else None, self.admin)
        return self.manager.start(self.settings, "session", mode, str(self.root), grant.token)

    def test_restricted_default_and_service_cap(self):
        cfg = Settings(_env_file=None)
        self.assertEqual(cfg.permission_max_mode, "restricted")
        with self.assertRaises(PermissionError):
            self.manager.start(cfg, "session", "workspace", str(self.root))
        with self.assertRaises(PermissionError):
            self.manager.change(self.settings, "session", "full-access", None, "bad")
        with self.assertRaises(PermissionError):
            self.manager.change(self.settings.model_copy(update={"permission_max_mode": "workspace"}),
                                "session", "full-access", None, self.admin)

    def test_model_switch_uses_same_grant_and_file_scope(self):
        (self.root / "note.txt").write_text("workspace", encoding="utf-8")
        local = self.start("workspace")
        remote = self.settings.model_copy(update={"provider": "deepseek-flash", "base_url": "https://model.example/v1"})
        with self.assertRaises(PermissionError):
            self.manager.start(remote, "session", "workspace", None)
        switched = self.manager.start(remote, "session", "workspace", None, local.grant.token)
        workspace = DevelopmentWorkspace(switched)
        self.assertEqual(workspace.run("read_file", WORKSPACE["read_file"](path="note.txt"), remote, 5)["stdout"],
                         "workspace")
        with self.assertRaises(PermissionError):
            switched.path(str(self.secret.resolve()))

    def test_workspace_absolute_paths_traversal_and_external_sibling(self):
        p = self.start("workspace")
        root = self.root.resolve()
        self.assertEqual(p.path(str(root / "new.txt")), root / "new.txt")
        self.assertEqual(p.path("nested\\new.txt"), root / "nested" / "new.txt")
        for path in (str(self.secret.resolve()), "../outside/note.txt", "nested/../new.txt",
                     ".env", "C:note.txt", "\\root.txt", "doc.txt:stream"):
            with self.subTest(path=path), self.assertRaises(PermissionError):
                p.path(path)
        with self.assertRaises(PermissionError):
            self.manager.change(self.settings, "session", "workspace", str(self.outside), self.admin)
        with self.assertRaises(PermissionError):
            self.manager.start(self.settings, "session", "workspace", str(self.outside),
                               p.grant.token)

    def test_scoped_search_miss_suggests_related_paths_without_reading_other_files(self):
        files = ("src/main.py", "src/settings_helpers.py", "config/user_settings.toml",
                 "user/settings/defaults.py", "src/unrelated.py", ".hidden/user_settings.py")
        for name in files:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("existing line\n", encoding="utf-8")
        workspace = DevelopmentWorkspace(self.start("workspace"))
        search = WORKSPACE["search_text"](path="src/main.py", query="userSettings", extension=".py")
        with patch("agentproject.tools.development.read", return_value="existing line\n") as reader:
            result = workspace.run("search_text", search, self.settings, 5)
            reader.assert_called_once_with(workspace.root / "src/main.py")
        self.assertFalse(result["has_data"])
        self.assertIsNone(result["next_offset"])
        self.assertEqual(result["stdout"].splitlines()[2:],
                         ["config/user_settings.toml", "src/settings_helpers.py", "user/settings/defaults.py"])
        hit = workspace.run("search_text", search.model_copy(update={"query": "existing"}), self.settings, 5)
        self.assertTrue(hit["has_data"])
        self.assertEqual(hit["stdout"], "src/main.py:1: existing line")

    def test_symlink_or_junction_and_hard_link(self):
        p = self.start("workspace")
        link = self.root / "linked"
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(self.outside.resolve()), str(link.resolve()))
        else:
            link.symlink_to(self.outside.resolve(), target_is_directory=True)
        os.link(self.secret, self.root / "alias.txt")
        for item in ("linked/note.txt", "alias.txt"):
            with self.assertRaises(PermissionError):
                p.path(item)
        with self.assertRaises(PermissionError):
            self.manager.change(self.settings, "nested", "workspace", str(link), self.admin)
        self.assertEqual(self.start("full-access").path("linked/note.txt"), self.secret.resolve())

    def test_full_access_can_read_and_edit_outside_working_directory(self):
        ws = DevelopmentWorkspace(self.start("full-access"))
        args = WORKSPACE["read_file"](path=str(self.secret))
        self.assertEqual(ws.run("read_file", args, self.settings, 5)["stdout"], "outside")
        edit = WORKSPACE["apply_patch"](path=str(self.secret), old="outside", new="updated")
        self.assertEqual(ws.run("apply_patch", edit, self.settings, 5)["changes"][0]["operation"], "modified")
        self.assertEqual(self.secret.read_text(encoding="utf-8"), "updated")
        self.assertEqual(len(ws.verified_changes()), 1)

    def test_workspace_file_writer_rejects_external_targets(self):
        ws = DevelopmentWorkspace(self.start("workspace"))
        new_file = self.root.resolve() / "notes" / "new.txt"
        write = WORKSPACE["write_file"](path=str(new_file), content="allowed")
        self.assertEqual(ws.run("write_file", write, self.settings, 5)["path"], "notes/new.txt")
        self.assertEqual(new_file.read_text(encoding="utf-8"), "allowed")
        attempted = WORKSPACE["write_file"](path=str(self.outside.resolve() / "new.txt"), content="denied")
        with self.assertRaises(PermissionError):
            ws.run("write_file", attempted, self.settings, 5)
        self.assertFalse((self.outside / "new.txt").exists())

    def test_rotating_grant_revokes_active_lease_and_old_token(self):
        active = self.start("full-access")
        with self.assertRaises(PermissionError):
            self.manager.start(self.settings, "another-session", "full-access", None, active.grant.token)
        limited = self.start("workspace")
        self.assertEqual(active.mode, "restricted")
        self.assertEqual(limited.mode, "workspace")
        with self.assertRaises(PermissionError):
            active.path(str(self.secret))
        with self.assertRaises(PermissionError):
            self.manager.start(self.settings, "session", "workspace", None, active.grant.token)
        self.manager.revoke("session")
        self.assertTrue(limited.cancelled)

    def test_workspace_never_falls_back_to_host_commands(self):
        ws = DevelopmentWorkspace(self.start("workspace"))
        self.addCleanup(ws.outputs.close)
        args = WORKSPACE["run_command"](program="python", args=["-c", "print(1)"])
        with self.assertRaisesRegex(PermissionError, "Docker"):
            ws.run("run_command", args, self.settings, 5)
        settings = self.settings.model_copy(update={"workspace_docker_executable": Path(sys.executable),
                                                     "workspace_container_image": "sha256:" + "0" * 64})
        with (patch("agentproject.tools.workspace_container.run_process", side_effect=[(0, ""), (0, "")]) as process,
              patch("agentproject.tools.workspace_container.subprocess.run",
                    return_value=subprocess.CompletedProcess([], 0, b"", b"")) as cleanup):
            self.assertEqual(ws.run("run_command", args, settings, 5)["status"], "ok")
        create, start = [call.args[0] for call in process.call_args_list]
        self.assertIn("bind-recursive=disabled", " ".join(create))
        self.assertEqual(create[create.index("--network") + 1], "none")
        self.assertEqual(create[create.index("--pull") + 1], "never")
        self.assertIn("--read-only", create)
        self.assertIn("/workspace", create)
        self.assertEqual(start[-3:-1], ["start", "--attach"])
        self.assertEqual(cleanup.call_args.args[0][-3:-1], ["rm", "--force"])

    def test_revocation_terminates_real_command_and_child(self):
        permission = self.start("full-access")
        ws = DevelopmentWorkspace(permission)
        self.addCleanup(ws.outputs.close)
        ready = self.root / "ready.txt"
        escaped = self.root / "escaped.txt"
        child = ("import time; from pathlib import Path; "
                 "time.sleep(2); Path('escaped.txt').write_text('still running')")
        source = ("import subprocess, sys, time; from pathlib import Path; "
                  f"subprocess.Popen([sys.executable, '-c', {child!r}]); "
                  "Path('ready.txt').write_text('ready'); time.sleep(20)")
        args = WORKSPACE["run_command"](program="python", args=["-c", source])
        result = []
        runner = Thread(target=lambda: result.append(ws.run("run_command", args, self.settings, 15)))
        runner.start()
        try:
            deadline = monotonic() + 8
            while not ready.exists() and monotonic() < deadline:
                sleep(0.05)
            self.assertTrue(ready.exists(), "Process did not start")
        finally:
            self.manager.revoke("session")
            runner.join(5)
        self.assertFalse(runner.is_alive())
        self.assertEqual(result[0]["failure_kind"], "revoked")
        sleep(2.1)
        self.assertFalse(escaped.exists(), "Grandchild survived revocation")

    def test_api_requires_grant_and_session_token_and_supports_downgrade(self):
        model = AsyncMock(return_value='{"answer":"ok"}')
        with (patch("agentproject.main.get_settings", return_value=self.settings),
              patch("agentproject.runtime.agent_loop.complete", model), TestClient(app) as client):
            new = client.post("/api/chat", json={"message": "hello"}).json()
            sid = new["conversation_id"]
            self.assertEqual(new["permission"], {"requested": "restricted", "effective": "restricted"})
            route = f"/api/conversations/{sid}/permission"
            admin = {"X-Agent-Permission-Admin": self.admin}
            self.assertEqual(client.put(route, json={"mode": "full-access"}).status_code, 403)
            grant = client.put(route, headers=admin, json={"mode": "full-access"}).json()
            token = {"X-Agent-Permission-Token": grant["permission_token"]}
            elevated = {"conversation_id": sid, "message": "hello", "permission_mode": "full-access"}
            self.assertEqual(client.post("/api/chat", json=elevated).status_code, 403)
            self.assertEqual(client.post("/api/chat", headers=token, json={
                "message": "hello", "permission_mode": "full-access"}).status_code, 403)
            done = client.post("/api/chat", headers=token, json=elevated).json()
            self.assertEqual(done["permission"]["effective"], "full-access")
            with client.stream("POST", "/api/chat/stream", headers=token, json=elevated) as stream:
                events = [json.loads(line.removeprefix("data: ")) for line in stream.iter_lines()
                          if line.startswith("data: ")]
            self.assertEqual(events[0]["permission"]["effective"], "full-access")
            self.assertEqual(events[-1]["permission"]["effective"], "full-access")
            switch = client.put(route, headers=admin, json={"mode": "restricted"}).json()
            self.assertEqual(switch["effective"], "restricted")
            self.assertEqual(client.post("/api/chat", headers=token, json=elevated).status_code, 403)
        log = next(self.settings.log_dir.glob("*.log")).read_text(encoding="utf-8")
        self.assertIn("permission.grant", log)
        self.assertIn("permission.task", log)
        self.assertNotIn(self.admin, log)
        self.assertNotIn(grant["permission_token"], log)

    def test_model_cannot_invoke_unregistered_file_tool_and_denial_is_audited(self):
        model = AsyncMock(side_effect=[
            json.dumps({"tool": "read_file", "arguments": {"path": str(self.secret)}}),
            '{"answer":"I will try a different read."}',
            '{"tool":"finish_task","arguments":{"answer":"No file access.","status":"failed"}}',
        ])
        with (patch("agentproject.main.get_settings", return_value=self.settings),
              patch("agentproject.runtime.agent_loop.complete", model), TestClient(app) as client):
            data = client.post("/api/chat", json={"message": "read my file"}).json()
        row = data["tool_runs"][0]
        self.assertEqual(row["failure_kind"], "permission")
        entries = [json.loads(line) for file in self.settings.log_dir.glob("*.log")
                   for line in file.read_text(encoding="utf-8").splitlines()]
        denied = next(row for row in entries if row["event"] == "permission.tool")
        self.assertEqual(denied["permission_mode"], "restricted")
        self.assertEqual(denied["reason"], "permission")
        self.assertEqual(denied["target"]["path"], str(self.secret))

    def test_web_can_authorize_before_first_message_and_revoke_with_grant_token(self):
        mock = AsyncMock(return_value='{"answer":"ok"}')
        with (patch("agentproject.main.get_settings", return_value=self.settings),
              patch("agentproject.runtime.agent_loop.complete", mock), TestClient(app) as client):
            self.assertEqual(client.get("/api/models").json()["permission"]["modes"],
                             ["restricted", "workspace", "full-access"])
            route = "/api/conversations/permission"
            workspace = {"mode": "workspace", "workdir": str(self.root)}
            self.assertEqual(client.post(route, json=workspace).status_code, 403)
            self.assertEqual(client.get("/api/conversations").json(), [])
            response = client.post(route, headers={"X-Agent-Permission-Admin": self.admin}, json=workspace)
            self.assertEqual(response.status_code, 201)
            self.assertEqual(response.headers["cache-control"], "no-store")
            grant = response.json()
            sid = grant["conversation_id"]
            headers = {"X-Agent-Permission-Token": grant["permission_token"]}
            body = {"conversation_id": sid, "permission_mode": "workspace", "message": "First task"}
            self.assertEqual(client.post("/api/chat", headers=headers, json=body).json()["permission"]["effective"],
                             "workspace")
            prompt = mock.await_args.args[0][0]["content"]
            self.assertIn("生效权限：workspace", prompt)
            self.assertIn("项目命令不可用", prompt)
            self.assertEqual(client.get("/api/conversations").json()[0]["title"], "First task")
            revoke = f"/api/conversations/{sid}/permission"
            self.assertEqual(client.delete(revoke, headers={"X-Agent-Permission-Token": "wrong"}).status_code, 403)
            self.assertEqual(client.delete(revoke, headers=headers).json()["effective"], "restricted")
            self.assertEqual(client.post("/api/chat", headers=headers, json=body).status_code, 403)

    def test_local_confirmation_requires_same_origin_and_loopback(self):
        settings = self.settings.model_copy(update={"permission_local_web": True})
        origin = "http://127.0.0.1:8013"
        headers = {"Sec-Fetch-Site": "same-origin", "Origin": origin,
                   "X-Agent-Permission-Local": "confirm"}
        body = {"mode": "full-access"}
        endpoint = "/api/conversations/permission"
        with (patch("agentproject.main.get_settings", return_value=settings),
              TestClient(app, base_url=origin, client=("127.0.0.1", 5000)) as client):
            plain = client.get("/api/models")
            self.assertTrue(plain.json()["permission"]["local_confirmation_unavailable"])
            self.assertEqual(plain.headers["cache-control"], "no-store")
            verified = client.get("/api/models", headers=headers)
            self.assertTrue(verified.json()["permission"]["local_confirmation"])
            self.assertEqual(verified.headers["cache-control"], "no-store")
            page = client.get("/")
            self.assertEqual(page.headers["cache-control"], "no-store")
            build = client.get("/api/build").json()["build"]
            self.assertIn(f"/assets/studio.js?v={build}", page.text)
            for invalid in ({}, {**headers, "Origin": "https://example.org"},
                            {**headers, "Sec-Fetch-Site": "cross-site"},
                            {**headers, "X-Forwarded-Host": "example.org"}):
                self.assertEqual(client.post(endpoint, headers=invalid, json=body).status_code, 403)
            self.assertEqual(client.post(endpoint, headers=headers, json=body).json()["effective"], "full-access")
        with (patch("agentproject.main.get_settings", return_value=settings),
              TestClient(app, base_url=origin, client=("192.0.2.10", 5000)) as remote):
            self.assertEqual(remote.post(endpoint, headers=headers, json=body).status_code, 403)
