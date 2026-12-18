import os
from pathlib import Path
import socket
from tempfile import TemporaryDirectory, TemporaryFile
from types import SimpleNamespace
import unittest

from agentproject.config import Settings


WEB_SMOKE = """\
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

outside = Path(sys.argv[1])
for action in (outside.read_text, lambda: outside.write_text('unexpected')):
    try:
        action()
    except PermissionError:
        pass
    else:
        raise AssertionError('outside file was accessible')
try:
    with socket.create_connection(('127.0.0.1', int(sys.argv[2])), timeout=1):
        raise AssertionError('host loopback was reachable')
except OSError:
    pass
with socket.socket() as probe:
    probe.bind(('127.0.0.1', 0))
    port = probe.getsockname()[1]
server = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'app:app',
                           '--host', '127.0.0.1', '--port', str(port)])
try:
    for _ in range(35):
        try:
            with urlopen(f'http://127.0.0.1:{port}/', timeout=.5) as response:
                assert json.load(response) == {'ready': True}, 'Unexpected response'
            break
        except OSError:
            time.sleep(.15)
    else:
        raise AssertionError('Uvicorn did not respond')
finally:
    if server.poll() is None:
        server.terminate()
    server.wait(timeout=3)
Path('ok.txt').write_text('HTTP 200')
"""


@unittest.skipUnless(os.name == "nt" and os.environ.get("V13_TEST_WINDOWS_PYTHON"),
                     "requires a prepared Windows AppContainer Python runtime")
class WindowsWorkspaceTests(unittest.TestCase):
    def test_startup_http_failure_then_retest_and_host_isolation(self):
        from agentproject.tools.workspace_windows import run_windows_workspace

        runtime = Path(os.environ["V13_TEST_WINDOWS_PYTHON"])
        settings = Settings(_env_file=None, workspace_windows_python=runtime, log_enabled=False)
        with TemporaryDirectory() as folder, socket.socket() as listener:
            temp = Path(folder)
            root = temp / "workspace"
            root.mkdir()
            outside = temp / "host-test.txt"
            outside.write_text("private", encoding="utf-8")
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            (root / "verify.py").write_text(WEB_SMOKE, encoding="utf-8")
            app = "from fastapi import FastAPI\napp = FastAPI()\n@app.get('/')\ndef home():\n    return {'ready': %s}\n"
            permission = SimpleNamespace(root=root, cancelled=False)
            command = SimpleNamespace(program="python",
                                      args=["verify.py", str(outside), str(listener.getsockname()[1])])
            for ready in (False, True):
                (root / "app.py").write_text(app % ready, encoding="utf-8")
                with TemporaryFile() as stdout, TemporaryFile() as stderr:
                    result = run_windows_workspace(settings, permission, command, root, stdout, stderr, 25)
                    stderr.seek(0)
                    errors = stderr.read().decode("utf-8", errors="replace")
                self.assertEqual(result, (0 if ready else 1, ""), errors)
                self.assertEqual((root / "ok.txt").exists(), ready)
                if not ready:
                    self.assertIn("Unexpected response", errors)
            self.assertEqual(outside.read_text(encoding="utf-8"), "private")
