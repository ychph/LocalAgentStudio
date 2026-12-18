"""Charge every outbound inference attempt before transmission."""

from contextvars import ContextVar
from urllib.parse import urlsplit

from agentproject.runtime.context_window import count
from agentproject.storage.db import connect

active = ContextVar("job_budget", default=None)


class Exhausted(Exception):
    pass


def remote(s):
    return s.provider != "lm_studio" or urlsplit(s.base_url).hostname not in {
        "localhost",
        "127.0.0.1",
        "::1",
    }


def reserve(payload, s):
    job = active.get()
    if job is None:
        return
    path, key, req = job
    tokens = count(payload) + payload["max_tokens"]
    cloud = int(remote(s))
    with connect(path) as db:
        if not db.execute(
            """UPDATE plans SET calls=calls+1, cloud=cloud+?, tokens=tokens+?
            WHERE id=? AND calls<? AND cloud+?<=? AND tokens+?<=?
            AND EXISTS(SELECT 1 FROM jobs WHERE id=? AND status='running')""",
            (
                cloud,
                tokens,
                key,
                req.max_calls,
                cloud,
                req.max_cloud_calls,
                tokens,
                req.token_budget,
                key,
            ),
        ).rowcount:
            raise Exhausted
