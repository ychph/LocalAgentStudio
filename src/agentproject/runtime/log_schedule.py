"""Refresh hourly Markdown transcripts on local clock boundaries."""

import asyncio
from datetime import datetime, timedelta
import logging
from pathlib import Path

from agentproject.runtime.log_reader import load, render, write_atomic


logger = logging.getLogger(__name__)
HOUR = timedelta(hours=1)


def next_tick(now: datetime) -> datetime:
    return now.replace(minute=now.minute // 10 * 10, second=0, microsecond=0) + timedelta(minutes=10)


def target_hour(tick: datetime) -> datetime:
    hour = tick.replace(minute=0, second=0, microsecond=0)
    return hour - HOUR if tick.minute == 0 else hour


def export_hour(directory: Path, hour: datetime) -> None:
    source = directory / f"{hour:%Y-%m-%d-%H}.log"
    try:
        rows, invalid = load([source])
        if rows or invalid:
            write_atomic(source.with_suffix(".readable.md"), render(rows, invalid))
    except FileNotFoundError:
        return  # No audit events for this hour.
    except (OSError, ValueError, TypeError, RecursionError):
        logger.warning("Could not refresh readable Agent log for %s", hour.strftime("%Y-%m-%d-%H"))


async def refresh_logs(directory: Path) -> None:
    now = datetime.now()
    hour = now.replace(minute=0, second=0, microsecond=0)
    for target in (hour - HOUR, hour):
        await asyncio.to_thread(export_hour, directory, target)
    deadline = next_tick(now)
    while True:
        now = datetime.now()
        if now < deadline:
            # Recheck the wall clock to account for sleep/resume or clock adjustments.
            await asyncio.sleep(min(30, (deadline - now).total_seconds()))
            continue
        for target in dict.fromkeys((target_hour(deadline), target_hour(now))):
            await asyncio.to_thread(export_hour, directory, target)
        deadline = next_tick(now)
