"""Keep an unresolved claim from being sent again after a task restart."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

from agent.core.controller_io import ControlStopped


def _lock(stream: BinaryIO) -> None:
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


class ClaimGuard:
    def __init__(self, data_dir: Path, *, training: bool = False) -> None:
        filename = "training-claim.pending" if training else "coffee-claim.pending"
        self._path = data_dir / "config" / filename

    @contextmanager
    def session(self) -> Iterator[None]:
        """Use an OS file lock so only one runner can reconcile or submit a claim."""
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            stream = self._path.with_suffix(".lock").open("a+b")
        except OSError as exc:
            raise ControlStopped("无法打开任务锁，已停止") from exc
        with stream:
            try:
                stream.seek(0)
                _lock(stream)
            except OSError as exc:
                raise ControlStopped("无法锁定任务数据，可能已有任务在运行") from exc
            yield

    def pending(self) -> bool:
        try:
            self._path.stat()
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise ControlStopped("无法读取领奖记录，已停止") from exc
        return True

    def submit(self) -> None:
        """Acquire the marker atomically before forwarding the click."""
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.touch(exist_ok=False)
        except FileExistsError as exc:
            raise ControlStopped("已有待确认的领奖，未重复提交") from exc
        except OSError as exc:
            raise ControlStopped("无法保存领奖记录，未发送领取操作") from exc

    def clear(self) -> None:
        try:
            self._path.unlink(missing_ok=True)
        except OSError as exc:
            raise ControlStopped("无法关闭领奖记录，已停止") from exc
