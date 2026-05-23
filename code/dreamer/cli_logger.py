import sys
import time
from typing import TextIO


class CLILogger:
    """Lightweight stdout logger with [+]/[*]/[!]/[-] prefixes.

    Usage:
        log = CLILogger(enabled=True)
        log.info('loading model')
        log.success('loaded in 2.3s')
        log.warn('LLM returned out-of-range cell')

        with log.task('execute scenarios') as task:
            for i, item in enumerate(items):
                ...
                task.progress(i + 1, len(items), msg=f'V={score:+.3f}')

    `task` adds elapsed time tracking and ETA estimation; the closing `[+]`
    is printed on success, `[-]` on exception.
    """

    def __init__(self, enabled: bool = True, stream: TextIO = sys.stdout):
        self.enabled = enabled
        self.stream = stream

    def _emit(self, prefix: str, msg: str) -> None:
        if not self.enabled:
            return
        self.stream.write(f'[{prefix}] {msg}\n')
        self.stream.flush()

    def info(self, msg: str) -> None:
        self._emit('*', msg)

    def success(self, msg: str) -> None:
        self._emit('+', msg)

    def warn(self, msg: str) -> None:
        self._emit('!', msg)

    def error(self, msg: str) -> None:
        self._emit('-', msg)

    def task(self, name: str) -> 'CLITask':
        return CLITask(self, name)


class CLITask:
    def __init__(self, logger: CLILogger, name: str):
        self.logger = logger
        self.name = name
        self.t_start: float | None = None

    def __enter__(self) -> 'CLITask':
        self.t_start = time.perf_counter()
        self.logger.info(f'{self.name} ...')
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        elapsed = time.perf_counter() - (self.t_start or time.perf_counter())
        if exc_type is None:
            self.logger.success(f'{self.name} done ({elapsed:.1f}s)')
        else:
            self.logger.error(f'{self.name} failed ({elapsed:.1f}s): {exc}')

    def progress(self, current: int, total: int, msg: str = '') -> None:
        elapsed = time.perf_counter() - (self.t_start or time.perf_counter())
        rate = current / elapsed if elapsed > 0 else 0.0
        eta = (total - current) / rate if rate > 0 else 0.0
        head = f'{self.name} {current}/{total}  elapsed={elapsed:5.1f}s  eta={eta:5.1f}s'
        if msg:
            head = f'{head}  {msg}'
        self.logger.info(head)
