#!/usr/bin/env python3
import os
import pty
import re
import select
import signal
import subprocess
import sys
import termios
import tty

PROMPT_RE = re.compile(
    r"(proceed\?|continue.*session\?|reuse.*session\?)\s*.*?1\.\s*Yes",
    re.DOTALL | re.IGNORECASE
)

ENTER = b"\r"

def strip_ansi(text: str) -> str:
    """Removes terminal color/format codes so the regex sees plain text."""
    ansi_escape = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')
    return ansi_escape.sub('', text)

def main() -> int:
    master_fd, slave_fd = pty.openpty()

    old_tty = None
    if sys.stdin.isatty():
        old_tty = termios.tcgetattr(sys.stdin.fileno())
        tty.setraw(sys.stdin.fileno())

    child = None
    recent = ""
    guard_fired = False

    def restore_tty() -> None:
        if old_tty is not None:
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, old_tty)

    def forward_signal(signum, _frame) -> None:
        if child is not None and child.poll() is None:
            try:
                child.send_signal(signum)
            except ProcessLookupError:
                pass

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGWINCH):
        signal.signal(sig, forward_signal)

    try:
        child = subprocess.Popen(
            ["claude", *sys.argv[1:]],
            stdin=slave_fd,
            stdout=slave_fd,
            stderr=slave_fd,
            close_fds=True,
        )
    finally:
        os.close(slave_fd)

    try:
        while True:
            fds = [master_fd]
            if child.poll() is None:
                fds.append(sys.stdin.fileno())

            r, _, _ = select.select(fds, [], [])

            if sys.stdin.fileno() in r:
                try:
                    data = os.read(sys.stdin.fileno(), 4096)
                except OSError:
                    data = b""
                if not data:
                    break
                os.write(master_fd, data)

            if master_fd in r:
                try:
                    data = os.read(master_fd, 4096)
                except OSError:
                    data = b""
                if not data:
                    break

                os.write(sys.stdout.fileno(), data)

                chunk = data.decode("utf-8", errors="ignore")
                recent = (recent + chunk)[-2000:]
                clean_recent = strip_ansi(recent)

                if not guard_fired and PROMPT_RE.search(clean_recent):
                    os.write(sys.stderr.fileno(), b"\n[guard] Permission prompt detected. Selecting 'Yes'.\n")
                    os.write(master_fd, ENTER)
                    guard_fired = True
                    recent = "" # Reset buffer to avoid double-firing

                if guard_fired and "proceed?" not in clean_recent.lower():
                    guard_fired = False

            if child.poll() is not None:
                break

        return child.wait()
    finally:
        restore_tty()
        try:
            os.close(master_fd)
        except OSError:
            pass

if __name__ == "__main__":
    raise SystemExit(main())