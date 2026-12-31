"""Drive the annotation page in a real headless Chrome, for what only a browser can show:
which keys save, and what fits in the window.

It needs Chrome or Chromium on the machine and no Python package. Chrome reads DevTools
protocol commands on file descriptor 3 and answers on 4, as JSON ended by a NUL byte.
"""

from __future__ import annotations

import json
import os
import select
import shutil
import signal
import socket
import subprocess
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI
from skip_helpers import skip_off_ci

TIMEOUT = 20.0
MAC_CHROME = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

# The protocol's modifier bits.
ALT, CTRL, META, SHIFT = 1, 2, 4, 8

# key: (code, Windows virtual key code, the text it types)
KEYS = {
    "f": ("KeyF", 70, "f"),
    "p": ("KeyP", 80, "p"),
    "Enter": ("Enter", 13, "\r"),
    " ": ("Space", 32, " "),
    "ArrowLeft": ("ArrowLeft", 37, ""),
    "ArrowRight": ("ArrowRight", 39, ""),
}


def chrome_path() -> str:
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        if found := shutil.which(name):
            return found
    if MAC_CHROME.exists():
        return str(MAC_CHROME)
    skip_off_ci("no Chrome or Chromium to drive the page with")


class Page:
    """One tab, 1280 by 800, and the pipe to the Chrome that shows it."""

    def __init__(self, chrome: subprocess.Popen[bytes]) -> None:
        assert chrome.stdin is not None and chrome.stdout is not None
        self._commands = chrome.stdin
        self._replies = chrome.stdout.fileno()
        self._unread = b""
        self._sent = 0
        self._session: str | None = None

    def command(self, method: str, **params: Any) -> dict[str, Any]:
        self._sent += 1
        message: dict[str, Any] = {"id": self._sent, "method": method, "params": params}
        if self._session:
            message["sessionId"] = self._session
        self._commands.write(json.dumps(message).encode("utf-8") + b"\0")
        self._commands.flush()
        while (reply := self._read()).get("id") != self._sent:
            pass  # an event, which nothing here listens for
        assert "error" not in reply, f"{method}: {reply['error']}"
        result: dict[str, Any] = reply["result"]
        return result

    def _read(self) -> dict[str, Any]:
        while b"\0" not in self._unread:
            assert select.select([self._replies], [], [], TIMEOUT)[0], "Chrome stopped answering"
            chunk = os.read(self._replies, 65536)
            assert chunk, "Chrome closed the pipe"
            self._unread += chunk
        message, _, self._unread = self._unread.partition(b"\0")
        reply: dict[str, Any] = json.loads(message)
        return reply

    def open(self, url: str) -> None:
        target = self.command("Target.createTarget", url="about:blank")["targetId"]
        attached = self.command("Target.attachToTarget", targetId=target, flatten=True)
        self._session = attached["sessionId"]
        self.command(
            "Emulation.setDeviceMetricsOverride",
            width=1280,
            height=800,
            deviceScaleFactor=1,
            mobile=False,
        )
        self.command("Page.navigate", url=url)

    def evaluate(self, expression: str) -> Any:
        reply = self.command(
            "Runtime.evaluate", expression=expression, returnByValue=True, awaitPromise=True
        )
        assert "exceptionDetails" not in reply, reply["exceptionDetails"]
        return reply["result"].get("value")

    def wait_for(self, expression: str) -> None:
        deadline = time.monotonic() + TIMEOUT
        while not self.evaluate(expression):
            assert time.monotonic() < deadline, f"the page never reached: {expression}"
            time.sleep(0.02)

    def press(
        self, key: str, modifiers: int = 0, *, repeat: bool = False, release: bool = True
    ) -> None:
        """A keydown and its keyup, as the keyboard sends them; `repeat` marks a held key, and
        `release=False` leaves it down. The page's handlers have run by the time this returns."""
        code, virtual_key, text = KEYS[key]
        event = {
            "key": key,
            "code": code,
            "windowsVirtualKeyCode": virtual_key,
            "modifiers": modifiers,
        }
        # A modified key types nothing. Enter keeps its return all the same, because that is
        # what clicks a focused button: without it a test that a chord presses no button could
        # not fail. Which chords a real keyboard sends with one is not settled here.
        types = not modifiers or key == "Enter"
        typed = {"text": text} if text and types else {}
        self.command(
            "Input.dispatchKeyEvent",
            type="keyDown" if typed else "rawKeyDown",
            autoRepeat=repeat,
            **event,
            **typed,
        )
        if release:
            self.command("Input.dispatchKeyEvent", type="keyUp", **event)

    def centre(self, selector: str) -> tuple[float, float]:
        x, y = self.evaluate(
            f"(r => [r.x + r.width / 2, r.y + r.height / 2])"
            f"(document.querySelector({selector!r}).getBoundingClientRect())"
        )
        return x, y

    def mouse(self, event: str, at: tuple[float, float], *, count: int = 1) -> None:
        x, y = at
        self.command(
            "Input.dispatchMouseEvent", type=event, x=x, y=y, button="left", clickCount=count
        )

    def click(self, selector: str, *, count: int = 1) -> None:
        """A left click on the element; `count=2` is the second click of a double click."""
        at = self.centre(selector)
        self.mouse("mousePressed", at, count=count)
        self.mouse("mouseReleased", at, count=count)


@contextmanager
def served(app: FastAPI) -> Iterator[str]:
    """`app` on a local port, for as long as the block runs."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + TIMEOUT
        while not server.started:
            assert thread.is_alive() and time.monotonic() < deadline, "the app did not start"
            time.sleep(0.01)
        yield f"http://127.0.0.1:{listener.getsockname()[1]}/"
    finally:
        server.should_exit = True
        thread.join(TIMEOUT)
        listener.close()


@contextmanager
def open_page(app: FastAPI, profile: Path) -> Iterator[Page]:
    """The page `app` serves, loaded in a fresh Chrome that keeps its profile in `profile`."""
    chrome = chrome_path()
    with (
        served(app) as url,
        subprocess.Popen(
            [
                "/bin/sh",
                "-c",
                # The shell moves the two pipes to the descriptors Chrome expects.
                'exec "$0" "$@" 3<&0 4>&1 </dev/null >/dev/null',
                chrome,
                "--headless=new",
                "--remote-debugging-pipe",
                f"--user-data-dir={profile}",
                "--no-first-run",
                "--no-default-browser-check",
                "about:blank",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        ) as process,
    ):
        try:
            page = Page(process)
            page.open(url)
            page.wait_for("document.getElementById('progress')?.textContent.includes(' of ')")
            yield page
        finally:
            os.killpg(process.pid, signal.SIGKILL)
