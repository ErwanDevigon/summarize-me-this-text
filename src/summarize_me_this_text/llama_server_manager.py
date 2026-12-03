"""llama-server discovery, health wait, optional start/stop."""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import time
from pathlib import Path

import requests

DEFAULT_PORTS = (8000, 8080)
DEFAULT_MODEL = Path("~/llama.cpp/models/LLMs/Gemma/gemma4-12b-Q4_K_M.gguf").expanduser()
DEFAULT_BINARY = Path("~/llama.cpp/build/bin/llama-server").expanduser()
HEALTH_PATHS = ("/health", "/v1/models")


class LlamaServerError(RuntimeError):
    """Server missing, refused to start, or never became healthy."""


def base_url_for_port(port: int) -> str:
    return f"http://127.0.0.1:{port}/v1"


def is_port_open(port: int, host: str = "127.0.0.1", timeout: float = 0.5) -> bool:
    """True if something accepts TCP connections on host:port."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def is_healthy(port: int, timeout: float = 2.0) -> bool:
    for path in HEALTH_PATHS:
        try:
            r = requests.get(f"http://127.0.0.1:{port}{path}", timeout=timeout)
            if r.status_code == 200:
                return True
        except requests.RequestException:
            continue
    return False


def find_healthy_port(ports: tuple[int, ...] = DEFAULT_PORTS) -> int | None:
    for port in ports:
        if is_healthy(port):
            return port
    return None


def find_occupied_port(ports: tuple[int, ...] = DEFAULT_PORTS) -> int | None:
    """First port that is listening (healthy or still loading)."""
    for port in ports:
        if is_port_open(port):
            return port
    return None


class LlamaServerManager:
    """
    Prefer an already-running llama-server (8000 then 8080).
    If a port is open but not healthy yet, wait — never start a second copy.
    Only start a new process if no candidate port is occupied.
    Never stop a server we did not start.
    """

    def __init__(
        self,
        port: int | None = None,
        ports: tuple[int, ...] | None = None,
        start_port: int = 8000,
        model_path: Path | None = None,
        binary_path: Path | None = None,
        startup_timeout: float = 180.0,
    ) -> None:
        if ports is not None:
            self.ports = ports
        elif port is not None:
            self.ports = (port,)
        else:
            self.ports = DEFAULT_PORTS
        self.start_port = port if port is not None else start_port
        self.model_path = model_path or DEFAULT_MODEL
        self.binary_path = binary_path or DEFAULT_BINARY
        self.startup_timeout = startup_timeout
        self.port: int | None = None
        self.server_process: subprocess.Popen[str] | None = None
        self.was_already_running = False
        self._log_path = Path("/tmp/summarize-me-this-text-llama-server.log")

    @property
    def base_url(self) -> str:
        if self.port is None:
            raise LlamaServerError("Server session not opened — call start() first")
        return base_url_for_port(self.port)

    def is_running(self) -> bool:
        return find_healthy_port(self.ports) is not None

    def start(self) -> bool:
        existing = find_healthy_port(self.ports)
        if existing is not None:
            self.port = existing
            self.was_already_running = True
            print(f"✅ llama-server already healthy on port {existing}")
            return True

        occupied = find_occupied_port(self.ports)
        if occupied is not None:
            print(
                f"⏳ llama-server already listening on port {occupied} "
                "(not healthy yet) — waiting instead of starting another"
            )
            try:
                self._wait_until_healthy(occupied, owned=False)
            except LlamaServerError as e:
                print(f"❌ {e}")
                return False
            self.port = occupied
            self.was_already_running = True
            return True

        try:
            self._start_new()
            self.port = self.start_port
            self.was_already_running = False
            return True
        except LlamaServerError as e:
            fallback = find_healthy_port(self.ports) or find_occupied_port(self.ports)
            if fallback is None:
                print(f"❌ {e}")
                return False
            print(f"⚠️  Local start failed; reusing server on port {fallback} instead")
            try:
                if not is_healthy(fallback):
                    self._wait_until_healthy(fallback, owned=False)
            except LlamaServerError as wait_err:
                print(f"❌ {wait_err}")
                return False
            self.port = fallback
            self.was_already_running = True
            if self.server_process is not None:
                try:
                    self.server_process.kill()
                except OSError:
                    pass
                self.server_process = None
            return True

    def stop_if_needed(self) -> None:
        if self.was_already_running or self.server_process is None:
            return
        print("\n🛑 Stopping llama-server...")
        try:
            os.kill(self.server_process.pid, signal.SIGTERM)
            try:
                self.server_process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.kill(self.server_process.pid, signal.SIGKILL)
            print("✅ Server stopped.")
        except ProcessLookupError:
            print("✅ Server already gone.")
        finally:
            self.server_process = None

    def _start_new(self) -> None:
        if not self.binary_path.is_file():
            raise LlamaServerError(f"llama-server binary not found: {self.binary_path}")
        if not self.model_path.is_file():
            raise LlamaServerError(f"Model not found: {self.model_path}")

        if is_port_open(self.start_port):
            self._wait_until_healthy(self.start_port, owned=False)
            return

        print(f"🚀 Starting llama-server on port {self.start_port}...")
        print(f"   Model : {self.model_path.name}")
        print(f"   Log   : {self._log_path}")

        log_file = self._log_path.open("w", encoding="utf-8")
        try:
            self.server_process = subprocess.Popen(
                [
                    str(self.binary_path),
                    "-m",
                    str(self.model_path),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(self.start_port),
                    "-ngl",
                    "95",
                    "-c",
                    "32768",
                    "--cache-type-k",
                    "q8_0",
                    "--cache-type-v",
                    "q8_0",
                    "-t",
                    "32",
                    "-fa",
                    "on",
                    "-np",
                    "1",
                ],
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
            )
        finally:
            log_file.close()

        self._wait_until_healthy(self.start_port, owned=True)

    def _wait_until_healthy(self, port: int, *, owned: bool) -> None:
        print(f"   Waiting for health on :{port} (timeout {int(self.startup_timeout)}s)...")
        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            if owned and self.server_process is not None and self.server_process.poll() is not None:
                raise LlamaServerError(
                    f"llama-server exited early (code {self.server_process.returncode}).\n"
                    f"{self._read_log_tail()}"
                )
            if is_healthy(port):
                print(f"   ✅ Server ready on port {port}")
                return
            if not owned and not is_port_open(port):
                raise LlamaServerError(
                    f"llama-server on port {port} closed before becoming healthy"
                )
            time.sleep(1.5)

        extra = self._read_log_tail() if owned else ""
        raise LlamaServerError(
            f"llama-server did not become healthy on port {port} "
            f"within {int(self.startup_timeout)}s.\n{extra}"
        )

    def _read_log_tail(self, lines: int = 40) -> str:
        try:
            text = self._log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return "(no server log)"
        chunk = "\n".join(text.splitlines()[-lines:])
        return f"--- last log lines ({self._log_path}) ---\n{chunk}"
