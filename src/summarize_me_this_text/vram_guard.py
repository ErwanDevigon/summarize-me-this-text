"""VRAM check / suspend AI GPU consumers / offer restart after follow-up."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import requests

# Processes matching these (cmdline) are treated as AI / heavy GPU users.
_AI_PATTERNS = (
    "pepper-x",
    "pepperx-cleanup-helper",
    "pepperx-uinput-helper",
    "pepperx-",
    "llama-server",
    "ollama",
    "vllm",
    "text-generation-webui",
    "koboldcpp",
    "comfyui",
    "stable-diffusion",
    "whisper",
    "faster-whisper",
    "ctranslate2",
)

# Never propose quitting these (desktop / browsers), even if they use some VRAM.
_SKIP_PATTERNS = (
    "brave",
    "chrome",
    "chromium",
    "firefox",
    "grok-bot",
    "grok bot",
    "gnome-",
    "nautilus",
    "ptyxis",
    "xdg-desktop-portal",
    "lact",
    "Xorg",
    "wayland",
)

PEPPER_APP_ID = "com.obra.PepperX"
PEPPER_BIN = Path.home() / ".local" / "bin" / "pepper-x"
MIN_LIST_MIB = 200  # show AI consumers above this
HEADROOM_MIB = 256  # small cushion above weights + KV estimate
# Accept free VRAM within this many MiB of the estimate (avoids 8 MiB false waits).
VRAM_SLACK_MIB = 512


@dataclass
class GpuApp:
    """One GPU compute process (or a logical group like Pepper-X)."""

    label: str
    kind: str  # pepperx | llama-server | other-ai
    memory_mib: int
    pids: list[int] = field(default_factory=list)
    detail: str = ""
    restartable: bool = True
    cmdline: str = ""


@dataclass
class SuspendedService:
    label: str
    kind: str
    restart_cmd: list[str] | None = None
    # For llama-server we usually do NOT restart the old weak model.
    restartable: bool = True
    # True if we already relaunched it mid-run (e.g. Pepper-X after model load).
    already_restarted: bool = False


def _env_flag(name: str) -> bool | None:
    """True/False if env set, else None (fall back to interactive)."""
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return None
    if raw in {"1", "true", "yes", "y", "oui", "o"}:
        return True
    if raw in {"0", "false", "no", "n", "non"}:
        return False
    return None


def ask_yes_no(prompt: str, *, default: bool = True) -> bool:
    """
    Yes/no prompt. Convention for this project: Enter alone = oui (default True).
    Type n / non to refuse. Always prefer default=True for affirmative questions.
    """
    forced = _env_flag("SUMMARIZERS_AUTO_YES")
    if forced is not None:
        print(f"{prompt} [{'Enter=oui' if forced else 'n'}] (SUMMARIZERS_AUTO_YES)")
        return forced
    if not sys.stdin.isatty():
        return False
    # Enter alone = positive answer when default=True (project-wide rule).
    suffix = " [Enter=oui / n] " if default else " [o / Enter=non] "
    try:
        answer = input(f"{prompt}{suffix}").strip().lower()
    except EOFError:
        print()
        return default
    if not answer:
        return default
    if answer in {"y", "yes", "o", "oui"}:
        return True
    if answer in {"n", "no", "non"}:
        return False
    return default


def gpu_memory_mib() -> tuple[int, int, int] | None:
    """Return (total, used, free) MiB, or None if nvidia-smi unavailable."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return None
    line = out.strip().splitlines()[0] if out.strip() else ""
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 3:
        return None
    try:
        return int(parts[0]), int(parts[1]), int(parts[2])
    except ValueError:
        return None


def estimate_model_vram_mib(model_path: Path, *, ctx: int = 24576) -> int:
    """
    Conservative estimate for loading *model_path* into llama-server.
    Base ≈ GGUF file size; add a KV/context cushion (scales lightly with ctx).
    Override with env SUMMARIZERS_VRAM_MIB.
    """
    env = os.environ.get("SUMMARIZERS_VRAM_MIB", "").strip()
    if env.isdigit():
        return int(env)
    if not model_path.is_file():
        return 10_000  # fail-safe high estimate
    file_mib = max(1, model_path.stat().st_size // (1024 * 1024))
    # Pepper-X holds this MiniCPM Q4 around ~file_size + ~200 MiB at its own ctx.
    # Our llama-server uses -c 32768 + q8_0 K/V: add a ctx-scaled cushion, not +1.5 GiB.
    kv_cushion = 128 + max(0, (ctx // 8192) * 96)  # ctx=32768 → ~512 MiB
    return int(file_mib + kv_cushion + HEADROOM_MIB)


def _cmdline(pid: int) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return ""
    return raw.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()


def _nvidia_compute_apps() -> list[tuple[int, int, str]]:
    """List (pid, used_mib, cmdline)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return []
    rows: list[tuple[int, int, str]] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
            mem = int(float(parts[1]))
        except ValueError:
            continue
        cmd = _cmdline(pid)
        if not cmd:
            continue
        rows.append((pid, mem, cmd))
    return rows


def _is_skipped(cmd: str) -> bool:
    low = cmd.lower()
    return any(s in low for s in _SKIP_PATTERNS)


def _is_ai(cmd: str) -> bool:
    low = cmd.lower()
    return any(p in low for p in _AI_PATTERNS)


def _model_from_llama_cmdline(cmd: str) -> str:
    parts = cmd.split()
    for i, part in enumerate(parts):
        if part in {"-m", "--model"} and i + 1 < len(parts):
            return Path(parts[i + 1]).name
    return ""


def list_ai_vram_apps(*, min_mib: int = MIN_LIST_MIB) -> list[GpuApp]:
    """Group notable AI GPU users (Pepper-X helpers merged)."""
    pepper_pids: list[int] = []
    pepper_mem = 0
    pepper_cmds: list[str] = []
    others: list[GpuApp] = []

    for pid, mem, cmd in _nvidia_compute_apps():
        if mem < min_mib and "pepper" not in cmd.lower():
            continue
        if _is_skipped(cmd):
            continue
        low = cmd.lower()
        if "pepper" in low:
            pepper_pids.append(pid)
            pepper_mem += mem
            pepper_cmds.append(cmd)
            continue
        if not _is_ai(cmd) and mem < 1024:
            continue
        if "llama-server" in low:
            model = _model_from_llama_cmdline(cmd)
            others.append(
                GpuApp(
                    label="llama-server",
                    kind="llama-server",
                    memory_mib=mem,
                    pids=[pid],
                    detail=model or cmd[:80],
                    restartable=False,  # we start the preferred model ourselves
                    cmdline=cmd,
                )
            )
        else:
            name = Path(cmd.split()[0]).name
            others.append(
                GpuApp(
                    label=name,
                    kind="other-ai",
                    memory_mib=mem,
                    pids=[pid],
                    detail=cmd[:100],
                    restartable=True,
                    cmdline=cmd,
                )
            )

    apps = others
    if pepper_pids:
        apps.insert(
            0,
            GpuApp(
                label="Pepper-X",
                kind="pepperx",
                memory_mib=pepper_mem,
                pids=pepper_pids,
                detail="dictation / ASR on GPU",
                restartable=True,
                cmdline="; ".join(pepper_cmds[:2]),
            ),
        )
    apps.sort(key=lambda a: a.memory_mib, reverse=True)
    return apps


def loaded_model_ids(port: int, timeout: float = 2.0) -> list[str]:
    try:
        r = requests.get(f"http://127.0.0.1:{port}/v1/models", timeout=timeout)
        r.raise_for_status()
        data = r.json().get("data") or []
    except (requests.RequestException, ValueError, TypeError):
        return []
    ids: list[str] = []
    for item in data:
        if isinstance(item, dict):
            mid = str(item.get("id") or item.get("name") or "").strip()
            if mid:
                ids.append(mid)
    return ids


def model_is_preferred(
    loaded_ids: list[str],
    *,
    model_path: Path,
    preferred_alias: str = "MiniCPM5-15b",
) -> bool:
    if not loaded_ids:
        return False
    needles = {
        preferred_alias.lower(),
        model_path.stem.lower(),
        "minicpm5",
    }
    for mid in loaded_ids:
        low = mid.lower()
        if any(n in low for n in needles if n):
            return True
    return False


def _pepper_pids() -> list[int]:
    """All Pepper-X related PIDs (main app + helpers), GPU or not."""
    try:
        out = subprocess.check_output(
            ["pgrep", "-f", r"pepper-x|pepperx-"],
            text=True,
            timeout=3,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return []
    pids: list[int] = []
    for line in out.splitlines():
        line = line.strip()
        if line.isdigit():
            pids.append(int(line))
    return pids


def _kill_all_pepper_pids(*, sig: int = signal.SIGTERM) -> None:
    """SIGTERM/SIGKILL every pepper-x / pepperx-* process (incl. uinput-helper)."""
    for pid in _pepper_pids():
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass
        except PermissionError as e:
            print(f"   ⚠️  cannot signal pid {pid}: {e}")


def _stop_pepperx() -> bool:
    print("   🛑 Quitting Pepper-X…")
    try:
        subprocess.run(
            ["gapplication", "action", PEPPER_APP_ID, "quit"],
            check=False,
            timeout=20,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError) as e:
        print(f"   ⚠️  gapplication quit failed: {e}")
    # Helpers (cleanup, uinput, …) often survive gapplication quit and may
    # not appear in nvidia-smi — kill every pepper* process by name.
    time.sleep(1.5)
    _kill_all_pepper_pids()
    # Second pass after a short wait for stubborn helpers.
    time.sleep(0.8)
    remaining = _pepper_pids()
    if remaining:
        print(f"   🛑 Force-stopping leftover Pepper PIDs: {remaining}")
        for pid in remaining:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except PermissionError as e:
                print(f"   ⚠️  cannot signal pid {pid}: {e}")
    return True


def _restart_pepperx() -> None:
    if not PEPPER_BIN.is_file():
        print(f"   ⚠️  Pepper-X binary missing: {PEPPER_BIN}")
        return
    print("   🚀 Restarting Pepper-X…")
    subprocess.Popen(
        [str(PEPPER_BIN)],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _pepper_process_running() -> bool:
    """True if Pepper-X (or helper) is running — including CPU fallback."""
    return bool(_pepper_pids())


def _stop_pids(pids: list[int], label: str) -> None:
    print(f"   🛑 Stopping {label} (pids {pids})…")
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            continue
        except PermissionError as e:
            print(f"   ⚠️  cannot signal pid {pid}: {e}")
    deadline = time.monotonic() + 12
    remaining = set(pids)
    while remaining and time.monotonic() < deadline:
        alive = set()
        for pid in remaining:
            try:
                os.kill(pid, 0)
                alive.add(pid)
            except ProcessLookupError:
                pass
        remaining = alive
        if remaining:
            time.sleep(0.4)
    for pid in remaining:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _wait_for_free_mib(need_free: int, *, timeout: float = 45.0) -> bool:
    """True when free >= need_free - VRAM_SLACK_MIB (or nvidia-smi missing)."""
    threshold = max(0, need_free - VRAM_SLACK_MIB)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        mem = gpu_memory_mib()
        if mem is None:
            return True
        _total, _used, free = mem
        print(f"   … free VRAM {free} MiB (need ≥ {threshold}, estimate {need_free})")
        if free >= threshold:
            return True
        time.sleep(1.0)
    return False


class VramGuard:
    """
    Interactive VRAM gate before starting llama-server.
    Tracks suspended services and offers restart after follow-up Q&A.
    """

    def __init__(self) -> None:
        self.suspended: list[SuspendedService] = []

    def print_status(self, model_path: Path, *, ctx: int = 24576) -> tuple[int, int]:
        """Print VRAM vs estimate. Returns (free_mib, needed_mib); free=-1 if unknown."""
        needed = estimate_model_vram_mib(model_path, ctx=ctx)
        mem = gpu_memory_mib()
        print(f"\n🎮 VRAM check for model {model_path.name}")
        print(f"   Estimated need : ~{needed} MiB (ctx={ctx})")
        if mem is None:
            print("   ⚠️  nvidia-smi unavailable — skipping VRAM gate")
            return -1, needed
        total, used, free = mem
        print(f"   GPU            : {used}/{total} MiB used — {free} MiB free")
        return free, needed

    def ensure_for_start(
        self,
        model_path: Path,
        *,
        ctx: int = 24576,
        preferred_alias: str = "MiniCPM5-15b",
    ) -> bool:
        """
        Advisory VRAM check + optional suspend of AI GPU users.
        Pepper-X is quit automatically (restarted after model load).
        Other AI GPU processes still require confirmation.
        Always returns True afterwards: the real verdict is llama-server's
        start (OOM / allocate errors in its log). Never block solely on estimate.
        """
        free, needed = self.print_status(model_path, ctx=ctx)
        if free < 0:
            print("   → Will try starting llama-server anyway (nvidia-smi missing).")
            return True

        file_mib = (
            max(1, model_path.stat().st_size // (1024 * 1024))
            if model_path.is_file()
            else needed
        )
        if free >= needed - VRAM_SLACK_MIB:
            print("   ✅ Enough free VRAM (estimate)")
            print("   → Starting llama-server to confirm with the real allocator.")
            return True

        apps = list_ai_vram_apps()
        print(
            f"\n⚠️  Estimate says not enough free VRAM "
            f"({free} < ~{needed} MiB, slack {VRAM_SLACK_MIB})"
        )
        print(
            "   (Pepper may still hold the same GGUF — we will try llama-server "
            "anyway and trust its allocator.)"
        )

        pepper_apps = [a for a in apps if a.kind == "pepperx"]
        other_apps = [a for a in apps if a.kind != "pepperx"]

        if apps:
            print("   AI services currently using VRAM:")
            for i, app in enumerate(apps, 1):
                extra = f" — {app.detail}" if app.detail else ""
                tag = " (auto-quit)" if app.kind == "pepperx" else ""
                print(f"   {i}. {app.label}: {app.memory_mib} MiB{extra}{tag}")

        # Pepper-X: always quit without asking — restarted right after model load.
        if pepper_apps:
            print("\n🛑 Quitting Pepper-X to free VRAM (will restart after model load)…")
            _stop_pepperx()
            self.suspended.append(
                SuspendedService(
                    label="Pepper-X",
                    kind="pepperx",
                    restart_cmd=[str(PEPPER_BIN)],
                    restartable=True,
                )
            )

        # Other GPU AI processes: ask — may disrupt the user's work.
        quit_others = False
        if other_apps:
            labels = ", ".join(a.label for a in other_apps)
            quit_others = ask_yes_no(
                f"\nAlso quit these other GPU services temporarily ({labels})?",
                default=True,
            )
            if quit_others:
                for app in other_apps:
                    if app.kind == "llama-server":
                        _stop_pids(app.pids, app.label)
                        self.suspended.append(
                            SuspendedService(
                                label=f"llama-server ({app.detail})",
                                kind="llama-server",
                                restartable=False,
                            )
                        )
                    else:
                        _stop_pids(app.pids, app.label)
                        cmd = app.cmdline.split() if app.cmdline else None
                        self.suspended.append(
                            SuspendedService(
                                label=app.label,
                                kind=app.kind,
                                restart_cmd=cmd,
                                restartable=bool(cmd),
                            )
                        )
            else:
                print(
                    "   Keeping non-Pepper GPU users — still trying llama-server; "
                    "it will refuse clearly if VRAM is insufficient."
                )
        elif not pepper_apps:
            print("   No obvious AI GPU processes to free — trying llama-server anyway.")

        if pepper_apps or quit_others:
            if _wait_for_free_mib(needed):
                print("   ✅ VRAM freed (estimate)")
            else:
                mem = gpu_memory_mib()
                free_now = mem[2] if mem else 0
                print(
                    f"   ⚠️  Free now {free_now} MiB (estimate ~{needed}, "
                    f"weights {file_mib}) — trying llama-server anyway."
                )

        print("   → Starting llama-server (real VRAM check = server log / health).")
        return True

    def accept_existing_server(
        self,
        port: int,
        *,
        model_path: Path,
        preferred_alias: str = "MiniCPM5-15b",
    ) -> bool:
        """
        True → reuse healthy server on *port*.
        False → caller should stop/replace it (wrong / weak model).
        """
        ids = loaded_model_ids(port)
        label = ", ".join(ids) if ids else "(unknown)"
        print(f"   Loaded model(s) on :{port}: {label}")
        if model_is_preferred(
            ids, model_path=model_path, preferred_alias=preferred_alias
        ):
            print(f"   ✅ Matches preferred model ({preferred_alias})")
            return True

        print(
            f"\n⚠️  Running llama-server does not look like {preferred_alias}."
        )
        print("   A weaker / other model may give poor summaries.")
        if ask_yes_no(
            f"Stop it and start {model_path.name} instead?",
            default=True,
        ):
            return False
        # Enter = oui here too: keep the already-loaded model.
        if ask_yes_no("Use the currently loaded model anyway?", default=True):
            return True
        return False

    def stop_llama_on_ports(self, ports: tuple[int, ...]) -> None:
        """SIGTERM any llama-server compute apps (and listeners via pids)."""
        for app in list_ai_vram_apps(min_mib=0):
            if app.kind == "llama-server":
                _stop_pids(app.pids, app.label)
                self.suspended.append(
                    SuspendedService(
                        label=f"llama-server ({app.detail})",
                        kind="llama-server",
                        restartable=False,
                    )
                )
        # Also kill by process name if not yet in nvidia list (CPU-only moment).
        try:
            out = subprocess.check_output(
                ["pgrep", "-f", "llama-server"], text=True, timeout=3
            )
        except (FileNotFoundError, subprocess.SubprocessError, OSError):
            out = ""
        for line in out.splitlines():
            line = line.strip()
            if not line.isdigit():
                continue
            pid = int(line)
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        # Wait briefly for ports to free
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            busy = False
            for port in ports:
                try:
                    requests.get(
                        f"http://127.0.0.1:{port}/health", timeout=0.3
                    )
                    busy = True
                except requests.RequestException:
                    pass
            if not busy:
                break
            time.sleep(0.5)

    def offer_restart(self) -> None:
        """After summaries + follow-up Q&A: restart only still-pending suspended apps."""
        pending = self._pending_restarts()
        if not pending:
            skipped = [s.label for s in self.suspended if not s.restartable]
            early = [
                s.label
                for s in self.suspended
                if s.restartable and s.already_restarted
            ]
            if early:
                print(
                    "\nℹ️  Already restarted earlier (not launching again): "
                    + ", ".join(early)
                )
            if skipped:
                print(
                    "ℹ️  Suspended llama-server instance(s) were not restarted "
                    "(preferred model is managed by this tool)."
                )
            self.suspended.clear()
            return

        print("\n🔄 Still stopped (not restarted yet):")
        for s in pending:
            print(f"   • {s.label}")

        forced = _env_flag("SUMMARIZERS_AUTO_RESTART")
        if forced is not None:
            print(
                f"Restart them now? [{'Enter=oui' if forced else 'n'}] "
                "(SUMMARIZERS_AUTO_RESTART)"
            )
            do_restart = forced
        else:
            do_restart = ask_yes_no("Restart them now?", default=True)
        if not do_restart:
            print("   OK — leave them stopped.")
            return

        for s in pending:
            if s.kind == "pepperx":
                if _pepper_process_running():
                    print(f"   ℹ️  {s.label} already running — skip")
                    s.already_restarted = True
                    continue
                _restart_pepperx()
                s.already_restarted = True
            elif s.restart_cmd:
                print(f"   🚀 Restarting {s.label}…")
                try:
                    subprocess.Popen(
                        s.restart_cmd,
                        start_new_session=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    s.already_restarted = True
                except OSError as e:
                    print(f"   ⚠️  Failed to restart {s.label}: {e}")
        self.suspended.clear()
        print("   ✅ Restart requested")

    def restart_pepper_after_load(self) -> None:
        """
        Relaunch Pepper-X right after llama-server loaded successfully.

        Stopping Pepper freed VRAM for the model; once the model is in, Pepper
        can come back (often CPU-fallback) so dictation stays usable during
        the run. Marked already_restarted so offer_restart will not duplicate it.
        """
        for s in self.suspended:
            if s.kind != "pepperx" or not s.restartable or s.already_restarted:
                continue
            if _pepper_process_running():
                print(
                    "\nℹ️  Pepper-X already running after model load — "
                    "not launching a second copy."
                )
                s.already_restarted = True
                continue
            print(
                "\n🔄 Restarting Pepper-X now (VRAM freed for the model; "
                "Pepper may use CPU until this run ends)…"
            )
            _restart_pepperx()
            s.already_restarted = True

    def _pending_restarts(self) -> list[SuspendedService]:
        """Suspended restartable services not already relaunched / not running."""
        running_apps = list_ai_vram_apps(min_mib=0)
        running_kinds = {a.kind for a in running_apps}
        running_labels = {a.label.lower() for a in running_apps}
        pending: list[SuspendedService] = []
        for s in self.suspended:
            if not s.restartable or s.already_restarted:
                continue
            if s.kind == "pepperx":
                if _pepper_process_running() or "pepperx" in running_kinds:
                    print(
                        f"   ℹ️  {s.label} already running — "
                        "removed from end-of-run restart list."
                    )
                    s.already_restarted = True
                    continue
            elif s.label.lower() in running_labels or s.kind in running_kinds:
                print(
                    f"   ℹ️  {s.label} already running — "
                    "removed from end-of-run restart list."
                )
                s.already_restarted = True
                continue
            pending.append(s)
        return pending
