"""Server lifecycle for Gufo and reference servers."""

from __future__ import annotations

import ctypes
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_READY_TIMEOUT = 3600.0

# An idle device holds the kernel's own allocations and whatever the desktop
# keeps resident. Anything past this is another process's work, and measuring
# beside it describes the sharing instead of the server under test.
IDLE_DEVICE_GIB = 2.0

SERVER_PREFIXES = ("gufo", "llama-server", "llama-mtmd", "ds4-server")


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


DROP_CACHES = "sync; echo 3 > /proc/sys/vm/drop_caches"


def _purge_windows_file_cache() -> bool:
    """Empty the Windows file cache: trim working sets, then purge standby.

    Needs an elevated process (SeProfileSingleProcessPrivilege). Purging the
    standby list alone leaves pages that are still in the system cache.
    """
    from ctypes import wintypes

    advapi = ctypes.WinDLL("advapi32", use_last_error=True)
    ntdll = ctypes.WinDLL("ntdll")
    kernel32 = ctypes.WinDLL("kernel32")
    advapi.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE

    class Luid(ctypes.Structure):
        _fields_ = [("low", wintypes.DWORD), ("high", wintypes.LONG)]

    class Privileges(ctypes.Structure):
        _fields_ = [("count", wintypes.DWORD), ("luid", Luid), ("attributes", wintypes.DWORD)]

    token = wintypes.HANDLE()
    if not advapi.OpenProcessToken(kernel32.GetCurrentProcess(), 0x28, ctypes.byref(token)):
        return False
    privileges = Privileges(1, Luid(), 2)  # SE_PRIVILEGE_ENABLED
    advapi.LookupPrivilegeValueW(None, "SeProfileSingleProcessPrivilege", ctypes.byref(privileges.luid))
    advapi.AdjustTokenPrivileges(token, False, ctypes.byref(privileges), 0, None, None)
    if ctypes.get_last_error() != 0:  # ERROR_NOT_ALL_ASSIGNED: not elevated
        return False
    for command in (2, 4):  # MemoryEmptyWorkingSets, MemoryPurgeStandbyList
        value = ctypes.c_int(command)
        if ntdll.NtSetSystemInformation(80, ctypes.byref(value), ctypes.sizeof(value)) != 0:
            return False
    return True


def drop_file_cache(command: str | None = None) -> None:
    """Drop the page cache so the next launch measures a cold file cache."""
    if command is None and sys.platform == "win32":
        if _purge_windows_file_cache():
            return
        raise SystemExit(
            "cold-file-cache loading on Windows needs an elevated shell to purge "
            "the standby list; pass --drop-caches with a command that does it, "
            "or skip the loading table"
        )
    candidates = [command] if command else [
        DROP_CACHES,
        f"sudo -n sh -c '{DROP_CACHES}'",
        f"doas -n sh -c '{DROP_CACHES}'",
    ]
    for candidate in candidates:
        completed = subprocess.run(candidate, shell=True, capture_output=True, text=True)
        if completed.returncode == 0:
            return
    raise SystemExit(
        "cold-file-cache loading needs privileges to run "
        f"`{DROP_CACHES}`; pass --drop-caches with a command that does it "
        "(for example `doas sh -c '...'`), or skip the loading table"
    )


class HipMemory:
    """Device-global used memory from `hipMemGetInfo`, the counter Gufo's loader logs.

    An external process sees every process's HIP allocations on this driver, so
    both servers are measured the same way; `rocm-smi` VRAM+GTT does not count
    Gufo's weight mapping on unified memory.
    """

    def __init__(self, library: Path):
        self.library = library
        self._lib = ctypes.CDLL(str(library))

    @classmethod
    def for_binary(cls, gufo_binary: Path) -> "HipMemory | None":
        """Resolve libamdhip64 the way the Gufo binary links it."""
        executable = gufo_binary.resolve()
        if sys.platform == "win32":
            # Under WDDM, hipMemGetInfo counts only the calling process's
            # allocations: beside a server holding 35 GB it reports 0.15 GiB
            # used. An outside sampler cannot measure the server there.
            return None
        # Nix's makeWrapper keeps the production ELF beside its launch script.
        # ldd cannot inspect the script that selects Gufo's patched runtime.
        for candidate in (executable, executable.with_name(f".{executable.name}-wrapped")):
            try:
                with candidate.open("rb") as binary:
                    if binary.read(4) == b"\x7fELF":
                        executable = candidate
                        break
            except OSError:
                pass
        else:
            return None
        completed = subprocess.run(["ldd", str(executable)], capture_output=True, text=True)
        for line in completed.stdout.splitlines():
            if "libamdhip64" in line and "=>" in line:
                path = Path(line.split("=>", 1)[1].split()[0])
                if path.exists():
                    return cls(path)
        return None

    def used_gib(self) -> float | None:
        free = ctypes.c_size_t()
        total = ctypes.c_size_t()
        if self._lib.hipMemGetInfo(ctypes.byref(free), ctypes.byref(total)) != 0:
            return None
        return (total.value - free.value) / (1024 ** 3)


def device_holders() -> list[str]:
    """Processes that look like an inference server, for a gate's message."""
    if sys.platform == "win32":
        return []
    completed = subprocess.run(["ps", "-eo", "pid=,etime=,args="], capture_output=True, text=True)
    holders: list[str] = []
    for line in completed.stdout.splitlines():
        fields = line.split(None, 2)
        if len(fields) < 3:
            continue
        pid, elapsed, args = fields
        if Path(args.split()[0]).name.startswith(SERVER_PREFIXES):
            holders.append(f"pid {pid} up {elapsed}: {args[:200]}")
    return holders


def require_clean_device(gufo_binary: Path, *, label: str) -> float | None:
    """Refuse to measure on a device another process already holds.

    A server started beside a foreign allocation runs against a heap it does
    not own: the fit is judged wrong, loads are OOM killed, and throughput
    reports the contention. The measured allocation is the only reliable
    signal, because every process's HIP memory is visible to an outsider.
    """
    hip = HipMemory.for_binary(gufo_binary)
    if hip is None:
        return None
    used = hip.used_gib()
    if used is None:
        return None
    if used <= IDLE_DEVICE_GIB:
        print(f"device idle: {used:.2f} GiB allocated before {label}")
        return used
    holders = "\n".join(f"  {holder}" for holder in device_holders())
    raise SystemExit(
        f"refusing to measure {label}: the device already holds {used:.2f} GiB\n"
        f"{holders or '  no server process found; the allocation belongs to something else'}\n"
        "Numbers taken beside a foreign allocation describe the sharing, not the server. "
        "Stop the process that owns the device and rerun."
    )


_LIVE: "set[Server]" = set()
_HANDLED = False


def _stop_live_and_exit(signum: int, frame: Any) -> None:
    for server in list(_LIVE):
        try:
            server.stop()
        except OSError:
            pass
    signal.signal(signum, signal.SIG_DFL)
    os.kill(os.getpid(), signum)


def _install_lifecycle_handlers() -> None:
    """Stop every live server when the driver is told to exit.

    The server runs in its own session so the terminal's interrupt cannot
    reach it before its evidence is collected. That leaves stop() as the only
    thing that ever reclaims the device, and a driver that is signalled never
    reaches it.
    """
    global _HANDLED
    if _HANDLED:
        return
    for name in ("SIGTERM", "SIGINT", "SIGHUP"):
        signum = getattr(signal, name, None)
        if signum is None:
            continue
        try:
            signal.signal(signum, _stop_live_and_exit)
        except (OSError, ValueError):
            # Not the main thread, or a signal the platform will not take.
            continue
    _HANDLED = True


class Server:
    """A benchmark server process bound to a private loopback port."""

    def __init__(self, command: list[str], readiness: str, log_path: Path, env: dict[str, str] | None = None):
        self.command = command
        self.readiness = readiness
        self.log_path = log_path
        self.env = env
        self.port = free_port()
        self.process: subprocess.Popen[bytes] | None = None
        self.ready_seconds: float | None = None
        self.failure_exit_code: int | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self, timeout: float = DEFAULT_READY_TIMEOUT) -> "Server":
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = self.log_path.open("ab")
        env = dict(os.environ)
        if self.env:
            env.update(self.env)
        started = time.perf_counter()
        # Own session (POSIX) or process group (Windows), so the terminal's
        # interrupt never reaches the server and stop() can signal it alone.
        group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32"
                 else {"start_new_session": True})
        _install_lifecycle_handlers()
        self.process = subprocess.Popen(
            self.command, stdout=log, stderr=subprocess.STDOUT, env=env, **group,
        )
        _LIVE.add(self)
        self._record_pid()
        try:
            deadline = started + timeout
            url = self.base_url + self.readiness
            while time.perf_counter() < deadline:
                if self.process.poll() is not None:
                    self.failure_exit_code = self.process.returncode
                    raise RuntimeError(
                        f"server exited with {self.process.returncode} before readiness; see {self.log_path}"
                    )
                peer_exit = self._poll_failure()
                if peer_exit is not None:
                    self.failure_exit_code = peer_exit
                    raise RuntimeError(f"rank 1 exited with {peer_exit} before readiness; see {self.log_path}")
                try:
                    # Windows retries a refused connection for two seconds,
                    # which would round the time to readiness up.
                    with socket.create_connection(("127.0.0.1", self.port), timeout=0.05):
                        pass
                    with urllib.request.urlopen(url, timeout=5) as response:
                        if response.status == 200:
                            self.ready_seconds = time.perf_counter() - started
                            return self
                except (urllib.error.URLError, urllib.error.HTTPError, ConnectionError, TimeoutError):
                    pass
                time.sleep(0.05)
            self.stop()
            raise RuntimeError(f"server not ready within {timeout:.0f} s; see {self.log_path}")
        except BaseException:
            # Ctrl-C included: the server runs in its own session, so the
            # terminal's SIGINT never reaches it, and __exit__ never runs when
            # __enter__ raises.
            self.stop()
            raise

    def _poll_failure(self) -> int | None:
        """Exit code of a companion process that ended; none for one server."""
        return None

    def stop(self) -> None:
        if self.process is None:
            return
        try:
            if self.process.poll() is None:
                if sys.platform == "win32":
                    # CTRL_BREAK reaches the new process group only; Gufo and
                    # llama-server shut down gracefully on it.
                    self.process.send_signal(signal.CTRL_BREAK_EVENT)
                    try:
                        self.process.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait()
                else:
                    os.killpg(self.process.pid, signal.SIGTERM)
                    try:
                        self.process.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        os.killpg(self.process.pid, signal.SIGKILL)
                        self.process.wait()
        finally:
            _LIVE.discard(self)
            self._forget_pid()

    def _pid_path(self) -> Path:
        return self.log_path.with_name(self.log_path.name + ".pid")

    def _record_pid(self) -> None:
        """Leave the pid beside the log so an interrupted run can be reclaimed."""
        if sys.platform == "win32" or self.process is None:
            return
        record = {"pid": self.process.pid, "command": self.command, "log": str(self.log_path)}
        try:
            self._pid_path().write_text(json.dumps(record))
        except OSError:
            pass

    def _forget_pid(self) -> None:
        try:
            self._pid_path().unlink()
        except OSError:
            pass

    def __enter__(self) -> "Server":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        if exc and exc[0] is not None and self.process is not None:
            # Preserve the actual failure state before our own SIGTERM.
            # A benchmark validation error is not a server crash.
            self.failure_exit_code = self.process.poll()
        self.stop()


class PairServer(Server):
    """Rank 0 of a TP=2 pair here, rank 1 on `peer_host` over ssh.

    Rank 1 runs `peer_command` with the same model paths on its host. Readiness
    is rank 0's; either rank exiting first fails it. Stopping rank 0 stops the
    pair: a gracefully stopping rank 0 tells rank 1, which then flushes its
    cache store and exits by itself.
    """

    # Rank 1 may flush its peer store for up to 10 minutes after the goodbye.
    PEER_STOP_TIMEOUT = 660.0

    def __init__(self, command: list[str], peer_command: list[str], peer_host: str,
                 readiness: str, log_path: Path, env: dict[str, str] | None = None):
        super().__init__(command, readiness, log_path, env)
        self.peer_command = peer_command
        self.peer_host = peer_host
        self.peer_log_path = log_path.with_name(f"{log_path.stem}-rank1{log_path.suffix}")
        self.peer: subprocess.Popen[bytes] | None = None

    def start(self, timeout: float = DEFAULT_READY_TIMEOUT) -> "PairServer":
        self.peer_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.peer_log_path.open("ab") as log:
            self.peer = subprocess.Popen(self.peer_argv(), stdin=subprocess.DEVNULL, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return super().start(timeout)
        except BaseException:
            self._stop_peer(graceful=False)
            raise

    def peer_argv(self) -> list[str]:
        """Rank 1's launch here: its command over ssh."""
        # -tt gives rank 1 a terminal, so losing the ssh session hangs it up.
        return ["ssh", "-tt", "-o", "BatchMode=yes", self.peer_host, "exec " + shlex.join(self.peer_command)]

    def _poll_failure(self) -> int | None:
        if self.peer is not None and self.peer.poll() is not None:
            return self.peer.returncode
        return None

    def _stop_peer(self, graceful: bool) -> None:
        if self.peer is None or self.peer.poll() is not None:
            return
        if graceful:
            try:
                self.peer.wait(timeout=self.PEER_STOP_TIMEOUT)
                return
            except subprocess.TimeoutExpired:
                pass
        os.killpg(self.peer.pid, signal.SIGTERM)
        try:
            self.peer.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(self.peer.pid, signal.SIGKILL)
            self.peer.wait()

    def stop(self) -> None:
        running = self.process is not None and self.process.poll() is None
        super().stop()
        # Only a rank 0 that stopped cleanly said goodbye; otherwise rank 1 is
        # left waiting on a lost link, so stop it here.
        self._stop_peer(graceful=running and self.process is not None and self.process.returncode == 0)


def wait_process_exit(server: Server) -> None:
    server.stop()
    # Give the driver time to release device memory before the next launch.
    time.sleep(2.0)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _owns(pid: int, argv0: str) -> bool:
    """True while the pid still runs the command that recorded it."""
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
    if not raw:
        return False  # exited, waiting to be reaped
    running = raw.split(b"\0", 1)[0].decode(errors="replace")
    return Path(running).name == Path(argv0).name


def _wait_gone(pid: int, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _alive(pid):
            return True
        time.sleep(0.25)
    return not _alive(pid)


def _signal_group(pid: int, signum: int) -> None:
    try:
        os.killpg(pid, signum)
    except ProcessLookupError:
        pass
    except PermissionError as denied:
        raise SystemExit(f"cannot stop leftover bench server pid {pid}: {denied}") from denied


def prune_orphans(log_dir: Path) -> list[int]:
    """Stop servers an interrupted driver left holding the device.

    Each server records its pid beside its log while it runs. A driver that
    is killed never reaches stop(), and the next run would otherwise measure
    beside the orphan without seeing it: every launch takes a fresh port.
    """
    if sys.platform == "win32" or not log_dir.exists():
        return []
    pruned: list[int] = []
    for record_path in sorted(log_dir.rglob("*.log.pid")):
        try:
            record = json.loads(record_path.read_text())
            pid = int(record["pid"])
            argv0 = str(record.get("command", [""])[0])
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            record_path.unlink(missing_ok=True)
            continue
        if not _alive(pid) or not _owns(pid, argv0):
            # Gone, or the pid now belongs to someone else.
            record_path.unlink(missing_ok=True)
            continue
        _signal_group(pid, signal.SIGTERM)
        if not _wait_gone(pid, 60.0):
            _signal_group(pid, signal.SIGKILL)
            _wait_gone(pid, 10.0)
        record_path.unlink(missing_ok=True)
        pruned.append(pid)
    if pruned:
        # The device settles once the kernels are unmapped.
        time.sleep(2.0)
    return pruned
