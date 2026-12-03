"""SSHExec: run commands and move files over the OpenSSH binary.

Never paramiko — shelling out to `ssh` is the only way to ride the user's
~/.ssh/config (ProxyJump, Match, Kerberos), 2FA sessions, and ControlMaster
multiplexing. We manage our own control sockets under ~/.ssh/omnirun-cm so we
never fight the user's own multiplexing setup.

Lifecycle: ensure_master(interactive=True) authenticates once in the user's
terminal (Duo/TOTP prompts work); every subsequent call piggybacks on the
socket with BatchMode=yes and fails fast with a "reconnect" hint instead of
hanging on an auth prompt.
"""

from __future__ import annotations

import logging
import posixpath
import shlex
import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from omnirun.execlayer.base import (
    Exec,
    ExecError,
    ExecResult,
    current_follow_cancel,
    shell_quote,
    stream_lines,
)

_log = logging.getLogger("omnirun.execlayer.ssh")

# One establishment lock per (host, control-socket) so that many callers hitting a
# dead master at once — several apocrita backends + status polls + a churn of
# placement retries — do NOT each fire a concurrent password auth (which QMUL and
# similar sites throttle as an auth storm and start REFUSING). The first holder
# (re)establishes the single shared ControlMaster; the rest find it alive and
# reuse it. Module-level so it is shared across every SSHExec instance.
_MASTER_LOCKS: dict[str, threading.Lock] = {}
_MASTER_LOCKS_GUARD = threading.Lock()


def _master_lock(key: str) -> threading.Lock:
    with _MASTER_LOCKS_GUARD:
        lock = _MASTER_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _MASTER_LOCKS[key] = lock
        return lock


# One bounded semaphore per (host, control-socket) that caps how many commands
# may open a channel on the shared ControlMaster AT ONCE. A single multiplexed
# master is one TCP connection, so its concurrent channels are bounded by the
# server's per-connection `MaxSessions` (OpenSSH default 10). When a daemon's
# burst — several slurm partitions' scontrol/sinfo/sbatch + squeue + per-job log
# reads, all in the same instant — exceeds that, OpenSSH stops multiplexing the
# overflow and dials FRESH connections instead; on a password/2FA host those
# fresh dials carry `BatchMode=yes`, cannot re-auth, and fail with "Permission
# denied (password)". Capping concurrent channels below MaxSessions keeps every
# op on the one authenticated master. Module-level so all SSHExec instances to
# the same master (e.g. three apocrita partitions) share ONE budget; the first
# creator's limit wins for a given key.
_OP_SEMAPHORES: dict[str, threading.BoundedSemaphore] = {}
_OP_SEMAPHORES_GUARD = threading.Lock()


def _op_semaphore(key: str, limit: int) -> threading.BoundedSemaphore:
    with _OP_SEMAPHORES_GUARD:
        sem = _OP_SEMAPHORES.get(key)
        if sem is None:
            sem = threading.BoundedSemaphore(limit)
            _OP_SEMAPHORES[key] = sem
        return sem


# One bounded semaphore per (host, control-socket) for log FOLLOWERS
# (``stream``). A follower holds its channel for the life of the job, so it
# cannot share the op budget above (it would starve the scheduler), but
# followers still count against the server's per-connection `MaxSessions`.
# Uncapped, a daemon following more running jobs than MaxSessions allows gets
# "Session open refused by peer" on new sessions, and OpenSSH then falls back to
# fresh unmultiplexed dials (journal of 2026-12-03: 25 followers on one
# Isambard master, 24 clients stuck in fallback dials, all op slots held). With
# the op cap, followers + ops stay under MaxSessions; a follower waiting for a
# slot holds no session, and the engine's silence ladder covers its job.
_STREAM_SEMAPHORES: dict[str, threading.BoundedSemaphore] = {}
_STREAM_SEMAPHORES_GUARD = threading.Lock()


def _stream_semaphore(key: str, limit: int) -> threading.BoundedSemaphore:
    with _STREAM_SEMAPHORES_GUARD:
        sem = _STREAM_SEMAPHORES.get(key)
        if sem is None:
            sem = threading.BoundedSemaphore(limit)
            _STREAM_SEMAPHORES[key] = sem
        return sem


# Opt-in reconnect cooldown per (host, control-socket) — the SAME key as the
# master lock, so every SSHExec riding one ControlMaster shares it. After a
# non-interactive (re)connect fails, nothing else would stop the next scheduler
# pass / status poll from dialing again within seconds, for as long as the
# credential stays expired: several failed logins per poll interval against a
# bastion that may lock the account. While a cooldown is active, non-interactive
# dials fail fast with the recorded error and spawn NO remote ssh (only the local
# `-O check`). key -> (cooldown ends at, per the exec's clock; the error message).
_RECONNECT_COOLDOWNS: dict[str, tuple[float, str]] = {}
_RECONNECT_COOLDOWNS_GUARD = threading.Lock()


# stderr fragments (lowercased) that mean the transport itself failed —
# distinguished from a remote command exiting 255.
DEAD_SOCKET_PATTERNS = (
    "control socket",
    "connection closed",
    "connection refused",
    "connection reset",
    "connection timed out",
    "broken pipe",
    "permission denied",
    "host key verification failed",
    "no route to host",
    "could not resolve hostname",
    "mux_client",
    "network is unreachable",
)

RECONNECT_HINT = "run `omnirun backends check` to (re)connect"

# A refused session means the shared connection is full (the server's sshd
# MaxSessions), not that the login expired — the one transport failure whose
# stderr names its cause unambiguously. See SSHExec._hint_for.
SESSION_REFUSED_HINT = (
    "the server refused another session on the shared connection (its sshd "
    "MaxSessions); lower [backends.x] ssh_max_concurrency / ssh_max_streams"
)


def _text(v: str | bytes | None) -> str:
    if v is None:
        return ""
    if isinstance(v, bytes):
        return v.decode(errors="replace")
    return v


class SSHExec(Exec):
    """Exec transport over the openssh client with a managed ControlMaster."""

    def __init__(
        self,
        target: str,
        *,
        port: int | None = None,
        identity: str | None = None,
        extra_opts: list[str] | None = None,
        control_dir: Path | None = None,
        login_shell: bool = False,
        ssh_command: Sequence[str] = ("ssh",),
        control_master: bool = True,
        batch_mode: bool = True,
        control_persist: str = "10m",
        max_concurrency: int | None = None,
        max_streams: int | None = None,
        connect_timeout: float | None = 30.0,
        reconnect_hint: str | None = None,
        reconnect_cooldown_s: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.target = target
        self.port = port
        self.identity = identity
        self.extra_opts = list(extra_opts or [])
        # Run remote commands through a login shell (`bash -lc`) so /etc/profile
        # and the module system set PATH — required on HPC login nodes where
        # sbatch/sinfo live behind `module load`, not in the default env.
        self.login_shell = login_shell
        self.control_dir = (
            Path(control_dir) if control_dir else Path.home() / ".ssh" / "omnirun-cm"
        )
        self.ssh_command = list(ssh_command)
        self.control_master = control_master
        self.batch_mode = batch_mode
        # How long the shared ControlMaster is kept alive after the last channel
        # closes. A LONG value (set high for password/2FA hosts like apocrita) keeps
        # ONE authenticated session up so subsequent commands multiplex over it
        # instead of re-authenticating — the single-persistent-session model.
        self.control_persist = control_persist
        # Cap on commands opening a channel on the shared master AT ONCE (None =
        # unbounded). Keep it below the server's `MaxSessions` so a burst stays on
        # the one authenticated connection instead of overflowing to fresh dials
        # that cannot re-auth on a password/2FA host. See _OP_SEMAPHORES.
        self.max_concurrency = max_concurrency
        # Cap on log followers (``stream``) holding a channel on the shared
        # master AT ONCE (None = unbounded); with max_concurrency, keep the sum
        # below MaxSessions. See _STREAM_SEMAPHORES.
        self.max_streams = max_streams
        # Bound on connecting + the protocol handshake of every dial (None = the
        # system TCP timeout). A dial outside the master — a fallback after a
        # refused session — must fail, not hang: unbounded, such dials held op
        # slots and followers for hours to days.
        self.connect_timeout = connect_timeout
        # Wall-clock budget for a daemon's non-interactive auto-reconnect (a stuck
        # auth prompt can never exceed this; the backend degrades to unfit instead).
        self._auto_reconnect_timeout_s = 45.0
        # What a human must do when the session cannot be re-established without
        # one (e.g. a site whose short-lived ssh certificate is renewed by its own
        # login command); None = the generic `omnirun backends check` hint.
        self.reconnect_hint = reconnect_hint
        # Seconds a failed non-interactive reconnect suppresses further dials to
        # this master (0 = off: every operation may dial again). See
        # _RECONNECT_COOLDOWNS.
        self.reconnect_cooldown_s = reconnect_cooldown_s
        self._clock = clock

    def _hint(self) -> str:
        return self.reconnect_hint or RECONNECT_HINT

    def _hint_for(self, stderr: str) -> str:
        """What to do about this transport failure. A refused session means
        the shared connection is full, not that the login expired, so it does
        not get the site's reconnect hint ("login expired …"). Every other
        failure does: through a ProxyJump with ControlPersist, OpenSSH sends
        the jump hop's stderr to /dev/null, so an expired credential shows only
        "Connection closed by UNKNOWN port 65535" and cannot be told apart
        from other failures (c7ae209)."""
        if "session open refused" in (stderr or "").lower():
            return SESSION_REFUSED_HINT
        return self._hint()

    # --- reconnect cooldown ------------------------------------------------

    def _cooldown_error(self) -> str | None:
        """The recorded reconnect failure while this master's cooldown runs;
        None when the cooldown is disabled, absent, or expired."""
        if self.reconnect_cooldown_s <= 0:
            return None
        key = self._master_key()
        with _RECONNECT_COOLDOWNS_GUARD:
            entry = _RECONNECT_COOLDOWNS.get(key)
            if entry is None:
                return None
            until, message = entry
            if self._clock() >= until:
                del _RECONNECT_COOLDOWNS[key]
                return None
            return message

    def _start_cooldown(self, message: str) -> None:
        if self.reconnect_cooldown_s <= 0:
            return
        with _RECONNECT_COOLDOWNS_GUARD:
            _RECONNECT_COOLDOWNS[self._master_key()] = (
                self._clock() + self.reconnect_cooldown_s,
                message,
            )

    def _clear_cooldown(self) -> None:
        with _RECONNECT_COOLDOWNS_GUARD:
            _RECONNECT_COOLDOWNS.pop(self._master_key(), None)

    def _refuse_dial_while_cooling(self) -> None:
        """Gate for an operation that would open a FRESH connection when the
        master is dead: during a cooldown, a live master (a cheap local
        ``-O check``) still serves it — and ends the cooldown — while a dead
        one fails fast with the recorded error instead of dialing the remote."""
        message = self._cooldown_error()
        if message is None:
            return
        if self._master_alive():
            self._clear_cooldown()
            return
        raise ExecError(message)

    @contextmanager
    def _op_slot(self, timeout: float | None = None) -> Iterator[None]:
        """Hold one channel slot on the shared master for the duration of a
        command (no-op when uncapped). Gates the short, bursty ops (``run`` and
        transfers) that otherwise stampede past ``MaxSessions``; NOT the master
        (re)establishment itself — that is serialized by ``_master_lock`` and
        must never wait behind ops — nor long-lived ``stream`` follows, which
        would starve the scheduler if they held slots for their whole lifetime."""
        if self.max_concurrency is None or self.max_concurrency <= 0:
            yield
            return
        sem = _op_semaphore(self._master_key(), self.max_concurrency)
        acquired = sem.acquire() if timeout is None else sem.acquire(timeout=timeout)
        if not acquired:
            raise ExecError(f"waiting for an SSH channel on {self.target} timed out")
        try:
            yield
        finally:
            sem.release()

    def _acquire_stream_slot(self) -> bool:
        """Take one follower slot on the shared master (always True when
        uncapped). Waits without holding a session; returns False, without a
        slot, once the thread's :class:`FollowCancel` fires — the reader is gone,
        so the follow must not start."""
        if self.max_streams is None or self.max_streams <= 0:
            return True
        sem = _stream_semaphore(self._master_key(), self.max_streams)
        cancel = current_follow_cancel()
        while not sem.acquire(timeout=1.0):
            if cancel is not None and cancel.cancelled.is_set():
                return False
        return True

    def _release_stream_slot(self) -> None:
        if self.max_streams is None or self.max_streams <= 0:
            return
        _stream_semaphore(self._master_key(), self.max_streams).release()

    def _master_key(self) -> str:
        """Identity of the shared ControlMaster socket (host+port+socket dir) — the
        key every SSHExec to the same target serializes its (re)auth on."""
        return (
            f"{self.control_dir}|{'|'.join(self.ssh_command)}|{self.target}|{self.port}"
        )

    # --- option assembly ------------------------------------------------

    def _ensure_control_dir(self) -> None:
        self.control_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.control_dir.chmod(0o700)

    def _control_opts(self) -> list[str]:
        if not self.control_master:
            return []
        # Attached `-oKEY=VALUE` (one token), never `-o KEY=VALUE` (two tokens).
        # A user's `ssh` may be a PATH wrapper that scans argv for the target host
        # to auto-supply auth (e.g. sshpass from a per-host ~/.ssh/config entry).
        # Such wrappers commonly don't treat `-o` as argument-taking, so a split
        # `-o X` makes them mistake X for the host, skip their auth path, and fall
        # back to a bare login (→ surprise password prompt). The attached form is
        # skipped whole by that scan and parses identically for stock OpenSSH.
        return [
            "-oControlMaster=auto",
            f"-oControlPath={self.control_dir}/%C",
            f"-oControlPersist={self.control_persist}",
            "-oServerAliveInterval=30",
            "-oServerAliveCountMax=4",
        ]

    def _ssh_opts(self) -> list[str]:
        """All ssh options except BatchMode (interactive vs batch differ)."""
        opts = self._control_opts()
        if self.port is not None:
            opts += ["-p", str(self.port)]
        if self.identity:
            opts += ["-i", self.identity]
        opts += self.extra_opts
        if self.connect_timeout is not None:
            opts.append(f"-oConnectTimeout={self.connect_timeout:g}")
        return opts

    def _batch_ssh_argv(self) -> list[str]:
        # Attached form — see _control_opts for why `-o` is never a lone token.
        batch = ["-oBatchMode=yes"] if self.batch_mode else []
        return [*self.ssh_command, *batch, *self._ssh_opts()]

    # --- master session management ----------------------------------------

    def ensure_master(self, interactive: bool = True) -> None:
        """Make sure a live ControlMaster session to the target exists.

        interactive=True may prompt (2FA/Duo/password) in the user's terminal.
        interactive=False (a daemon) instead AUTO-RECONNECTS non-interactively: a
        key/agent, or a password-supplying ssh wrapper, connects with no prompt —
        so `ssh <target>` is all it takes to re-establish an expired session and the
        daemon recovers on its own, no human `backends check` needed. Bounded by a
        connect timeout so a stuck auth prompt can never hang the caller; only when
        even that fails does it raise the reconnect hint.

        With ``reconnect_cooldown_s > 0`` a failed non-interactive reconnect
        suppresses further non-interactive attempts on this master for that long
        (they re-raise the same error without dialing). A live master, an
        interactive connect, or a successful reconnect ends the cooldown.
        """
        self._ensure_control_dir()
        if self._master_alive():
            self._clear_cooldown()
            return
        # Only ONE concurrent (re)auth per target: hold the shared lock so a burst of
        # callers finding the master dead can't each fire a password auth (an auth
        # storm QMUL-style hosts start REFUSING). Whoever wins re-establishes the one
        # shared session; the rest re-check and find it alive.
        with _master_lock(self._master_key()):
            if self._master_alive():
                self._clear_cooldown()
                return
            if interactive:
                # Inherit the user's terminal so keyboard-interactive auth (Duo,
                # TOTP, passwords) works. No BatchMode here.
                proc = subprocess.run(
                    [*self.ssh_command, *self._ssh_opts(), "-tt", self.target, "true"]
                )
                if proc.returncode != 0:
                    raise ExecError(
                        f"could not establish ssh connection to {self.target} "
                        f"(ssh exited {proc.returncode})"
                    )
                self._clear_cooldown()
                return
            cooling = self._cooldown_error()
            if cooling is not None:
                raise ExecError(cooling)
            # Daemon path: (re)establish the master WITHOUT a terminal — relies on a
            # key/agent or the configured ssh wrapper to supply auth silently. A
            # bounded timeout keeps a backend whose auth genuinely needs a human from
            # hanging the tick (it degrades to an unfit offer this round instead).
            try:
                proc = subprocess.run(
                    [
                        *self.ssh_command,
                        # first, so it wins over _ssh_opts' general bound (ssh
                        # keeps the first value of an option it is given)
                        "-oConnectTimeout=20",
                        *self._ssh_opts(),
                        self.target,
                        "true",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=self._auto_reconnect_timeout_s,
                )
            except subprocess.TimeoutExpired as e:
                message = (
                    f"ssh session to {self.target} expired and auto-reconnect timed "
                    f"out after {self._auto_reconnect_timeout_s:.0f}s — {self._hint()}"
                )
                self._start_cooldown(message)
                raise ExecError(message) from e
            if proc.returncode != 0:
                last = (proc.stderr.strip().splitlines() or ["ssh failed"])[-1]
                message = (
                    f"ssh session to {self.target} expired; auto-reconnect failed "
                    f"({last.strip()}) — {self._hint()}"
                )
                self._start_cooldown(message)
                raise ExecError(message)
            self._clear_cooldown()

    def _master_alive(self) -> bool:
        """True if the shared ControlMaster socket answers `-O check` (live)."""
        try:
            proc = subprocess.run(
                [*self.ssh_command, *self._ssh_opts(), "-O", "check", self.target],
                capture_output=True,
                text=True,
                timeout=5.0,
            )
        except subprocess.TimeoutExpired:
            return False
        return proc.returncode == 0

    # --- Exec protocol -----------------------------------------------------

    def run(
        self,
        command: str,
        *,
        stdin: str | None = None,
        timeout: float | None = None,
        check: bool = False,
        reconnect_retry: bool = True,
    ) -> ExecResult:
        self._ensure_control_dir()
        self._refuse_dial_while_cooling()
        argv = [
            *self._batch_ssh_argv(),
            "--",
            self.target,
            "bash",
            "-lc" if self.login_shell else "-c",
            shell_quote(command),
        ]
        _log.debug("ssh %s: run %r (timeout=%s)", self.target, command[:200], timeout)
        healed = False
        while True:
            try:
                with self._op_slot(timeout):
                    proc = subprocess.run(
                        argv,
                        input=stdin,
                        capture_output=True,
                        text=True,
                        timeout=timeout,
                    )
            except subprocess.TimeoutExpired as e:
                _log.debug(
                    "ssh %s: run %r TIMED OUT after %ss",
                    self.target,
                    command[:80],
                    timeout,
                )
                return ExecResult(
                    returncode=124,
                    stdout=_text(e.output),
                    stderr=_text(e.stderr) or f"timed out after {timeout}s",
                )
            result = ExecResult(proc.returncode, proc.stdout, proc.stderr)
            if proc.returncode == 255 and self._transport_failed(proc.stderr):
                # The shared ControlMaster is down (expired, dropped, or a BatchMode
                # run could not password-auth a MISSING master). Re-auth it ONCE —
                # serialized under the shared lock, so a burst of callers can't storm
                # the host — and retry, so ANY operation (status polls, submit, logs)
                # self-heals and keeps reusing the one connection instead of failing.
                if not healed and self.control_master and reconnect_retry:
                    healed = True
                    try:
                        self.ensure_master(interactive=False)
                    except ExecError:
                        pass  # cannot re-establish → fall through and surface it
                    else:
                        continue
                last = (proc.stderr.strip().splitlines() or ["ssh failed"])[-1]
                raise ExecError(
                    f"ssh connection to {self.target} is down ({last.strip()}) — "
                    f"{self._hint_for(proc.stderr)}",
                    result,
                )
            break
        if result.returncode != 0:
            _log.debug(
                "ssh %s: run %r -> rc=%d stderr=%r",
                self.target,
                command[:80],
                result.returncode,
                (result.stderr or "").strip()[:300],
            )
        if check and not result.ok:
            raise ExecError(
                f"command failed on {self.describe()} (rc {proc.returncode}): "
                f"{command[:200]}\n{proc.stderr.strip()[-1000:]}",
                result,
            )
        return result

    def stream(self, command: str, *, timeout: float | None = None) -> Iterator[str]:
        # One persistent ssh process over the reused ControlMaster: the remote
        # command (a self-terminating `tail -F`) streams lines back live, so a
        # followed log arrives line-by-line instead of in the round-trip-latency
        # batches polling produced. No PTY: a plain pipe streams live once the
        # remote line-buffers its stdout (the follower's `stdbuf -oL tail`), and a
        # pipe preserves log bytes exactly (a tty would map \n→\r\n and could
        # expand tabs). Verified live over the bore tunnel.
        self._ensure_control_dir()
        self._refuse_dial_while_cooling()
        argv = [
            *self._batch_ssh_argv(),
            "--",
            self.target,
            "bash",
            "-lc" if self.login_shell else "-c",
            shell_quote(command),
        ]
        if not self._acquire_stream_slot():
            return  # the reader left while this follow waited for a slot
        try:
            yield from stream_lines(argv)
        finally:
            self._release_stream_slot()

    @staticmethod
    def _transport_failed(stderr: str) -> bool:
        low = (stderr or "").lower()
        return any(p in low for p in DEAD_SOCKET_PATTERNS)

    def put(self, local: Path, remote: str) -> None:
        parent = posixpath.dirname(remote.rstrip("/"))
        if parent and parent != "/":
            self.run(f"mkdir -p {shell_quote(parent)}", check=True)
        if shutil.which("rsync"):
            argv = [
                "rsync", "-a",
                "-e", shlex.join(self._batch_ssh_argv()),
                str(local), f"{self.target}:{remote}",
            ]  # fmt: skip
        else:
            argv = [
                "scp",
                "-O",
                "-r",
                "-q",
                *self._scp_ssh_flag(),
                *self._scp_opts(),
                str(local),
                f"{self.target}:{remote}",
            ]
        self._transfer(argv, f"upload {local} -> {self.target}:{remote}")

    def get(self, remote: str, local: Path) -> None:
        # Trailing slash = copy the directory's *contents* into `local`
        # (rsync semantics; jobdir.pull_outputs relies on this).
        if remote.endswith("/"):
            local.mkdir(parents=True, exist_ok=True)
        else:
            local.parent.mkdir(parents=True, exist_ok=True)
        if shutil.which("rsync"):
            argv = [
                "rsync", "-a",
                "-e", shlex.join(self._batch_ssh_argv()),
                f"{self.target}:{remote}", str(local),
            ]  # fmt: skip
        else:
            src = f"{remote}." if remote.endswith("/") else remote
            argv = [
                "scp",
                "-O",
                "-r",
                "-q",
                *self._scp_ssh_flag(),
                *self._scp_opts(),
                f"{self.target}:{src}",
                str(local),
            ]
        self._transfer(argv, f"download {self.target}:{remote} -> {local}")

    def _scp_ssh_flag(self) -> list[str]:
        """``-S <program>`` so scp drives its connection through the SAME ssh
        program the rest of this Exec uses (``rsync -e`` already does). Without
        it, scp invokes its compiled-in ``ssh`` (e.g. ``/usr/bin/ssh``) and
        SILENTLY bypasses a configured ``ssh_command`` — a PATH wrapper that
        supplies a host's password/2FA, a pinned ``-F`` config — so an
        rsync-less host fails every ``put``/``pull`` with "Permission denied".
        scp's ``-S`` takes a single program, so any extra ``ssh_command`` args
        (rare; rsync covers that case) are dropped — the program itself, the
        part that matters for auth, is still honored."""
        return ["-S", self.ssh_command[0]] if self.ssh_command else []

    def _scp_opts(self) -> list[str]:
        batch = ["-oBatchMode=yes"] if self.batch_mode else []
        opts = [*batch, *self._control_opts()]
        if self.port is not None:
            opts += ["-P", str(self.port)]  # scp spells the port flag -P
        if self.identity:
            opts += ["-i", self.identity]
        opts += self.extra_opts
        if self.connect_timeout is not None:
            opts.append(f"-oConnectTimeout={self.connect_timeout:g}")
        return opts

    def _transfer(self, argv: list[str], what: str) -> None:
        self._ensure_control_dir()
        self._refuse_dial_while_cooling()
        with self._op_slot():
            proc = subprocess.run(argv, capture_output=True, text=True)
        if proc.returncode != 0:
            stderr = proc.stderr.strip()
            msg = f"transfer failed ({what}): {stderr[-500:]}"
            if self._transport_failed(stderr):
                msg += f" — {self._hint_for(stderr)}"
            raise ExecError(msg, ExecResult(proc.returncode, proc.stdout, proc.stderr))

    # --- git integration -----------------------------------------------------

    def git_url(self, remote_path: str) -> str:
        host = f"{self.target}:{self.port}" if self.port is not None else self.target
        return f"ssh://{host}/{remote_path.lstrip('/')}"

    def git_env(self) -> dict[str, str]:
        self._ensure_control_dir()
        return {"GIT_SSH_COMMAND": shlex.join(self._batch_ssh_argv())}

    def describe(self) -> str:
        return f"ssh:{self.target}"
