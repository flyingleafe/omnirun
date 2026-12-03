"""SSHExec: command-line construction and error mapping, no real ssh.

subprocess.run is monkeypatched; each test inspects the argv the transport
would have handed to the openssh/rsync/scp binaries.
"""

from __future__ import annotations

import shlex
import subprocess
from pathlib import Path

import pytest

from omnirun.execlayer.base import ExecError
from omnirun.execlayer.ssh import SSHExec


class RunRecorder:
    """Replaces subprocess.run; behavior(argv, kwargs) may return a
    CompletedProcess (default: rc 0, empty output)."""

    def __init__(self):
        self.calls: list[tuple[list[str], dict]] = []
        self.behavior = None

    def __call__(self, argv, **kwargs):
        self.calls.append((list(argv), kwargs))
        if self.behavior is not None:
            result = self.behavior(list(argv), kwargs)
            if result is not None:
                return result
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    @property
    def last(self):
        return self.calls[-1][0]


@pytest.fixture
def recorder(monkeypatch):
    rec = RunRecorder()
    monkeypatch.setattr(subprocess, "run", rec)
    return rec


@pytest.fixture
def cm_dir(tmp_path):
    return tmp_path / "cm"


@pytest.fixture
def ex(recorder, cm_dir):
    return SSHExec("user@box", control_dir=cm_dir)


def opt_pairs(argv):
    """All `-o` option values in an argv — attached `-oKEY=VAL` (what SSHExec
    emits, so a PATH ssh-wrapper scanning argv still finds the host) plus split
    `-o KEY=VAL` (e.g. user-supplied extra_opts, passed through verbatim)."""
    attached = [a[2:] for a in argv if a.startswith("-o") and len(a) > 2]
    split = [argv[i + 1] for i, a in enumerate(argv[:-1]) if a == "-o"]
    return attached + split


# --- run() command assembly ---------------------------------------------------


def test_run_builds_batchmode_multiplexed_command(ex, recorder, cm_dir):
    ex.run("echo hi")
    argv = recorder.last
    assert argv[0] == "ssh"
    opts = opt_pairs(argv)
    assert "BatchMode=yes" in opts
    assert "ControlMaster=auto" in opts
    assert f"ControlPath={cm_dir}/%C" in opts
    assert "ControlPersist=10m" in opts
    assert "ServerAliveInterval=30" in opts
    assert "ServerAliveCountMax=4" in opts
    # `--` terminates option parsing *before* the destination; remote side
    # runs bash -c <quoted command>
    i = argv.index("--")
    assert argv[i + 1 :] == ["user@box", "bash", "-c", shlex.quote("echo hi")]


def test_run_login_shell_uses_dash_lc(recorder, cm_dir):
    """login_shell=True runs `bash -lc` so /etc/profile + module load put
    sbatch/sinfo on PATH (HPC login nodes)."""
    ex = SSHExec("user@box", control_dir=cm_dir, login_shell=True)
    ex.run("sinfo")
    argv = recorder.last
    i = argv.index("--")
    assert argv[i + 1 :] == ["user@box", "bash", "-lc", shlex.quote("sinfo")]


def test_run_creates_control_dir_0700(ex, recorder, cm_dir):
    ex.run("true")
    assert cm_dir.is_dir()
    assert cm_dir.stat().st_mode & 0o777 == 0o700


def test_port_identity_extra_opts(recorder, cm_dir):
    ex = SSHExec(
        "box",
        port=2222,
        identity="/keys/id",
        extra_opts=["-o", "LogLevel=ERROR"],
        control_dir=cm_dir,
    )
    ex.run("true")
    argv = recorder.last
    assert argv[argv.index("-p") + 1] == "2222"
    assert argv[argv.index("-i") + 1] == "/keys/id"
    assert "LogLevel=ERROR" in opt_pairs(argv)


def test_run_passes_stdin(ex, recorder):
    ex.run("cat > /tmp/x", stdin="payload")
    assert recorder.calls[-1][1]["input"] == "payload"


def test_run_timeout_maps_to_124(ex, recorder):
    def behavior(argv, kwargs):
        raise subprocess.TimeoutExpired(argv, 5)

    recorder.behavior = behavior
    r = ex.run("sleep 100", timeout=5)
    assert r.returncode == 124
    assert not r.ok


def test_run_does_not_wait_indefinitely_for_a_channel(recorder, cm_dir):
    ex = SSHExec("box", control_dir=cm_dir, max_concurrency=1)
    with ex._op_slot(), pytest.raises(ExecError, match="waiting for an SSH channel"):
        ex.run("squeue", timeout=0)
    assert not recorder.calls


def test_run_check_raises(ex, recorder):
    recorder.behavior = lambda argv, kw: subprocess.CompletedProcess(
        argv, 3, stdout="", stderr="boom"
    )
    with pytest.raises(ExecError, match="boom"):
        ex.run("false", check=True)


def test_remote_command_failure_returned_not_raised(ex, recorder):
    recorder.behavior = lambda argv, kw: subprocess.CompletedProcess(
        argv, 1, stdout="", stderr="No such file"
    )
    r = ex.run("cat /nope")
    assert r.returncode == 1


# --- dead-socket detection ------------------------------------------------------


@pytest.mark.parametrize(
    "stderr",
    [
        "Control socket connect(/home/u/.ssh/omnirun-cm/abc): Connection refused",
        "Connection closed by 10.0.0.1 port 22",
        "user@box: Permission denied (publickey,keyboard-interactive).",
        "ssh: connect to host box port 22: Connection timed out",
    ],
)
def test_rc255_transport_errors_raise_with_reconnect_hint(ex, recorder, stderr):
    recorder.behavior = lambda argv, kw: subprocess.CompletedProcess(
        argv, 255, stdout="", stderr=stderr
    )
    with pytest.raises(ExecError, match="omnirun backends check"):
        ex.run("true")


def test_rc255_from_remote_command_is_not_transport_error(ex, recorder):
    # a remote command exiting 255 with unrelated stderr must come back normally
    recorder.behavior = lambda argv, kw: subprocess.CompletedProcess(
        argv, 255, stdout="", stderr="my-tool: fatal application error"
    )
    r = ex.run("my-tool")
    assert r.returncode == 255


@pytest.mark.parametrize(
    "stderr, expected, not_expected",
    [
        # the daemon's journal, 2026-12-03: a full master, then the fallback
        # dial's close — reported as "login expired"
        (
            "mux_client_request_session: session request failed: Session open refused by peer\n"
            "Connection closed by UNKNOWN port 65535",
            "MaxSessions",
            "login expired",
        ),
        # through a ProxyJump an expired credential shows only this (c7ae209)
        ("Connection closed by UNKNOWN port 65535", "login expired", "MaxSessions"),
        (
            "someone@login.site: Permission denied (publickey).",
            "login expired",
            "MaxSessions",
        ),
    ],
)
def test_a_refused_session_is_not_reported_as_an_expired_login(
    recorder, cm_dir, stderr, expected, not_expected
):
    """A refused session means the shared connection is at the server's
    MaxSessions: the login works, so the site's hint ("login expired — renew
    your certificate") would send a human to fix the wrong thing. Every other
    transport failure keeps that hint, since an expired credential behind a
    ProxyJump looks like any closed connection."""
    ex = SSHExec("box", control_dir=cm_dir, reconnect_hint="login expired — renew it")

    def behavior(argv, kwargs):
        if "-O" in argv:  # the master answers: heal finds it alive and retries once
            return subprocess.CompletedProcess(argv, 0)
        return subprocess.CompletedProcess(argv, 255, stdout="", stderr=stderr)

    recorder.behavior = behavior
    with pytest.raises(ExecError) as info:
        ex.run("squeue")
    assert expected in str(info.value) and not_expected not in str(info.value)


def test_dials_are_bounded_and_the_reconnect_bound_comes_first(recorder, cm_dir):
    """Every dial carries a connect timeout, so a fallback dial outside the
    master fails instead of hanging for hours; the reconnect keeps its own
    tighter bound, which must precede the general one (ssh keeps the first)."""
    ex = SSHExec("box", control_dir=cm_dir)
    ex.run("true")
    assert "ConnectTimeout=30" in opt_pairs(recorder.last)

    def behavior(argv, kwargs):
        if "-O" in argv:  # the master is gone: the daemon reconnects by itself
            return subprocess.CompletedProcess(argv, 255, stdout="", stderr="")
        return subprocess.CompletedProcess(argv, 0)

    recorder.behavior = behavior
    before = len(recorder.calls)
    ex.ensure_master(interactive=False)
    reconnect = next(
        a for a, _ in recorder.calls[before:] if a[-1] == "true" and "-tt" not in a
    )
    bounds = [a for a in reconnect if a.startswith("-oConnectTimeout=")]
    assert bounds[0] == "-oConnectTimeout=20"


# --- ensure_master ----------------------------------------------------------------


def test_ensure_master_alive_checks_only(ex, recorder):
    ex.ensure_master()
    assert len(recorder.calls) == 1
    argv = recorder.last
    assert "-O" in argv and argv[argv.index("-O") + 1] == "check"
    assert "BatchMode=yes" not in opt_pairs(argv)


def test_stalled_master_check_falls_back_to_noninteractive_reconnect(ex, recorder):
    def behavior(argv, kwargs):
        if "-O" in argv:
            assert kwargs["timeout"] > 0
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"])
        return subprocess.CompletedProcess(argv, 0)

    recorder.behavior = behavior
    ex.ensure_master(interactive=False)
    assert recorder.last[-1] == "true"


def test_ensure_master_noninteractive_dead_raises_hint(ex, recorder):
    # Both the check AND the auto-reconnect attempt fail (auth genuinely needs a
    # human): only then does the daemon path raise the reconnect hint.
    recorder.behavior = lambda argv, kw: subprocess.CompletedProcess(
        argv, 255, stdout="", stderr="auth failed"
    )
    with pytest.raises(ExecError, match="omnirun backends check"):
        ex.ensure_master(interactive=False)
    # It TRIED to reconnect (a connect after the failed check) but never with a TTY.
    assert not any("-tt" in argv for argv, _ in recorder.calls)
    assert any(
        argv[-1] == "true" and "-tt" not in argv for argv, _ in recorder.calls[1:]
    ), "daemon must attempt a non-interactive reconnect before giving up"


def test_ensure_master_noninteractive_auto_reconnects(ex, recorder):
    """A daemon whose session expired re-establishes it itself: the `-O check`
    fails, but a plain (no-TTY) connect succeeds via key/agent/ssh-wrapper — so no
    human `backends check` is needed and no error is raised."""

    def behavior(argv, kwargs):
        if "-O" in argv:  # the liveness check fails (session expired)
            return subprocess.CompletedProcess(argv, 255, stdout="", stderr="")
        return subprocess.CompletedProcess(argv, 0)  # the reconnect connects

    recorder.behavior = behavior
    ex.ensure_master(interactive=False)  # must NOT raise
    # The reconnect is the no-TTY `true` connect (found by content — a re-check
    # under the shared lock may precede it).
    argv, kwargs = next(
        (a, k) for a, k in recorder.calls if a[-1] == "true" and "-tt" not in a
    )
    assert any("ConnectTimeout=20" in a for a in argv)  # bounded connect
    assert kwargs.get("timeout")  # bounded wall-clock so it can't hang


def test_ensure_master_interactive_reconnects_with_tty(ex, recorder):
    def behavior(argv, kwargs):
        if "-O" in argv:  # the check fails
            return subprocess.CompletedProcess(argv, 255, stdout="", stderr="")
        return subprocess.CompletedProcess(argv, 0)

    recorder.behavior = behavior
    ex.ensure_master(interactive=True)
    # The establish is the -tt connect (found by content — a re-check under the
    # shared lock may precede it).
    argv, kwargs = next((a, k) for a, k in recorder.calls if "-tt" in a)
    # inherits the user's terminal: no BatchMode, no output capture
    assert "BatchMode=yes" not in opt_pairs(argv)
    assert not kwargs.get("capture_output")
    assert "stdout" not in kwargs and "input" not in kwargs


def test_ensure_master_interactive_failure_raises(ex, recorder):
    recorder.behavior = lambda argv, kw: subprocess.CompletedProcess(
        argv, 255, stdout="", stderr=""
    )
    with pytest.raises(ExecError, match="could not establish"):
        ex.ensure_master(interactive=True)


# --- configured reconnect hint + opt-in reconnect cooldown -------------------------

SITE_HINT = "run `site-login` to renew your 12h ssh certificate"


def _auth_rejected(argv, kw):
    """Every ssh invocation fails the way an expired certificate does: the
    `-O check` finds no master, and every dial is refused at auth."""
    return subprocess.CompletedProcess(
        argv, 255, stdout="", stderr="user@box: Permission denied (publickey)."
    )


def _dials(recorder) -> list[list[str]]:
    """The ssh invocations that reach the REMOTE (everything but the local
    `-O check` control-socket probe)."""
    return [argv for argv, _ in recorder.calls if "-O" not in argv]


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_configured_hint_replaces_generic_hint(recorder, cm_dir):
    ex = SSHExec("user@box", control_dir=cm_dir, reconnect_hint=SITE_HINT)
    recorder.behavior = _auth_rejected
    with pytest.raises(ExecError) as reconnect:
        ex.ensure_master(interactive=False)
    assert SITE_HINT in str(reconnect.value)
    assert "Permission denied" in str(reconnect.value)
    assert "omnirun backends check" not in str(reconnect.value)
    # run(): the transport failure after the failed self-heal names it too.
    with pytest.raises(ExecError) as down:
        ex.run("squeue")
    assert "is down" in str(down.value) and SITE_HINT in str(down.value)
    assert "omnirun backends check" not in str(down.value)


def test_configured_hint_on_reconnect_timeout(recorder, cm_dir):
    ex = SSHExec("user@box", control_dir=cm_dir, reconnect_hint=SITE_HINT)

    def behavior(argv, kwargs):
        if "-O" in argv:
            return subprocess.CompletedProcess(argv, 255, stdout="", stderr="")
        raise subprocess.TimeoutExpired(argv, 45)

    recorder.behavior = behavior
    with pytest.raises(ExecError, match="timed out") as e:
        ex.ensure_master(interactive=False)
    assert SITE_HINT in str(e.value)
    assert "omnirun backends check" not in str(e.value)


def test_no_cooldown_by_default_every_operation_dials(recorder, cm_dir):
    """Default (cooldown 0): today's behavior — each failed operation dials."""
    ex = SSHExec("user@box", control_dir=cm_dir)
    recorder.behavior = _auth_rejected
    for _ in range(2):
        with pytest.raises(ExecError):
            ex.ensure_master(interactive=False)
    assert len(_dials(recorder)) == 2  # one reconnect attempt each
    recorder.calls.clear()
    with pytest.raises(ExecError):
        ex.run("squeue")
    assert len(_dials(recorder)) == 2  # the command + its one self-heal attempt


def test_cooldown_fails_fast_without_dialing_then_dials_after_window(
    recorder, cm_dir, monkeypatch, tmp_path
):
    clock = FakeClock()
    ex = SSHExec(
        "user@box",
        control_dir=cm_dir,
        reconnect_hint=SITE_HINT,
        reconnect_cooldown_s=300.0,
        clock=clock,
    )
    recorder.behavior = _auth_rejected
    with pytest.raises(ExecError) as first:
        ex.ensure_master(interactive=False)
    assert len(_dials(recorder)) == 1

    def _no_popen(*args, **kwargs):
        raise AssertionError("stream dialed the remote during the cooldown")

    monkeypatch.setattr(subprocess, "Popen", _no_popen)
    monkeypatch.setattr(
        "omnirun.execlayer.ssh.shutil.which", lambda name: "/usr/bin/rsync"
    )
    recorder.calls.clear()
    clock.now += 299.0
    for attempt in (
        lambda: ex.ensure_master(interactive=False),
        lambda: ex.run("squeue"),
        lambda: list(ex.stream("tail -F log")),
        lambda: ex.get("/j/f.txt", tmp_path / "f.txt"),
    ):
        with pytest.raises(ExecError) as again:
            attempt()
        assert str(again.value) == str(first.value)  # same message, hint included
    # Another exec on the SAME master shares the cooldown.
    sibling = SSHExec(
        "user@box", control_dir=cm_dir, reconnect_cooldown_s=300.0, clock=clock
    )
    with pytest.raises(ExecError) as shared:
        sibling.run("sinfo")
    assert str(shared.value) == str(first.value)
    assert _dials(recorder) == []  # nothing but local `-O check`s
    assert recorder.calls

    clock.now += 2.0  # the window is over: the next operation really tries again
    with pytest.raises(ExecError):
        ex.ensure_master(interactive=False)
    assert len(_dials(recorder)) == 1


def test_cooldown_cleared_by_interactive_connect(recorder, cm_dir):
    """`backends check` connects interactively: it ignores the cooldown and,
    once connected, ends it."""
    clock = FakeClock()
    ex = SSHExec(
        "user@box", control_dir=cm_dir, reconnect_cooldown_s=300.0, clock=clock
    )
    recorder.behavior = _auth_rejected
    with pytest.raises(ExecError):
        ex.ensure_master(interactive=False)

    def interactive_ok(argv, kwargs):
        if "-tt" in argv:
            return subprocess.CompletedProcess(argv, 0)
        return _auth_rejected(argv, kwargs)

    recorder.behavior = interactive_ok
    recorder.calls.clear()
    ex.ensure_master(interactive=True)  # dials despite the cooldown
    assert any("-tt" in argv for argv in _dials(recorder))

    # The cooldown is gone: the next non-interactive failure dials again.
    recorder.behavior = _auth_rejected
    recorder.calls.clear()
    with pytest.raises(ExecError):
        ex.ensure_master(interactive=False)
    assert len(_dials(recorder)) == 1


def test_cooldown_bypassed_and_cleared_by_live_master(recorder, cm_dir):
    clock = FakeClock()
    ex = SSHExec(
        "user@box", control_dir=cm_dir, reconnect_cooldown_s=300.0, clock=clock
    )
    recorder.behavior = _auth_rejected
    with pytest.raises(ExecError):
        ex.ensure_master(interactive=False)

    recorder.behavior = None  # the master is back (e.g. re-established elsewhere)
    recorder.calls.clear()
    assert ex.run("squeue").ok
    assert len(_dials(recorder)) == 1  # the command itself ran

    # And the cooldown ended with it: a new failure dials again.
    recorder.behavior = _auth_rejected
    recorder.calls.clear()
    with pytest.raises(ExecError):
        ex.ensure_master(interactive=False)
    assert len(_dials(recorder)) == 1


def test_successful_reconnect_clears_shared_cooldown(recorder, cm_dir):
    """A successful non-interactive reconnect on the shared master — here by a
    sibling exec without a cooldown of its own, which always dials — ends the
    cooldown for every exec on that master."""
    clock = FakeClock()
    ex = SSHExec(
        "user@box", control_dir=cm_dir, reconnect_cooldown_s=300.0, clock=clock
    )
    plain = SSHExec("user@box", control_dir=cm_dir, clock=clock)
    recorder.behavior = _auth_rejected
    with pytest.raises(ExecError):
        ex.ensure_master(interactive=False)

    def reconnect_ok(argv, kwargs):
        if "-O" in argv:
            return subprocess.CompletedProcess(argv, 255, stdout="", stderr="")
        return subprocess.CompletedProcess(argv, 0)

    recorder.behavior = reconnect_ok
    clock.now += 1.0
    plain.ensure_master(interactive=False)  # the credential was renewed

    recorder.behavior = _auth_rejected
    recorder.calls.clear()
    with pytest.raises(ExecError):
        ex.ensure_master(interactive=False)
    assert len(_dials(recorder)) == 1  # not suppressed: the success cleared it


# --- put / get --------------------------------------------------------------------


def test_put_prefers_rsync_over_multiplexed_ssh(
    ex, recorder, cm_dir, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        "omnirun.execlayer.ssh.shutil.which", lambda name: "/usr/bin/rsync"
    )
    ex.put(tmp_path / "f.txt", "/remote/dir/f.txt")
    # first call: mkdir -p of the remote parent; second: rsync
    assert any("mkdir -p" in " ".join(argv) for argv, _ in recorder.calls[:-1])
    argv = recorder.last
    assert argv[0] == "rsync" and "-a" in argv
    ssh_cmd = argv[argv.index("-e") + 1]
    assert "BatchMode=yes" in ssh_cmd and f"ControlPath={cm_dir}/%C" in ssh_cmd
    assert argv[-1] == "user@box:/remote/dir/f.txt"


def test_put_falls_back_to_scp(recorder, cm_dir, monkeypatch, tmp_path):
    monkeypatch.setattr("omnirun.execlayer.ssh.shutil.which", lambda name: None)
    ex = SSHExec("user@box", port=2222, control_dir=cm_dir)
    ex.put(tmp_path / "d", "/remote/dir/d")
    argv = recorder.last
    assert argv[0] == "scp" and "-O" in argv and "-r" in argv
    assert argv[argv.index("-P") + 1] == "2222"  # scp spells the port -P
    assert "BatchMode=yes" in opt_pairs(argv)
    # scp must be told which ssh program to use (-S), or it invokes its
    # compiled-in ssh and bypasses a configured ssh_command / PATH wrapper.
    assert argv[argv.index("-S") + 1] == "ssh"


def test_get_dir_contents_semantics_rsync(ex, recorder, monkeypatch, tmp_path):
    monkeypatch.setattr(
        "omnirun.execlayer.ssh.shutil.which", lambda name: "/usr/bin/rsync"
    )
    dest = tmp_path / "out"
    ex.get("/j/outputs/", dest)
    argv = recorder.last
    assert argv[0] == "rsync"
    assert "user@box:/j/outputs/" in argv  # trailing slash preserved -> contents
    assert argv[-1] == str(dest)
    assert dest.is_dir()  # created for rsync to land in


def test_get_dir_contents_semantics_scp(ex, recorder, monkeypatch, tmp_path):
    monkeypatch.setattr("omnirun.execlayer.ssh.shutil.which", lambda name: None)
    ex.get("/j/outputs/", tmp_path / "out")
    argv = recorder.last
    assert argv[0] == "scp"
    assert "user@box:/j/outputs/." in argv  # dir/. == contents for scp
    assert argv[argv.index("-S") + 1] == "ssh"  # routes through the ssh program


def test_scp_uses_custom_ssh_command_program(recorder, cm_dir, monkeypatch, tmp_path):
    """A configured ``ssh_command`` (e.g. a PATH wrapper that supplies a host's
    password) must reach the scp fallback via ``-S`` — otherwise an rsync-less
    host silently bypasses it and every transfer fails on auth."""
    monkeypatch.setattr("omnirun.execlayer.ssh.shutil.which", lambda name: None)
    ex = SSHExec("user@box", control_dir=cm_dir, ssh_command=["/opt/uni/ssh-wrapper"])
    ex.get("/j/outputs/", tmp_path / "out")
    argv = recorder.last
    assert argv[0] == "scp"
    assert argv[argv.index("-S") + 1] == "/opt/uni/ssh-wrapper"


def test_get_single_file_creates_parents(ex, recorder, monkeypatch, tmp_path):
    monkeypatch.setattr(
        "omnirun.execlayer.ssh.shutil.which", lambda name: "/usr/bin/rsync"
    )
    dest = tmp_path / "deep" / "nested" / "f.txt"
    ex.get("/j/f.txt", dest)
    assert dest.parent.is_dir()


def test_transfer_failure_raises(ex, recorder, monkeypatch, tmp_path):
    monkeypatch.setattr(
        "omnirun.execlayer.ssh.shutil.which", lambda name: "/usr/bin/rsync"
    )

    def behavior(argv, kwargs):
        if argv[0] == "rsync":
            return subprocess.CompletedProcess(
                argv, 12, stdout="", stderr="rsync error"
            )
        return None

    recorder.behavior = behavior
    with pytest.raises(ExecError, match="rsync error"):
        ex.get("/j/f.txt", tmp_path / "f.txt")


# --- git integration -----------------------------------------------------------------


def test_git_url(ex):
    assert (
        ex.git_url("/scratch/omnirun/repos/x.git")
        == "ssh://user@box/scratch/omnirun/repos/x.git"
    )


def test_git_url_with_port(recorder, cm_dir):
    ex = SSHExec("user@box", port=2222, control_dir=cm_dir)
    assert ex.git_url("/r/x.git") == "ssh://user@box:2222/r/x.git"


def test_git_env_rides_the_master(ex, cm_dir):
    env = ex.git_env()
    cmd = env["GIT_SSH_COMMAND"]
    assert cmd.startswith("ssh ")
    assert "BatchMode=yes" in cmd
    assert "ControlMaster=auto" in cmd
    assert f"ControlPath={cm_dir}/%C" in cmd
    assert "ControlPersist=10m" in cmd


def test_describe(ex):
    assert ex.describe() == "ssh:user@box"


def test_constructor_defaults_control_dir_under_home(recorder, monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    ex = SSHExec("box")
    assert ex.control_dir == tmp_path / ".ssh" / "omnirun-cm"
