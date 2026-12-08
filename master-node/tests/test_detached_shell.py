"""The remote shells of ``lib.detached``, executed for real.

``test_detached.py`` asserts the *shape* of each command against a scripted
transport. That cannot tell whether the shell does what the shape suggests —
whether ``$!`` survives into a command substitution, whether the start time
is field 22 once the process name is skipped, whether ``other`` and ``live``
answer what they should. So here the commands run under ``/bin/sh`` in a
temporary directory, against real processes, and the questions are the ones
a container restart raises: a pid number handed to another process, a group
leader's number handed on, a directory another attempt launched into.

Linux only: the identity lives in ``/proc``. Each test stops what it started.
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from lib.detached import (
    ATTEMPT_FILE,
    IDENT_FILE,
    PGID_FILE,
    DetachedRun,
    LiveRunPresent,
    assert_no_live_run,
    inspect_dir,
    inspect_run,
)
from lib.transport.base import ExecResult

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux")
    or not Path("/proc/self/stat").exists()
    or shutil.which("setsid") is None,
    reason="needs Linux /proc and setsid",
)


class LocalShell:
    """A transport whose container is a directory on this machine."""

    def __init__(self, directory: Path):
        self.directory = directory

    def exec_command(self, command, timeout=None) -> ExecResult:
        done = subprocess.run(
            ["/bin/sh", "-c", command], capture_output=True, text=True,
            timeout=timeout, cwd=self.directory)
        return ExecResult(done.returncode, done.stdout, done.stderr)

    def open(self) -> None:
        pass

    def close(self) -> None:
        pass


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A zombie still answers kill -0; it is not running.
    stat = Path(f"/proc/{pid}/stat")
    try:
        return stat.read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (FileNotFoundError, IndexError):
        return False


@pytest.fixture
def shell(tmp_path):
    started: list[DetachedRun] = []

    def launch(attempt_id="attempt-A", command="sleep 60") -> DetachedRun:
        run = DetachedRun(
            LocalShell(tmp_path), remote_dir=str(tmp_path),
            poll_interval_sec=0.05, vanished_recheck_sec=0.05,
            attempt_id=attempt_id)
        run.launch(command)
        started.append(run)
        # The identity is written by the inner shell, after the pid read can
        # already have succeeded on a fast machine.
        for _ in range(100):
            if (tmp_path / IDENT_FILE).exists():
                break
            time.sleep(0.02)
        return run

    yield tmp_path, launch

    for run in started:
        if run.handle and alive(run.handle.pid):
            try:
                os.kill(run.handle.pid, 9)
            except ProcessLookupError:
                pass


def read(directory: Path, name: str) -> str:
    return (directory / name).read_text().strip()


def write(directory: Path, name: str, text: str) -> None:
    (directory / name).write_text(text + "\n")


class TestTheRecordsAreWritten:
    def test_the_identity_and_the_tag(self, shell):
        directory, launch = shell
        launch()

        boot, leader, command = read(directory, IDENT_FILE).split()
        assert boot == Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        assert leader.isdigit() and command.isdigit()
        assert read(directory, ATTEMPT_FILE) == "attempt-A"

    def test_a_live_run_reads_alive_everywhere(self, shell):
        directory, launch = shell
        run = launch()
        transport = LocalShell(directory)

        assert run.poll().alive and run.poll().attempt == "attempt-A"
        assert inspect_run(transport, run.handle.pid, remote_dir=str(directory)).alive
        assert inspect_dir(transport, remote_dir=str(directory)).alive
        with pytest.raises(LiveRunPresent):
            assert_no_live_run(transport, remote_dir=str(directory))

    def test_a_finished_run_reports_its_exit_code(self, shell):
        _, launch = shell
        run = launch(command="sh -c 'exit 3'")

        outcome = run.wait(timeout_sec=30)

        assert outcome.completed and outcome.exit_code == 3


class TestANumberThatChangedHands:
    """What a container restart does to the numbers in run.pid and run.pgid."""

    def test_a_pid_with_another_start_reads_dead(self, shell):
        directory, launch = shell
        run = launch()
        boot, leader, _ = read(directory, IDENT_FILE).split()
        write(directory, IDENT_FILE, f"{boot} {leader} 1")
        transport = LocalShell(directory)

        assert alive(run.handle.pid), "the process itself is fine"
        assert not run.poll().alive
        assert not inspect_run(transport, run.handle.pid, remote_dir=str(directory)).alive
        # And so it no longer blocks the next launch.
        assert_no_live_run(transport, remote_dir=str(directory))

    def test_another_boot_reads_dead(self, shell):
        directory, launch = shell
        run = launch()
        _, leader, command = read(directory, IDENT_FILE).split()
        write(directory, IDENT_FILE,
              f"00000000-0000-0000-0000-000000000000 {leader} {command}")

        assert not run.poll().alive

    def test_a_leader_number_now_naming_another_process_is_not_signalled(self, shell):
        directory, launch = shell
        run = launch()
        bystander = subprocess.Popen(["setsid", "sleep", "60"])
        try:
            time.sleep(0.1)
            # The leader's number, recorded with the leader's start time, now
            # names a process that started later: sshd, after a restart.
            write(directory, PGID_FILE, str(bystander.pid))

            stopped = run.terminate(grace_sec=1)

            assert alive(bystander.pid), "a process that is not ours was signalled"
            assert stopped and not alive(run.handle.pid)
        finally:
            bystander.kill()
            bystander.wait()

    def test_a_directory_without_identity_behaves_as_before(self, shell):
        directory, launch = shell
        run = launch()
        (directory / IDENT_FILE).unlink()

        assert run.poll().alive
        assert run.terminate(grace_sec=1) and not alive(run.handle.pid)


class TestADirectoryOfAnotherAttempt:
    def test_the_follower_stops_and_nothing_is_signalled(self, shell):
        directory, launch = shell
        run = launch()
        write(directory, ATTEMPT_FILE, "attempt-B")

        outcome = run.wait(timeout_sec=30)

        assert outcome.foreign and not outcome.completed
        assert run.terminate(grace_sec=1) is False
        assert alive(run.handle.pid)

    def test_its_own_directory_is_stopped(self, shell):
        _, launch = shell
        run = launch()

        assert run.terminate(grace_sec=1) and not alive(run.handle.pid)
