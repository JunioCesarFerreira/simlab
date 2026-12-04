"""Tests for running Cooja detached from the SSH channel.

The behaviours here were each derived from measuring the Cooja image, and each
one would be invisible in a unit test that only checked the happy path — so
the shape of the remote shell is asserted explicitly:

  * the launch must not block the channel (the subshell wrapper);
  * the PID recorded must be the work's, not ``$$``;
  * an empty PID must not read as alive;
  * a dropped connection is retried, never reported as a failed run;
  * the timeout stops the process instead of abandoning it.
"""
import pytest

from lib.detached import (
    ATTEMPT_FILE,
    EXIT_FILE,
    IDENT_FILE,
    OUT_FILE,
    PGID_FILE,
    PID_FILE,
    STATUS_PREFIX,
    DetachedRun,
    DetachedRunError,
    LaunchUnconfirmed,
    RunHandle,
    attempt_tag,
    build_dir_inspect_command,
    build_inspect_command,
    build_launch_command,
    build_live_check_command,
    build_poll_command,
    is_foreign,
    parse_inspect_output,
    parse_poll_output,
)
from lib.transport.base import ExecResult

REMOTE_DIR = "/opt/contiki-ng/tools/cooja"
JAVA = "/opt/java/openjdk/bin/java -jar build/libs/cooja.jar --no-gui simulation.csc"


def status(exit_code="-", alive=1, size=0, log="", attempt=None) -> str:
    line = f"{STATUS_PREFIX} {exit_code} {alive} {size}"
    if attempt is not None:
        line += f" {attempt}"
    return f"{line}\n{log}"


class FakeTransport:
    """Replays scripted results and records what was asked."""

    def __init__(self, results=None):
        self.commands: list[str] = []
        self.results = list(results or [])
        self.default = ExecResult(0, status(), "")
        self.opened = 0
        self.closed = 0
        self.fail_next = 0

    def exec_command(self, command, timeout=None) -> ExecResult:
        self.commands.append(command)
        if self.fail_next > 0:
            self.fail_next -= 1
            raise RuntimeError("channel closed")
        if self.results:
            nxt = self.results.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            return nxt
        return self.default

    def open(self):
        self.opened += 1

    def close(self):
        self.closed += 1


def build_run(transport, **kwargs) -> DetachedRun:
    return DetachedRun(
        transport,
        remote_dir=REMOTE_DIR,
        poll_interval_sec=0,
        sleep=lambda _s: None,
        clock=kwargs.pop("clock", None) or _steady_clock(),
        **kwargs,
    )


def _steady_clock():
    state = {"t": 0.0}

    def clock():
        state["t"] += 1.0
        return state["t"]

    return clock


# ── The launch shell ─────────────────────────────────────────────────────────

class TestLaunchCommand:
    def test_wraps_in_a_subshell_so_the_channel_can_close(self):
        command = build_launch_command(JAVA, remote_dir=REMOTE_DIR)
        # Measured: `setsid` alone leaves sshd holding the channel open until
        # the process exits, so the launch call blocked for the entire run.
        assert "( setsid /bin/sh -c " in command
        assert command.rstrip().endswith(f"echo {STATUS_PREFIX}-launched")
        assert "& ) &" in command

    def test_records_the_work_pid_not_the_shell(self):
        command = build_launch_command(JAVA, remote_dir=REMOTE_DIR)
        # The pid is `$!`, the backgrounded work itself — what a liveness
        # check asks about. An earlier version recorded `$$` here, which
        # under dash is inherited from the parent inside a subshell and so
        # named a process that had already exited.
        assert f"echo $! > {PID_FILE}" in command

    def test_records_the_process_group_separately(self):
        """The group is what a signal has to reach, and it is not the pid.

        `setsid` makes the supervising shell the leader of a new session and
        group, and the JVM's children belong to it. Verified on a container:
        the recorded pid is *not* the group leader, and `kill -TERM -<pid>`
        answers "No such process" while every child survives.
        """
        command = build_launch_command(JAVA, remote_dir=REMOTE_DIR)
        assert f"echo $$ > {PGID_FILE}" in command
        # Written before the work starts, so it is there for the first signal.
        assert command.index(PGID_FILE) < command.index(JAVA)

    def test_captures_the_exit_code(self):
        command = build_launch_command(JAVA, remote_dir=REMOTE_DIR)
        assert "wait $!" in command
        assert f"echo $? > {EXIT_FILE}" in command

    def test_clears_stale_bookkeeping_first(self):
        # A leftover exit file would make the first poll report the new run as
        # already finished.
        command = build_launch_command(JAVA, remote_dir=REMOTE_DIR)
        assert f"rm -f {OUT_FILE} {PID_FILE} {EXIT_FILE}" in command

    def test_detaches_from_the_sessions_streams(self):
        command = build_launch_command(JAVA, remote_dir=REMOTE_DIR)
        assert "< /dev/null > /dev/null 2>&1" in command

    def test_the_remote_dir_is_quoted(self):
        command = build_launch_command(JAVA, remote_dir="/opt/dir with space")
        assert "'/opt/dir with space'" in command

    def test_output_goes_to_a_file_not_the_channel(self):
        command = build_launch_command(JAVA, remote_dir=REMOTE_DIR)
        assert f"{JAVA} > {OUT_FILE} 2>&1 &" in command

    def test_the_attempt_is_written_before_anything_starts(self):
        """A pid of this launch is never visible without the attempt beside it."""
        command = build_launch_command(JAVA, remote_dir=REMOTE_DIR, attempt_id="a1b2")
        assert f"printf '%s\\n' a1b2 > {ATTEMPT_FILE} && " in command
        assert command.index(ATTEMPT_FILE + " &&") < command.index("setsid")

    def test_no_attempt_writes_no_tag(self):
        command = build_launch_command(JAVA, remote_dir=REMOTE_DIR)
        assert f"> {ATTEMPT_FILE}" not in command

    def test_the_previous_runs_records_are_removed_with_the_rest(self):
        command = build_launch_command(JAVA, remote_dir=REMOTE_DIR, attempt_id="a1")
        assert f"{PGID_FILE} {ATTEMPT_FILE} {IDENT_FILE} &&" in command

    def test_the_identity_is_recorded_before_the_pid(self):
        """Boot id and both start times, so a later look can tell this run's
        processes from whatever is later given the same numbers."""
        command = build_launch_command(JAVA, remote_dir=REMOTE_DIR)
        assert "/proc/sys/kernel/random/boot_id" in command
        assert "L=$(st $$); S=$(st $!)" in command
        assert command.index(f"> {IDENT_FILE}") < command.index(f"echo $! > {PID_FILE}")

    def test_the_inner_script_has_no_single_quote(self):
        # It travels inside shlex.quote's single quotes; one inside would be
        # escaped into `'"'"'`, which works but hides the script from review.
        command = build_launch_command(JAVA, remote_dir=REMOTE_DIR)
        assert "\\'" not in command and "'\"'\"'" not in command


# ── The poll shell ───────────────────────────────────────────────────────────

class TestPollCommand:
    def test_status_comes_before_the_log(self):
        command = build_poll_command(1, remote_dir=REMOTE_DIR)
        # Only the first line is parsed, so Cooja output can never be mistaken
        # for the status.
        assert command.index(f'echo "{STATUS_PREFIX}') < command.index("tail -c")

    def test_an_empty_pid_cannot_read_as_alive(self):
        command = build_poll_command(1, remote_dir=REMOTE_DIR)
        # `kill -0 ''` and `[ -d /proc/ ]` both succeed, which reported a dead
        # run as alive.
        assert '[ -n "$P" ]' in command
        assert '[ "$P" != - ]' in command

    def test_reads_the_log_from_the_given_offset(self):
        assert "tail -c +4096" in build_poll_command(4096, remote_dir=REMOTE_DIR)

    def test_the_chunk_is_bounded(self):
        # A burst of output must not be pulled into memory in one go.
        assert "head -c 1024" in build_poll_command(
            1, remote_dir=REMOTE_DIR, max_chunk=1024)

    def test_the_attempt_travels_in_the_status_line(self):
        command = build_poll_command(1, remote_dir=REMOTE_DIR)
        assert f"head -c 64 {ATTEMPT_FILE}" in command
        assert "tr -cd 'A-Za-z0-9_-'" in command
        assert '${N:-0} ${T:--}"' in command

    def test_alive_is_kill_0_unless_the_number_changed_hands(self):
        command = build_poll_command(1, remote_dir=REMOTE_DIR)
        assert 'live "$P" "$RC"' in command
        assert f"read RB RL RC < {IDENT_FILE}" in command


class TestInspectCommands:
    def test_the_start_is_compared_only_for_the_recorded_pid(self):
        """The recorded start belongs to run.pid's number, not to any pid."""
        command = build_inspect_command(4242, remote_dir=REMOTE_DIR)
        assert f'[ "$(cat {PID_FILE} 2>/dev/null)" = "$P" ] || RC=-' in command
        assert 'live "$P" "$RC"' in command

    @pytest.mark.parametrize("build", [
        lambda: build_inspect_command(4242, remote_dir=REMOTE_DIR),
        lambda: build_dir_inspect_command(remote_dir=REMOTE_DIR),
    ])
    def test_both_inspections_report_the_attempt(self, build):
        assert '${T:--}"' in build()

    def test_the_live_check_ignores_a_number_that_changed_hands(self):
        """After a container restart, sshd can hold the number run.pid names.
        Read as a live run, it held the worker for good."""
        assert 'live "$P" "$RC"' in build_live_check_command(remote_dir=REMOTE_DIR)

    def test_an_inspection_carries_the_attempt(self):
        state = parse_inspect_output(f"{STATUS_PREFIX} 0 0 12 a1b2\n")
        assert state.attempt == "a1b2" and state.finished and state.testlog_bytes == 12

    def test_an_older_answer_has_no_attempt(self):
        assert parse_inspect_output(f"{STATUS_PREFIX} 0 0 12\n").attempt is None


class TestAttemptTags:
    def test_a_uuid_hex_is_its_own_tag(self):
        assert attempt_tag("8f14e45fceea167a5a36dedd4bea2543") == \
            "8f14e45fceea167a5a36dedd4bea2543"

    def test_what_the_shell_would_strip_is_stripped_here_too(self):
        assert attempt_tag("a b;c$(d)") == "abcd"
        assert attempt_tag("") is None and attempt_tag(None) is None

    @pytest.mark.parametrize("recorded, expected, foreign", [
        ("a1", "a1", False),
        ("a2", "a1", True),
        (None, "a1", False),     # a directory written before tags existed
        ("a1", None, False),     # a caller with no attempt (synthetic)
    ])
    def test_only_a_different_recorded_tag_is_foreign(self, recorded, expected, foreign):
        assert is_foreign(recorded, expected) is foreign


class TestParsePoll:
    def test_running(self):
        progress = parse_poll_output(status(alive=1, size=10, log="hello"))
        assert progress.finished is False
        assert progress.alive is True
        assert progress.exit_code is None
        assert progress.output == "hello"
        assert progress.log_size == 10

    def test_finished_with_a_code(self):
        progress = parse_poll_output(status(exit_code="0", alive=0, size=5))
        assert progress.finished is True and progress.exit_code == 0

    def test_finished_with_a_failure_code(self):
        assert parse_poll_output(status(exit_code="137", alive=0)).exit_code == 137

    def test_gone_without_an_exit_code(self):
        progress = parse_poll_output(status(exit_code="-", alive=0))
        # Killed from outside, or the container restarted.
        assert progress.finished is False and progress.alive is False

    def test_a_non_numeric_exit_file_still_counts_as_finished(self):
        progress = parse_poll_output(status(exit_code="oops", alive=0))
        assert progress.finished is True and progress.exit_code is None

    def test_multiline_output_is_preserved(self):
        progress = parse_poll_output(status(log="a\nb\nc"))
        assert progress.output == "a\nb\nc"

    def test_garbage_is_refused_rather_than_guessed(self):
        with pytest.raises(DetachedRunError, match="unexpected status line"):
            parse_poll_output("bash: setsid: command not found\n")

    def test_the_attempt_is_read(self):
        assert parse_poll_output(status(attempt="a1b2")).attempt == "a1b2"

    def test_no_attempt_reads_as_none(self):
        assert parse_poll_output(status(attempt="-")).attempt is None
        # An answer from a shell composed before the field existed.
        assert parse_poll_output(status()).attempt is None


# ── Launching ────────────────────────────────────────────────────────────────

class TestLaunch:
    def test_reads_the_pid_back(self):
        transport = FakeTransport([
            ExecResult(0, f"{STATUS_PREFIX}-launched", ""),
            ExecResult(0, "4242\n", ""),
        ])
        handle = build_run(transport).launch(JAVA)
        assert handle == RunHandle(pid=4242, remote_dir=REMOTE_DIR)

    def test_waits_for_the_pid_file_to_appear(self):
        # The launch returns before the inner shell has necessarily written it.
        transport = FakeTransport([
            ExecResult(0, "launched", ""),
            ExecResult(0, "", ""),
            ExecResult(0, "", ""),
            ExecResult(0, "77\n", ""),
        ])
        assert build_run(transport).launch(JAVA).pid == 77

    def test_a_run_that_never_starts_is_reported(self):
        """No PID *and* nothing left running: an ordinary start-up failure."""
        transport = FakeTransport([ExecResult(0, "launched", "")])
        # The group file is written before the command, so its absence means
        # the inner shell never reached its first statement — the stop
        # command then reports `-gone`.
        transport.default = ExecResult(0, f"{STATUS_PREFIX}-gone", "")
        with pytest.raises(DetachedRunError, match="did not record a PID"):
            build_run(transport).launch(JAVA)

    def test_an_unreadable_pid_with_a_live_group_is_not_a_failed_start(self):
        """R05.4: "error while launching" is not evidence that nothing ran.

        The launch is two round trips. The second one failing says nothing
        about the first: the JVM may be running with nobody holding its pid.
        Reported as a plain failure, the container went back to the pool with
        a simulation on it — so this case is kept apart, and the caller
        quarantines the worker instead of releasing it.
        """
        transport = FakeTransport([ExecResult(0, "launched", "")])
        transport.default = ExecResult(0, f"{STATUS_PREFIX}-alive", "")
        with pytest.raises(LaunchUnconfirmed, match="may still be executing"):
            build_run(transport).launch(JAVA)

    def test_an_unreadable_pid_signals_the_group_before_giving_up(self):
        transport = FakeTransport([ExecResult(0, "launched", "")])
        transport.default = ExecResult(0, f"{STATUS_PREFIX}-gone", "")
        with pytest.raises(DetachedRunError):
            build_run(transport).launch(JAVA)

        # The group, not the pid: there is no pid, which is the whole problem.
        assert any(
            f"cat {PGID_FILE}" in c and "kill -TERM" in c
            for c in transport.commands
        ), transport.commands

    def test_a_pid_counts_only_beside_this_attempts_tag(self):
        """The launch runs in the background: a read that overtakes it finds
        the previous run's run.pid — dead — and recorded it as this run's."""
        transport = FakeTransport([
            ExecResult(0, "launched", ""),
            ExecResult(0, "77 old-attempt\n", ""),   # the previous run's
            ExecResult(0, "77 -\n", ""),             # removed, tag not yet written
            ExecResult(0, "4242 new-attempt\n", ""),
        ])
        run = build_run(transport, attempt_id="new-attempt")
        assert run.launch(JAVA).pid == 4242

    def test_without_an_attempt_any_pid_is_taken(self):
        transport = FakeTransport([
            ExecResult(0, "launched", ""), ExecResult(0, "77 whoever\n", "")])
        assert build_run(transport).launch(JAVA).pid == 77

    def test_an_untagged_directory_is_not_assumed_stopped(self):
        """No tag after the pid wait: the background launch may not have run
        yet, so nothing is assumed about it and the worker is held."""
        transport = FakeTransport([ExecResult(0, "launched", "")])
        transport.default = ExecResult(0, f"{STATUS_PREFIX}-unknown", "")
        with pytest.raises(LaunchUnconfirmed):
            build_run(transport, attempt_id="a1").launch(JAVA)
        stop = transport.commands[-1]
        assert '[ -z "$T" ]' in stop and '[ "$T" != a1 ]' in stop
        assert 'other "$G" "$RL"' in stop

    def test_a_failing_launch_surfaces_the_stderr(self):
        transport = FakeTransport([ExecResult(127, "", "setsid: not found")])
        with pytest.raises(DetachedRunError, match="setsid: not found"):
            build_run(transport).launch(JAVA)


# ── Following ────────────────────────────────────────────────────────────────

class TestWait:
    def _started(self, results) -> tuple[DetachedRun, FakeTransport]:
        transport = FakeTransport([
            ExecResult(0, "launched", ""), ExecResult(0, "100\n", ""), *results])
        run = build_run(transport)
        run.launch(JAVA)
        return run, transport

    def test_completes_and_reports_the_exit_code(self):
        run, _ = self._started([
            ExecResult(0, status(alive=1, log="working"), ""),
            ExecResult(0, status(exit_code="0", alive=0), ""),
        ])
        outcome = run.wait(timeout_sec=1000)
        assert outcome.completed is True and outcome.exit_code == 0

    def test_output_is_streamed_as_it_arrives(self):
        run, _ = self._started([
            ExecResult(0, status(log="first"), ""),
            ExecResult(0, status(log="second"), ""),
            ExecResult(0, status(exit_code="0", alive=0), ""),
        ])
        seen: list[str] = []
        run.wait(timeout_sec=1000, on_output=seen.append)
        # Chunk by chunk, preserving the live log the old implementation had.
        assert seen == ["first", "second"]

    def test_the_offset_advances_so_nothing_is_read_twice(self):
        run, transport = self._started([
            ExecResult(0, status(log="12345"), ""),
            ExecResult(0, status(exit_code="0", alive=0), ""),
        ])
        run.wait(timeout_sec=1000)
        polls = [c for c in transport.commands if "tail -c" in c]
        assert "tail -c +1 " in polls[0]
        assert "tail -c +6 " in polls[1]

    def test_a_disappeared_process_is_not_a_success(self):
        """Still a failure — but only once it has been confirmed."""
        gone = ExecResult(0, status(exit_code="-", alive=0), "")
        run, transport = self._started([gone, gone, gone])

        outcome = run.wait(timeout_sec=1000)

        assert outcome.completed is False
        assert "disappeared" in outcome.message
        assert "3 looks" in outcome.message

    def test_an_exit_code_arriving_late_is_not_a_failure(self):
        """The race that cost a completed simulation.

        ``kill -0`` succeeds for a zombie, so the pid stops existing exactly
        when the supervising shell reaps it in ``wait $!`` — and the exit file
        is written just after. For a few milliseconds a *successful* finish is
        indistinguishable from a process that vanished, and the first look was
        taken as final. Measured on a real container: 4 of 25 one-second runs
        passed through that state.
        """
        run, _ = self._started([
            ExecResult(0, status(exit_code="-", alive=0), ""),   # reaped
            ExecResult(0, status(exit_code="0", alive=0), ""),   # exit code lands
        ])

        outcome = run.wait(timeout_sec=1000)

        assert outcome.completed is True
        assert outcome.exit_code == 0

    def test_a_late_non_zero_exit_code_is_still_reported(self):
        run, _ = self._started([
            ExecResult(0, status(exit_code="-", alive=0), ""),
            ExecResult(0, status(exit_code="137", alive=0), ""),
        ])

        outcome = run.wait(timeout_sec=1000)

        assert outcome.completed is True and outcome.exit_code == 137

    def test_output_written_just_before_the_end_is_not_lost(self):
        run, _ = self._started([
            ExecResult(0, status(exit_code="-", alive=0, log="12345"), ""),
            ExecResult(0, status(exit_code="0", alive=0), ""),
        ])
        seen: list[str] = []

        run.wait(timeout_sec=1000, on_output=seen.append)

        assert seen == ["12345"]

    def test_a_process_that_recovers_resets_the_count(self):
        # Only *consecutive* sightings count: anything else would accumulate
        # across a long run and fail it for no reason.
        run, _ = self._started([
            ExecResult(0, status(exit_code="-", alive=0), ""),
            ExecResult(0, status(alive=1), ""),
            ExecResult(0, status(exit_code="-", alive=0), ""),
            ExecResult(0, status(alive=1), ""),
            ExecResult(0, status(exit_code="0", alive=0), ""),
        ])

        outcome = run.wait(timeout_sec=1000)

        assert outcome.completed is True

    def test_one_look_is_allowed_for_a_caller_that_wants_it(self):
        transport = FakeTransport([
            ExecResult(0, "launched", ""), ExecResult(0, "100\n", ""),
            ExecResult(0, status(exit_code="-", alive=0), ""),
        ])
        run = build_run(transport, vanished_confirmations=1)
        run.launch(JAVA)

        outcome = run.wait(timeout_sec=1000)

        assert outcome.completed is False

    def test_a_directory_taken_by_another_attempt_ends_the_following(self):
        """Its exit code and testlog would otherwise be read as this run's."""
        transport = FakeTransport([
            ExecResult(0, "launched", ""), ExecResult(0, "100 mine\n", ""),
            ExecResult(0, status(alive=1, attempt="mine", log="ours"), ""),
            ExecResult(0, status(exit_code="0", alive=0, attempt="theirs",
                                 log="theirs"), ""),
        ])
        run = build_run(transport, attempt_id="mine")
        run.launch(JAVA)
        seen: list[str] = []

        outcome = run.wait(timeout_sec=1000, on_output=seen.append)

        assert outcome.foreign is True and outcome.completed is False
        assert "theirs" in outcome.message
        # Their log is not relayed as ours, and nothing was signalled.
        assert seen == ["ours"]
        assert not any("kill -TERM" in c for c in transport.commands)

    def test_an_untagged_answer_is_followed_as_before(self):
        transport = FakeTransport([
            ExecResult(0, "launched", ""), ExecResult(0, "100 mine\n", ""),
            ExecResult(0, status(exit_code="0", alive=0), ""),
        ])
        run = build_run(transport, attempt_id="mine")
        run.launch(JAVA)

        assert run.wait(timeout_sec=1000).completed is True

    def test_waiting_before_launching_is_refused(self):
        with pytest.raises(DetachedRunError, match="nothing has been launched"):
            build_run(FakeTransport()).wait(timeout_sec=10)


class TestReconnection:
    def test_a_dropped_connection_is_retried_not_failed(self):
        transport = FakeTransport([
            ExecResult(0, "launched", ""), ExecResult(0, "100\n", ""),
            RuntimeError("channel closed"),
            ExecResult(0, status(exit_code="0", alive=0), ""),
        ])
        run = build_run(transport)
        run.launch(JAVA)

        outcome = run.wait(timeout_sec=1000)

        # The run is detached, so losing the connection says nothing about it.
        assert outcome.completed is True
        assert outcome.lost_contact is False
        assert transport.closed >= 1 and transport.opened >= 1

    def test_several_drops_in_a_row_are_tolerated(self):
        transport = FakeTransport([
            ExecResult(0, "launched", ""), ExecResult(0, "100\n", ""),
            RuntimeError("drop 1"), RuntimeError("drop 2"), RuntimeError("drop 3"),
            ExecResult(0, status(exit_code="0", alive=0), ""),
        ])
        run = build_run(transport)
        run.launch(JAVA)
        assert run.wait(timeout_sec=1000).completed is True

    def test_output_already_read_is_not_re_delivered_after_a_drop(self):
        transport = FakeTransport([
            ExecResult(0, "launched", ""), ExecResult(0, "100\n", ""),
            ExecResult(0, status(log="abc"), ""),
            RuntimeError("drop"),
            ExecResult(0, status(log="def"), ""),
            ExecResult(0, status(exit_code="0", alive=0), ""),
        ])
        run = build_run(transport)
        run.launch(JAVA)
        seen: list[str] = []
        run.wait(timeout_sec=1000, on_output=seen.append)
        assert seen == ["abc", "def"]


class TestTimeout:
    def test_the_timeout_stops_the_run(self):
        transport = FakeTransport([
            ExecResult(0, "launched", ""), ExecResult(0, "100\n", "")])
        transport.default = ExecResult(0, status(alive=1), "")
        run = build_run(transport)
        run.launch(JAVA)

        outcome = run.wait(timeout_sec=3)

        assert outcome.timed_out is True and outcome.completed is False
        # Abandoning it would leave a JVM holding the container's resources.
        assert any("kill -KILL" in c for c in transport.commands)

    def test_the_timeout_applies_while_disconnected(self):
        # Otherwise an unreachable host would hold a container indefinitely.
        transport = FakeTransport([
            ExecResult(0, "launched", ""), ExecResult(0, "100\n", "")])
        run = build_run(transport)
        run.launch(JAVA)
        transport.fail_next = 100

        outcome = run.wait(timeout_sec=4)

        assert outcome.timed_out is True
        assert outcome.lost_contact is True

    def test_no_timeout_means_no_deadline(self):
        transport = FakeTransport([
            ExecResult(0, "launched", ""), ExecResult(0, "100\n", ""),
            ExecResult(0, status(alive=1), ""),
            ExecResult(0, status(exit_code="0", alive=0), ""),
        ])
        run = build_run(transport)
        run.launch(JAVA)
        # SIM_TIMEOUT_SEC=0 has always meant "do not time out".
        assert run.wait(timeout_sec=None).completed is True


GONE = f"{STATUS_PREFIX}-gone"
STILL_ALIVE = f"{STATUS_PREFIX}-alive"


class TestTerminate:
    def _launched(self, *after) -> tuple:
        transport = FakeTransport([
            ExecResult(0, "launched", ""), ExecResult(0, "4242\n", ""), *after])
        run = build_run(transport)
        run.launch(JAVA)
        return run, transport

    def test_signals_the_recorded_group_then_insists(self):
        run, transport = self._launched(ExecResult(0, GONE, ""))

        assert run.terminate(grace_sec=1) is True

        command = transport.commands[-1]
        # The group read from the file, because the JVM's children belong to
        # it. Signalling the pid as a group reaches nothing at all.
        assert f"cat {PGID_FILE}" in command
        assert 'kill -TERM -"$G"' in command
        assert 'kill -KILL -"$G"' in command

    def test_the_pid_is_the_fallback_for_an_older_run(self):
        # A run launched before run.pgid existed, adopted after a restart.
        run, transport = self._launched(ExecResult(0, GONE, ""))
        run.terminate(grace_sec=1)

        command = transport.commands[-1]
        assert "P=4242" in command
        assert '[ -n "$G" ] || G=$P' in command
        assert 'kill -TERM "$P"' in command

    def test_a_number_that_changed_hands_is_not_signalled(self):
        """After a container restart the recorded numbers are handed out again.

        A leader or a pid whose recorded start time no longer matches is
        dropped from the signals: `other` decides it, before any `kill`.
        """
        run, transport = self._launched(ExecResult(0, GONE, ""))
        run.terminate(grace_sec=1)

        command = transport.commands[-1]
        assert 'other "$G" "$RL"' in command and 'other "$P" "$RC"' in command
        assert command.index('other "$G"') < command.index("kill -TERM")
        # The start recorded is the pid in run.pid's; another number has none.
        assert f'[ "$(cat {PID_FILE} 2>/dev/null)" = "$P" ] || RC=-' in command

    def test_a_directory_of_another_attempt_is_not_stopped(self):
        transport = FakeTransport([
            ExecResult(0, "launched", ""), ExecResult(0, "4242 attempt-A\n", ""),
            ExecResult(0, f"{STATUS_PREFIX}-foreign", "")])
        run = build_run(transport, attempt_id="attempt-A")
        run.launch(JAVA)

        assert run.terminate(grace_sec=1) is False
        command = transport.commands[-1]
        assert f'[ "$T" != attempt-A ]' in command
        assert command.index("$T") < command.index("kill -TERM")

    def test_something_left_alive_is_not_a_success(self):
        """The old version reported success whenever the command executed.

        A caller could not tell "stopped" from "tried to stop", and the
        container went back to the pool either way — with a JVM still on it.
        """
        run, _ = self._launched(ExecResult(0, STILL_ALIVE, ""))

        assert run.terminate(grace_sec=1) is False

    def test_an_unreadable_answer_is_not_a_success(self):
        run, _ = self._launched(ExecResult(0, "", ""))
        assert run.terminate(grace_sec=1) is False

    def test_terminating_nothing_is_a_no_op(self):
        assert build_run(FakeTransport()).terminate() is False

    def test_a_failure_to_stop_is_reported_not_raised(self):
        transport = FakeTransport([
            ExecResult(0, "launched", ""), ExecResult(0, "1\n", "")])
        run = build_run(transport)
        run.launch(JAVA)
        transport.fail_next = 1
        assert run.terminate() is False
