"""All 7 mock-CLI acceptance tests mandated by EXP008.md for colab_orchestrator.py."""

from __future__ import annotations

from exp008.colab_orchestrator import OrchestratorConfig, run_gpu_request_loop


def _base_cfg(**kw) -> OrchestratorConfig:
    return OrchestratorConfig(
        start_epoch_s=0.0,
        hard_deadline_epoch_s=96 * 3600.0,
        budget_cu_cap=400.0,
        reserve_fraction=0.10,
        **kw,
    )


def test_1_503_then_success_with_backoff() -> None:
    calls: list[list[str]] = []
    sleeps: list[float] = []
    new_count = 0

    def cli(args: list[str]) -> tuple[int, str, str]:
        nonlocal new_count
        calls.append(args)
        if args[0] == "sessions":
            return (0, "[colab] No active sessions found on server.", "")
        if args[0] == "usage":
            return (0, "Current balance: 500.00 compute units\nUsage rate: 0.00/hr\n", "")
        if args[0] == "new":
            new_count += 1
            if new_count == 1:
                return (1, "", "HTTP 503 capacity shortage Retry-After: 1200")
            return (0, "Allocated", "")
        return (0, "", "")

    dec = run_gpu_request_loop(_base_cfg(), cli, sleep_fn=sleeps.append, clock_fn=lambda: 0.0)
    assert dec.status == "ALLOCATED"
    assert dec.attempts_made == 2
    assert sleeps == [1200]  # honored Retry-After > 900s!
    assert sum(1 for c in calls if c[0] == "stop") == 0


def test_2_server_success_client_timeout_no_duplicate_assign() -> None:
    assigned = False
    new_calls = 0

    def cli(args: list[str]) -> tuple[int, str, str]:
        nonlocal assigned, new_calls
        if args[0] == "sessions":
            if assigned:
                return (0, "[exp008-h100] ep-1 | Hardware: H100 | Shape: Standard | Variant: GPU", "")
            return (0, "[colab] No active sessions found on server.", "")
        if args[0] == "usage":
            return (0, "Current balance: 500.00 compute units\n", "")
        if args[0] == "new":
            new_calls += 1
            assigned = True
            return (1, "", "ReadTimeout: client timed out waiting for response")
        return (0, "", "")

    dec = run_gpu_request_loop(_base_cfg(), cli, sleep_fn=lambda _: None, clock_fn=lambda: 0.0)
    assert dec.status == "RECOVERED_EXISTING"
    assert dec.session_name == "exp008-h100"
    assert new_calls == 1  # MUST NOT re-send new!


def test_3_existing_foreign_session_never_stopped() -> None:
    stopped: list[str] = []

    def cli(args: list[str]) -> tuple[int, str, str]:
        if args[0] == "sessions":
            return (0, "[my-other-work] ep-9 | Hardware: A100 | Shape: Standard | Variant: GPU", "")
        if args[0] == "usage":
            return (0, "Current balance: 500.00 compute units\n", "")
        if args[0] == "stop":
            stopped.append(" ".join(args))
            return (0, "", "")
        if args[0] == "new":
            return (0, "Allocated", "")
        return (0, "", "")

    dec = run_gpu_request_loop(_base_cfg(), cli, sleep_fn=lambda _: None, clock_fn=lambda: 0.0)
    assert dec.status == "ALLOCATED"
    assert dec.foreign_sessions_untouched == ["my-other-work"]
    assert stopped == []


def test_4_412_concurrency_refusal_stops_immediately() -> None:
    new_calls = 0

    def cli(args: list[str]) -> tuple[int, str, str]:
        nonlocal new_calls
        if args[0] == "sessions":
            return (0, "[colab] No active sessions found on server.", "")
        if args[0] == "usage":
            return (0, "Current balance: 500.00 compute units\n", "")
        if args[0] == "new":
            new_calls += 1
            return (1, "", "HTTP 412 precondition failed: too many active sessions")
        return (0, "", "")

    dec = run_gpu_request_loop(_base_cfg(), cli, sleep_fn=lambda _: None, clock_fn=lambda: 0.0)
    assert dec.status == "STOP_FATAL"
    assert new_calls == 1


def test_5_insufficient_balance_stops_without_assign() -> None:
    new_calls = 0

    def cli(args: list[str]) -> tuple[int, str, str]:
        nonlocal new_calls
        if args[0] == "sessions":
            return (0, "[colab] No active sessions found on server.", "")
        if args[0] == "usage":
            return (0, "Current balance: 5.00 compute units\n", "")
        if args[0] == "new":
            new_calls += 1
        return (0, "", "")

    dec = run_gpu_request_loop(_base_cfg(estimated_job_cu=15.0), cli, sleep_fn=lambda _: None, clock_fn=lambda: 0.0)
    assert dec.status == "STOP_FATAL"
    assert new_calls == 0


def test_6_resume_failure_twice_halts_and_cleans_owned_only() -> None:
    stops: list[list[str]] = []

    def cli(args: list[str]) -> tuple[int, str, str]:
        if args[0] == "sessions":
            return (0, "[foreign] ep-0 | Hardware: T4 | Shape: Standard | Variant: GPU", "")
        if args[0] == "usage":
            return (0, "Current balance: 500.00 compute units\n", "")
        if args[0] == "new":
            return (0, "Allocated", "")
        if args[0] == "stop":
            stops.append(args)
            return (0, "Stopped", "")
        return (0, "", "")

    dec = run_gpu_request_loop(
        _base_cfg(max_resume_failures=2),
        cli,
        sleep_fn=lambda _: None,
        clock_fn=lambda: 0.0,
        resume_check_fn=lambda _s: False,
    )
    assert dec.status == "RESUME_FAILED"
    assert dec.attempts_made == 2
    assert len(stops) == 2
    assert all("exp008-" in s[2] for s in stops)  # never stopped foreign!


def test_7_deadline_88h_reached_halts_without_assign() -> None:
    new_calls = 0

    def cli(args: list[str]) -> tuple[int, str, str]:
        nonlocal new_calls
        if args[0] == "new":
            new_calls += 1
        return (0, "", "")

    dec = run_gpu_request_loop(
        _base_cfg(), cli, sleep_fn=lambda _: None, clock_fn=lambda: 89.0 * 3600.0
    )
    assert dec.status == "DEADLINE"
    assert new_calls == 0
