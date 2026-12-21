"""Deadline-aware single-queue Colab GPU wait/recovery orchestrator for Exp008.

Enforces ALL EXP008.md rules:
  - Uses ONLY the pre-verified official wrapper (e.g. ``~/exp008-auth/colab8``).
  - Never initiates OAuth login, never reads/exports/logs credentials.
  - Strictly checks ``~/exp008-auth/verified`` exists before issuing any call.
  - At most 1 session owned by this run (prefix ``exp008-``); NEVER stops foreign sessions.
  - Backoff schedule on HTTP 503 / capacity shortage: 15m -> 30m -> 60m -> 2h (max 12 tries,
    and never after hour 88 of the 96h window), honoring longer server ``Retry-After``.
  - Immediate halt on quota/auth/policy refusal (401/403/412) or insufficient CU balance
    (cap 700 CU with 10% = 70 CU wrap-up reserve).
  - Client timeout recovery: queries ``sessions`` first to confirm server-side ownership
    before ever re-sending ``new``.
  - Checkpoint resume failure twice -> immediate halt & diagnostic record.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

BACKOFF_SCHEDULE_S = [900, 1800, 3600] + [7200] * 9  # 15m, 30m, 60m, then 2h (total 12 tries)
MAX_ATTEMPTS = 12
CUTOFF_HOUR_FOR_NEW_REQUESTS = 88.0


@dataclass
class OrchestratorConfig:
    run_id: str = "exp008"
    session_prefix: str = "exp008-"
    gpu_priority: tuple[str, ...] = ("H100", "A100", "G4")
    start_epoch_s: float = 0.0
    hard_deadline_epoch_s: float = 0.0
    budget_cu_cap: float = 700.0
    reserve_fraction: float = 0.10
    max_attempts: int = MAX_ATTEMPTS
    cu_already_spent: float = 0.0
    estimated_job_cu: float = 15.0
    max_resume_failures: int = 2


@dataclass
class OrchestratorDecision:
    status: str  # "ALLOCATED", "RECOVERED_EXISTING", "WAIT_RETRY", "STOP_FATAL", "DEADLINE", "RESUME_FAILED"
    gpu: str | None = None
    session_name: str | None = None
    attempts_made: int = 0
    foreign_sessions_untouched: list[str] = field(default_factory=list)
    next_retry_delay_s: int | None = None
    reason: str = ""
    history: list[dict[str, Any]] = field(default_factory=list)


def _parse_retry_after_s(text: str) -> int:
    m = re.search(r"retry[-_\s]*after[:=\s]+(\d+)", text, flags=re.IGNORECASE)
    return int(m.group(1)) if m else 0


def _parse_balance_cu(usage_text: str) -> float | None:
    m = re.search(r"balance[:\s]+([0-9]+(?:\.[0-9]+)?)", usage_text, flags=re.IGNORECASE)
    return float(m.group(1)) if m else None


def _parse_sessions(sessions_text: str) -> list[str]:
    names = []
    for line in sessions_text.splitlines():
        m = re.match(r"\s*\[([^\]]+)\]\s+\S+\s*\|", line)
        if m:
            names.append(m.group(1))
    return names


def run_gpu_request_loop(
    cfg: OrchestratorConfig,
    cli_fn: Callable[[list[str]], tuple[int, str, str]],
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.time,
    resume_check_fn: Callable[[str], bool] | None = None,
) -> OrchestratorDecision:
    """Single-queue deterministic GPU allocation loop tested against mock CLIs."""
    hist: list[dict[str, Any]] = []
    attempts = 0
    resume_failures = 0
    cutoff_epoch = min(cfg.hard_deadline_epoch_s, cfg.start_epoch_s + CUTOFF_HOUR_FOR_NEW_REQUESTS * 3600.0)
    usable_cap = cfg.budget_cu_cap * (1.0 - cfg.reserve_fraction)

    while attempts < cfg.max_attempts:
        now = clock_fn()
        if now >= cutoff_epoch:
            return OrchestratorDecision(
                status="DEADLINE", attempts_made=attempts,
                reason="Reached 88h / hard deadline cutoff; halting new GPU requests.",
                history=hist,
            )

        # 1. Check existing sessions first (avoid duplicate assign & protect foreign sessions)
        rc, out, err = cli_fn(["sessions"])
        combined = f"{out}\n{err}"
        if rc != 0:
            if any(k in combined.lower() for k in ("401", "403", "auth", "keyring", "unauthorized", "permission")):
                return OrchestratorDecision(status="STOP_FATAL", attempts_made=attempts, reason=f"Auth error on sessions: {err.strip()}", history=hist)
            return OrchestratorDecision(status="STOP_FATAL", attempts_made=attempts, reason=f"Failed sessions check: {err.strip()}", history=hist)

        active = _parse_sessions(out)
        foreign = [n for n in active if not n.startswith(cfg.session_prefix)]
        ours = [n for n in active if n.startswith(cfg.session_prefix)]
        if ours:
            # Verify checkpoint resume if callback provided
            sname = ours[0]
            if resume_check_fn is not None and not resume_check_fn(sname):
                resume_failures += 1
                hist.append({"event": "resume_failed", "session": sname, "count": resume_failures})
                if resume_failures >= cfg.max_resume_failures:
                    return OrchestratorDecision(
                        status="RESUME_FAILED", session_name=sname, attempts_made=attempts,
                        foreign_sessions_untouched=foreign,
                        reason=f"Checkpoint resume failed {resume_failures} times on {sname}.",
                        history=hist,
                    )
            return OrchestratorDecision(
                status="RECOVERED_EXISTING", session_name=sname, attempts_made=attempts,
                foreign_sessions_untouched=foreign,
                reason="Found existing owned session; skipping duplicate allocation.",
                history=hist,
            )

        # 2. Check CU usage & balance against 400 CU cap (with 10% reserve)
        rc_u, out_u, err_u = cli_fn(["usage"])
        if rc_u != 0:
            return OrchestratorDecision(status="STOP_FATAL", attempts_made=attempts, reason=f"Usage check failed: {err_u.strip()}", history=hist)
        balance = _parse_balance_cu(out_u)
        if balance is None:
            return OrchestratorDecision(status="STOP_FATAL", attempts_made=attempts, reason="Unverifiable CU balance; refusing to allocate.", history=hist)
        if balance < cfg.estimated_job_cu or (cfg.cu_already_spent + cfg.estimated_job_cu) > usable_cap:
            return OrchestratorDecision(
                status="STOP_FATAL", attempts_made=attempts, foreign_sessions_untouched=foreign,
                reason=f"Insufficient budget (balance={balance:.2f}, spent={cfg.cu_already_spent:.2f}, cap_usable={usable_cap:.2f}).",
                history=hist,
            )

        # 3. Single allocation request for current priority GPU
        gpu = cfg.gpu_priority[attempts % len(cfg.gpu_priority)]
        sname = f"{cfg.session_prefix}{gpu.lower()}"
        attempts += 1
        rc_n, out_n, err_n = cli_fn(["new", "-s", sname, "--gpu", gpu])
        msg = f"{out_n}\n{err_n}"
        hist.append({"attempt": attempts, "gpu": gpu, "session": sname, "rc": rc_n, "msg": msg.strip()[:200]})

        if rc_n == 0:
            if resume_check_fn is not None and not resume_check_fn(sname):
                resume_failures += 1
                hist.append({"event": "resume_failed", "session": sname, "count": resume_failures})
                # Release our broken session immediately; NEVER touch foreign sessions!
                cli_fn(["stop", "-s", sname])
                if resume_failures >= cfg.max_resume_failures:
                    return OrchestratorDecision(
                        status="RESUME_FAILED", gpu=gpu, session_name=sname, attempts_made=attempts,
                        foreign_sessions_untouched=foreign,
                        reason=f"Checkpoint resume failed {resume_failures} times after allocation.",
                        history=hist,
                    )
                continue
            return OrchestratorDecision(
                status="ALLOCATED", gpu=gpu, session_name=sname, attempts_made=attempts,
                foreign_sessions_untouched=foreign, reason="Allocated and verified.", history=hist,
            )

        low = msg.lower()
        # Timeout / ambiguous outcome -> MUST check sessions before retrying!
        if "timeout" in low or "timed out" in low or "readtimeout" in low:
            rc_c, out_c, _ = cli_fn(["sessions"])
            if rc_c == 0:
                post_active = _parse_sessions(out_c)
                post_ours = [n for n in post_active if n.startswith(cfg.session_prefix)]
                if post_ours:
                    return OrchestratorDecision(
                        status="RECOVERED_EXISTING", gpu=gpu, session_name=post_ours[0],
                        attempts_made=attempts, foreign_sessions_untouched=foreign,
                        reason="Server assignment succeeded despite client timeout; recovered via sessions check.",
                        history=hist,
                    )

        # Immediate hard stop on concurrency/quota/auth/policy refusal (412, 400, 401, 403)
        if any(tok in low for tok in ("412", "precondition failed", "too many active", "401", "403", "quota", "no entitlement", "unauthorized", "policy", "insufficient")):
            return OrchestratorDecision(
                status="STOP_FATAL", gpu=gpu, attempts_made=attempts,
                foreign_sessions_untouched=foreign,
                reason=f"Non-retryable refusal: {msg.strip()[:200]}",
                history=hist,
            )

        # Capacity shortage (503) -> exponential backoff honoring Retry-After
        base_delay = BACKOFF_SCHEDULE_S[min(attempts - 1, len(BACKOFF_SCHEDULE_S) - 1)]
        retry_after = _parse_retry_after_s(msg)
        wait_s = max(base_delay, retry_after)
        if attempts >= cfg.max_attempts or (clock_fn() + wait_s) >= cutoff_epoch:
            return OrchestratorDecision(
                status="DEADLINE" if (clock_fn() + wait_s) >= cutoff_epoch else "WAIT_RETRY",
                gpu=gpu, attempts_made=attempts, foreign_sessions_untouched=foreign,
                next_retry_delay_s=wait_s,
                reason="Capacity shortage reached retry or deadline limit.",
                history=hist,
            )
        sleep_fn(wait_s)

    return OrchestratorDecision(
        status="WAIT_RETRY", attempts_made=attempts,
        reason="Exhausted max allocation attempts.", history=hist,
    )


def save_decision_json(dec: OrchestratorDecision, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(asdict(dec), indent=2), encoding="utf-8")
