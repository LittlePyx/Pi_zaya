from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]

TIER_ALIASES: dict[str, str] = {
    "tier1": "tier1",
    "pr": "tier1",
    "pr-fast": "tier1",
    "fast": "tier1",
    "tier2": "tier2",
    "rc": "tier2",
    "rc-full": "tier2",
    "full": "tier2",
}

TIER1_PYTEST_TARGETS: tuple[str, ...] = (
    "tests/unit/test_agent_planner.py",
    "tests/unit/test_agent_scope.py",
    "tests/unit/test_agent_answer_runtime_e2e.py",
    "tests/unit/test_prefs_atomic_concurrency.py",
    "tests/unit/test_sqlite_maintenance.py",
    "tests/unit/test_generation_rate_limit.py",
    "tests/unit/test_evidence_funnel_and_tiered_gates.py",
    "tests/unit/test_fullstack_phase4_enhancements.py",
    "tests/unit/test_fullstack_phase5_enhancements.py",
)


@dataclass(frozen=True)
class GateStep:
    name: str
    description: str
    command: tuple[str, ...]
    cwd: str


def normalize_tier(value: str) -> str:
    key = str(value or "").strip().lower()
    if key not in TIER_ALIASES:
        allowed = ", ".join(sorted(TIER_ALIASES))
        raise ValueError(f"Unsupported tier '{value}'. Choose one of: {allowed}")
    return TIER_ALIASES[key]


def _resolve_npm_executable() -> str:
    for candidate in ("npm.cmd", "npm"):
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    return "npm"


def get_tier_steps(
    tier: str,
    *,
    python_executable: str | None = None,
    npm_executable: str | None = None,
    root: Path = ROOT,
) -> list[GateStep]:
    canonical = normalize_tier(tier)
    py = python_executable or sys.executable
    npm = npm_executable or _resolve_npm_executable()
    repo_cwd = str(root)
    web_cwd = str(root / "web")

    common_static: list[GateStep] = [
        GateStep(
            name="architecture_budgets",
            description="Enforce oversized-file line ratchet across backend and frontend.",
            command=(py, "tools/check_architecture_budgets.py"),
            cwd=repo_cwd,
        ),
        GateStep(
            name="ruff_lint",
            description="Run Ruff static lint checks across Python modules and tools.",
            command=(py, "-m", "ruff", "check", "."),
            cwd=repo_cwd,
        ),
        GateStep(
            name="research_agent_golden",
            description="Validate Research Agent golden intent & tool-plan dataset.",
            command=(py, "tools/research_qa/validate_research_agent_golden.py"),
            cwd=repo_cwd,
        ),
    ]

    if canonical == "tier1":
        return [
            *common_static,
            GateStep(
                name="core_backend_contracts",
                description=(
                    "Run fast high-signal unit contracts (intent/scope, answer runtime, "
                    "atomic prefs, SQLite maintenance, rate limiter, evidence funnel)."
                ),
                command=(py, "-m", "pytest", "-q", *TIER1_PYTEST_TARGETS),
                cwd=repo_cwd,
            ),
        ]

    return [
        *common_static,
        GateStep(
            name="backend_unit_and_sanity",
            description="Run full backend unit and sanity test suites.",
            command=(py, "-m", "pytest", "-q", "tests/unit", "tests/sanity"),
            cwd=repo_cwd,
        ),
        GateStep(
            name="frontend_lint",
            description="Run ESLint across web/src and Playwright specs.",
            command=(npm, "run", "lint"),
            cwd=web_cwd,
        ),
        GateStep(
            name="frontend_build",
            description="Run TypeScript project references build and Vite production bundle.",
            command=(npm, "run", "build"),
            cwd=web_cwd,
        ),
        GateStep(
            name="playwright_smoke",
            description="Run full Playwright smoke E2E regression gate.",
            command=(npm, "run", "test:e2e:smoke"),
            cwd=web_cwd,
        ),
        GateStep(
            name="playwright_core",
            description="Run full Playwright core E2E regression gate (including citation shelf & reader).",
            command=(npm, "run", "test:e2e:core"),
            cwd=web_cwd,
        ),
        GateStep(
            name="playwright_public_surface",
            description="Verify internal-only routes/surfaces remain hidden on ordinary builds.",
            command=(npm, "run", "test:e2e:public-surface"),
            cwd=web_cwd,
        ),
    ]


def run_tier(
    tier: str,
    *,
    dry_run: bool = False,
    keep_going: bool = False,
    python_executable: str | None = None,
    npm_executable: str | None = None,
    root: Path = ROOT,
) -> dict[str, Any]:
    canonical = normalize_tier(tier)
    steps = get_tier_steps(
        canonical,
        python_executable=python_executable,
        npm_executable=npm_executable,
        root=root,
    )
    started_all = time.perf_counter()
    results: list[dict[str, Any]] = []
    overall_ok = True

    for step in steps:
        if dry_run:
            results.append(
                {
                    **asdict(step),
                    "command": list(step.command),
                    "status": "dry_run",
                    "returncode": 0,
                    "elapsed_s": 0.0,
                }
            )
            continue

        print(f"[tiered-gates:{canonical}] START {step.name}: {' '.join(step.command)}", flush=True)
        step_started = time.perf_counter()
        completed = subprocess.run(list(step.command), cwd=step.cwd, check=False)
        elapsed_s = round(time.perf_counter() - step_started, 2)
        ok = completed.returncode == 0
        status = "passed" if ok else "failed"
        print(
            f"[tiered-gates:{canonical}] {status.upper()} {step.name} ({elapsed_s:.2f}s, exit={completed.returncode})",
            flush=True,
        )
        results.append(
            {
                **asdict(step),
                "command": list(step.command),
                "status": status,
                "returncode": int(completed.returncode),
                "elapsed_s": elapsed_s,
            }
        )
        if not ok:
            overall_ok = False
            if not keep_going:
                break

    total_elapsed_s = round(time.perf_counter() - started_all, 2)
    return {
        "ok": overall_ok,
        "tier": canonical,
        "dry_run": bool(dry_run),
        "step_count": len(steps),
        "executed_count": len(results),
        "total_elapsed_s": total_elapsed_s,
        "steps": results,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Execute Pi_zaya tiered verification gates (Tier 1 PR-fast vs Tier 2 RC-full)."
    )
    parser.add_argument(
        "--tier",
        default="tier1",
        choices=sorted(TIER_ALIASES),
        help="Verification tier: tier1/pr-fast (~30s) or tier2/rc-full (full backend + build + Playwright).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned gate steps as JSON without executing commands.",
    )
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="Continue running remaining steps even after a step fails.",
    )
    parser.add_argument(
        "--json-out",
        default="",
        help="Optional file path to write the structured gate execution summary JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_tier(
        args.tier,
        dry_run=bool(args.dry_run),
        keep_going=bool(args.keep_going),
    )
    rendered = json.dumps(summary, ensure_ascii=False, indent=2)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    if args.dry_run:
        print(rendered)
    else:
        status_word = "PASS" if summary["ok"] else "FAIL"
        print(
            f"[tiered-gates:{summary['tier']}] {status_word} "
            f"({summary['executed_count']}/{summary['step_count']} steps in {summary['total_elapsed_s']:.2f}s)"
        )
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
