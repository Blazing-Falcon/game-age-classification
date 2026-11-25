"""Print statistics from the read-only database."""

from __future__ import annotations

import argparse
import sys

from app.config import ConfigError, load_settings
from app.db import Database
from app.services import stats


def cmd_stats(db: Database) -> int:
    with db.read() as session:
        steps = stats.funnel(session)
        labels = stats.label_counts(session)
        sources = stats.label_source_counts(session)
        flags = stats.flag_counts(session)
        shots = stats.screenshot_totals(session)
    print("Funnel (all time)")
    for step in steps:
        removed = f"-{step.removed:,} ({step.reason_text})" if step.removed else ""
        print(f"  {step.step:<16} {step.remaining:>8,}  {removed}")
    print("In dataset by label: " + ", ".join(f"{k} {v:,}" for k, v in sorted(labels.items())))
    print("Label source: " + ", ".join(f"{k} {v:,}" for k, v in sorted(sources.items())))
    print(f"Conflicts {flags['conflicts']:,}, ESRB pending {flags['esrb_pending']:,}")
    print("Screenshots: " + ", ".join(f"{k} {v:,}" for k, v in shots.items()))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.cli", description=__doc__)
    parser.add_argument("command", choices=["stats"])
    parser.parse_args(argv)
    try:
        settings = load_settings()
        db = Database(settings.paths.db_path)
        try:
            db.check_revision(settings.db.expected_revision)
            return cmd_stats(db)
        finally:
            db.dispose()
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
