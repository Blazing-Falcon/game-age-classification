"""Command-line interface: create scrape jobs, finalize, export, and stats."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

from sqlalchemy import select

from app.config import ConfigError, Settings, load_settings
from app.db import Database
from app.models import Job
from app.scraper.finalize import finalize_database
from app.scraper.jobs import (
    FINISHED_STATUSES,
    JobParamsError,
    create_job,
    parse_appid_list,
    parse_page_range,
    validate_params,
)
from app.services import stats
from app.services.export import ExportError, create_export


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m app.cli", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    scrape = commands.add_parser("scrape", help="queue a scrape job for the worker")
    source = scrape.add_mutually_exclusive_group(required=True)
    source.add_argument("--preset", choices=["test", "top_1000", "top_5000", "top_10000"])
    source.add_argument("--top-n", type=int, help="the N games with the most owners")
    source.add_argument("--pages", help="SteamSpy page range, for example 2-4")
    source.add_argument("--appids", help="app IDs, comma-separated")
    source.add_argument("--appids-file", type=Path, help="file with app IDs, one per line")
    scrape.add_argument("--cap", type=int, help="screenshots per game")
    scrape.add_argument(
        "--existing", choices=["skip", "refresh_details", "refresh_all"], default="skip"
    )
    scrape.add_argument("--scope", choices=["rated_only", "all"], help="download scope")
    scrape.add_argument("--wait", action="store_true", help="follow the job until it finishes")

    commands.add_parser(
        "finalize", help="recompute editions, CV groups, exclusion reasons, and in_dataset"
    )
    commands.add_parser("stats", help="print the funnel, labels, and screenshot totals")

    export = commands.add_parser("export", help="write a dataset export under exports_dir")
    export.add_argument("--per-game", type=int, help="screenshots per game (default cap_default)")
    export.add_argument("--no-images", action="store_true", help="CSV files only, no image folder")
    export.add_argument("--zip", action="store_true", help="also write a zip next to the folder")
    return parser


def scrape_params(args: argparse.Namespace) -> dict[str, Any]:
    params: dict[str, Any] = {
        "existing_policy": args.existing,
        "screenshot_cap": args.cap,
        "download_scope": args.scope,
    }
    if args.preset:
        return params | {"source": "steamspy", "preset": args.preset}
    if args.top_n is not None:
        return params | {"source": "steamspy", "preset": "custom", "top_n": args.top_n}
    if args.pages:
        return params | {
            "source": "steamspy",
            "preset": "custom",
            "pages": parse_page_range(args.pages),
        }
    text = args.appids if args.appids else args.appids_file.read_text(encoding="utf-8")
    return params | {"source": "appids", "preset": "appids", "appids": parse_appid_list(text)}


def cmd_scrape(settings: Settings, db: Database, args: argparse.Namespace) -> int:
    try:
        params = validate_params(scrape_params(args), settings)
    except JobParamsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    job_id = create_job(db, params)
    print(f"job {job_id} queued: {json.dumps(params.model_dump(exclude_defaults=True))}")
    if not args.wait:
        print("the worker (python -m app.worker) picks it up; add --wait to follow it")
        return 0
    return follow_job(settings, db, job_id)


def follow_job(settings: Settings, db: Database, job_id: int) -> int:
    last_line = ""
    while True:
        with db.read() as session:
            job = session.get(Job, job_id)
            assert job is not None
            status, progress, result = job.status, job.progress or {}, job.result
        line = progress_line(status, progress)
        if line != last_line:
            print(line, flush=True)
            last_line = line
        if status in FINISHED_STATUSES:
            if result:
                print(json.dumps(result, indent=2))
            return 0 if status == "done" else 1
        time.sleep(settings.ui.progress_poll_s)


def progress_line(status: str, progress: dict[str, Any]) -> str:
    details = progress.get("details", {})
    shots = progress.get("screenshots", {})
    funnel = progress.get("funnel", {})
    handled = details.get("done", 0) + details.get("failed", 0) + details.get("skipped", 0)
    return (
        f"[{status}/{progress.get('stage', '-')}] "
        f"details {handled}/{details.get('total', 0)} (failed {details.get('failed', 0)}) · "
        f"labeled {funnel.get('labeled', 0)} · "
        f"screenshots {shots.get('done', 0)}/{shots.get('total', 0)} "
        f"(failed {shots.get('failed', 0)}) · eta {progress.get('eta_s', '-')}s"
    )


def cmd_finalize(settings: Settings, db: Database) -> int:
    print(json.dumps(finalize_database(db, settings), indent=2))
    return 0


def cmd_stats(db: Database) -> int:
    with db.read() as session:
        steps = stats.funnel(session)
        labels = stats.label_counts(session)
        sources = stats.label_source_counts(session)
        flags = stats.flag_counts(session)
        shots = stats.screenshot_totals(session)
        jobs = session.execute(
            select(Job.id, Job.status, Job.created_at).order_by(Job.id.desc()).limit(5)
        ).all()
    print("Funnel (all time)")
    for step in steps:
        removed = f"-{step.removed:,} ({step.reason_text})" if step.removed else ""
        print(f"  {step.step:<16} {step.remaining:>8,}  {removed}")
    print("In dataset by label: " + ", ".join(f"{k} {v:,}" for k, v in sorted(labels.items())))
    print("Label source: " + ", ".join(f"{k} {v:,}" for k, v in sorted(sources.items())))
    print(f"Conflicts {flags['conflicts']:,}, ESRB pending {flags['esrb_pending']:,}")
    print("Screenshots: " + ", ".join(f"{k} {v:,}" for k, v in shots.items()))
    print("Latest jobs: " + ", ".join(f"#{j.id} {j.status}" for j in jobs))
    return 0


def cmd_export(settings: Settings, db: Database, args: argparse.Namespace) -> int:
    try:
        info = create_export(
            db, settings, args.per_game, include_images=not args.no_images, make_zip=args.zip
        )
    except ExportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"{info.path}: {info.games:,} games, {info.images:,} images")
    if info.zip_path:
        print(f"zip: {info.zip_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        settings = load_settings()
        db = Database(settings.paths.db_path)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 2
    if args.command == "scrape":
        return cmd_scrape(settings, db, args)
    if args.command == "finalize":
        return cmd_finalize(settings, db)
    if args.command == "export":
        return cmd_export(settings, db, args)
    return cmd_stats(db)


if __name__ == "__main__":
    sys.exit(main())
