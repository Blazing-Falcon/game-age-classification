#!/usr/bin/env bash
# Consistent online backup of the app database through SQLite's backup API, then
# PRAGMA integrity_check on the copy. Safe while the web app is running.
#
# Usage: scripts/backup_db.sh DEST_DIR
#   DB_PATH overrides the database (default: data/db/app.sqlite in this folder).
# Needs only python3 (standard library); the sqlite3 command-line tool is not required.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dest="${1:?usage: scripts/backup_db.sh DEST_DIR}"
db="${DB_PATH:-$repo/data/db/app.sqlite}"

if [[ ! -f "$db" ]]; then
  echo "database not found: $db" >&2
  exit 1
fi
mkdir -p "$dest"
target="$dest/app_$(date +%Y%m%d_%H%M).sqlite"

python3 - "$db" "$target" <<'PY'
import sqlite3
import sys

source_path, target_path = sys.argv[1], sys.argv[2]
from pathlib import Path

source = sqlite3.connect(f"{Path(source_path).resolve().as_uri()}?mode=ro", uri=True, timeout=30)
target = sqlite3.connect(target_path)
source.backup(target)
source.close()
result = target.execute("PRAGMA integrity_check").fetchone()[0]
games = target.execute("SELECT count(*) FROM games").fetchone()[0]
target.close()
print(f"{target_path}: integrity_check {result}, {games} games")
sys.exit(0 if result == "ok" else 1)
PY
