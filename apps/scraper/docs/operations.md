# Data and Backups

## Where Data Lives

| Path | Contents |
|---|---|
| `data/db/app.sqlite` | SQLite database (WAL mode); must stay on local disk |
| `data/db/worker.lock` | Held by the running worker |
| `data/images/{appid}/` | Downloaded 600×338 store thumbnails |
| `data/raw/steamspy/` | SteamSpy pages, one file per page and day |
| `data/raw/appdetails/` | Latest `appdetails` response per app, gzipped |
| `data/exports/` | Dataset exports (and zips) |
| `data/backups/` | Default place for database backups |

Screenshots are the developers' copyrighted material: never commit or upload them. `data/` is
git-ignored.


## Backup and Restore

`scripts/backup_db.sh DEST_DIR` makes a consistent online copy with SQLite's backup API (safe
while the app and worker run), names it `app_YYYYMMDD_HHMM.sqlite`, and runs
`PRAGMA integrity_check` on the copy. It needs only `python3`; `DB_PATH` overrides the default
`data/db/app.sqlite`.

```bash
scripts/backup_db.sh data/backups          # prints: ...: integrity_check ok, N games
```

A copy inside this folder does not protect against losing the disk; point `DEST_DIR` at another
disk for real backups. Screenshots and raw responses can be re-downloaded;
the database is the part worth backing up.

Scheduling is left to you. With cron (`crontab -e`), nightly at 02:30:

```cron
30 2 * * * /path/to/apps/scraper/scripts/backup_db.sh /path/to/backups >> /path/to/apps/scraper/data/backups/backup.log 2>&1
```

Or a systemd timer (`~/.config/systemd/user/steam-age-backup.service` and `.timer`):

```ini
# steam-age-backup.service
[Service]
Type=oneshot
ExecStart=/path/to/apps/scraper/scripts/backup_db.sh /path/to/backups

# steam-age-backup.timer
[Timer]
OnCalendar=*-*-* 02:30
Persistent=true

[Install]
WantedBy=timers.target
```

Enable it with `systemctl --user enable --now steam-age-backup.timer`.

**Restore**: stop the app (`docker compose down`, or stop uvicorn and the worker), copy the backup
over `data/db/app.sqlite`, delete `data/db/app.sqlite-wal` and `data/db/app.sqlite-shm` if they
exist, and start again.
