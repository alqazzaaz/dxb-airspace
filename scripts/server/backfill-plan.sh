#!/usr/bin/env bash
# Backfill in priority order under the shared import lock. Finished days are skipped, so it is
# safe to rerun (that also retries failed days). The importer stops itself below 3 GB free disk.
# Start detached:
#   cd ~/airspace && nohup setsid flock -n import.lock bash backfill-plan.sh >> backfill.log 2>&1 < /dev/null &
# Coverage per month from the 2024-2025 scan (DXB landings/day, ~600 = complete): see CLAUDE.md.
cd ~/airspace
yesterday=$(date -u -d yesterday +%F)
bash backfill.sh --run 2026-12-10 "$yesterday"   # keep the daily data current (timer skips while we hold the lock)
bash backfill.sh --run 2025-07-01 2025-11-30     # full coverage
bash backfill.sh --run 2024-10-01 2025-03-31     # full coverage
bash backfill.sh --run 2025-12-01 2025-12-31     # retries of failed days
# Jan-Jun 2026 skipped on purpose: near-zero coverage (scan 2026-12-09: Mar 38, Jun 55 DXB landings/day),
# useless for training and ~5 MB/day of disk. Import later with backfill.sh if ever needed.
bash backfill.sh --run 2026-07-01 "$yesterday"   # rest of 2026 + retries of failed days
