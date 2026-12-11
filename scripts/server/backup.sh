#!/usr/bin/env bash
# Daily off-site backup of collected Parquet data to Backblaze B2 (private bucket) with rclone.
# Uses `rclone copy` (not sync): files deleted on the server are NOT deleted in the backup,
# so a mistake on the server can't wipe the backup.
#
# Credentials live in ~/airspace/.backup.env (chmod 600, filled in by the account owner):
#   RCLONE_CONFIG_B2_TYPE=b2
#   RCLONE_CONFIG_B2_ACCOUNT=<keyID>
#   RCLONE_CONFIG_B2_KEY=<applicationKey>
#   B2_BUCKET=<bucket name>
set -euo pipefail
cd "$(dirname "$0")"
set -a; source ./.backup.env; set +a

rclone copy ./data "b2:${B2_BUCKET}/data" \
  --exclude "checkpoint.json" --exclude "checkpoint.tmp" --exclude ".*" \
  --transfers 4 --stats-one-line --stats 0 -v 2>&1 | tail -3
echo "backup finished $(date -u +%FT%TZ)"
