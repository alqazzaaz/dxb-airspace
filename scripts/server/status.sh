#!/usr/bin/env bash
# One-look status of everything on the server. Usage: bash ~/airspace/status.sh
cd ~/airspace
echo "== containers";  docker ps --format '{{.Names}}  {{.Status}}'
echo "== memory";      docker stats --no-stream --format '{{.Name}}  {{.MemUsage}}'
echo "== disk";        df -h / | tail -1
echo "== imported days: $(ls data/adsblol/manifest 2>/dev/null | wc -l) (by month)"
ls data/adsblol/manifest 2>/dev/null | cut -c1-7 | sort | uniq -c | tr '\n' ' '; echo
echo "== backfill processes"; pgrep -af 'backfill(-plan)?\.sh' | grep -v pgrep | cut -c1-100
echo "== backfill log (failures / last lines)"
grep -h 'day failed\|import failed\|disk nearly' backfill.log | tail -5
tail -n 3 backfill.log | cut -c1-220
echo "== import timer"; systemctl list-timers airspace-import.timer --no-pager | sed -n 2p
echo "== collector last 24h"; bash log-summary.sh 24h | head -2
echo "== ML pipeline (timer, last run, last monitoring report, last history rows)"
systemctl list-timers airspace-pipeline.timer --no-pager | sed -n 2p
journalctl -u airspace-pipeline.service --no-pager -n 3 -o cat 2>/dev/null | cut -c1-200
ls data/monitoring 2>/dev/null | tail -1
tail -2 data/models/history.jsonl 2>/dev/null | cut -c1-220
echo "== visits (anonymous, last 7 days)"; docker compose exec -T api python -m airspace.visits 2>/dev/null | tail -8
