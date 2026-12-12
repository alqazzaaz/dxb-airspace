# Deploying the collector (Hetzner, Ubuntu)

Replace `SERVER_IP` with the server's address. Never paste credentials into chats, issues or commits.

## 1. Harden the server (once)

From the laptop, with your SSH key loaded in ssh-agent (`ssh-add`):

```powershell
scp scripts/server/harden.sh scripts/server/lock-ssh.sh root@SERVER_IP:/root/
ssh root@SERVER_IP "bash /root/harden.sh"
```

`harden.sh` updates packages, enables unattended security upgrades, creates user `deploy`
(key-only login, passwordless sudo for automation), enables the ufw firewall (SSH only) and adds 1 GB swap.

Check `ssh deploy@SERVER_IP` works, **then** disable root and password SSH login:

```powershell
ssh root@SERVER_IP "bash /root/lock-ssh.sh"
```

## 2. Install Docker (as deploy)

```powershell
ssh deploy@SERVER_IP "curl -fsSL https://get.docker.com -o get-docker.sh && sudo sh get-docker.sh && sudo usermod -aG docker deploy && rm get-docker.sh"
```

## 3. Copy the project and build

```powershell
ssh deploy@SERVER_IP "mkdir -p ~/airspace/data && sudo chown 1000:1000 ~/airspace/data"
scp -r src pyproject.toml Dockerfile docker-compose.yml .dockerignore .env.example deploy@SERVER_IP:~/airspace/
ssh deploy@SERVER_IP "cd ~/airspace && docker compose build"
```

## 4. Credentials (done by the account owner, by hand)

Open the server folder `/home/deploy/airspace` with VS Code **Remote - SSH**, copy `.env.example`
to `.env`, fill in `OPENSKY_CLIENT_ID` / `OPENSKY_CLIENT_SECRET`, save. Then:

```powershell
ssh deploy@SERVER_IP "chmod 600 ~/airspace/.env && cd ~/airspace && docker compose up -d"
```

## 5. Monitoring (Sentry)

Put the project DSN into `.env` without it showing up anywhere (Sentry CLI logged in on the laptop):

```powershell
scp scripts/server/set-env.sh deploy@SERVER_IP:~/airspace/
$j = sentry dsn list alqazzaaz/airspace-collector --json | ConvertFrom-Json
@($j.data)[0].dsn | ssh deploy@SERVER_IP "bash ~/airspace/set-env.sh SENTRY_DSN"
ssh deploy@SERVER_IP "cd ~/airspace && docker compose up -d"
```

The collector creates/updates the cron monitor `airspace-collector` itself on its first check-in (every 10 min).

## 6. Backups

Hetzner Backups are enabled in the Cloud Console (server → Backups). Optional off-site copy to
Backblaze B2 (not enabled):

```powershell
scp scripts/server/backup.sh scripts/server/airspace-backup.service scripts/server/airspace-backup.timer deploy@SERVER_IP:~/airspace/
ssh deploy@SERVER_IP "sudo apt-get -y install rclone && sudo cp ~/airspace/airspace-backup.* /etc/systemd/system/ && sudo systemctl daemon-reload"
```

Create `~/airspace/.backup.env` (by hand, chmod 600) with the B2 key (see backup.sh header), then:

```bash
~/airspace/backup.sh                               # first run, by hand
sudo systemctl enable --now airspace-backup.timer  # daily from then on
```

## 7. ML pipeline (daily monitoring + retraining with a promotion gate)

Image target `jobs` (xgboost, mlflow, pyproj, h3); the app image stays small.

```bash
docker compose --profile jobs build jobs
mkdir -p data/mlflow
sudo cp scripts/server/airspace-pipeline.{service,timer} /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now airspace-pipeline.timer
```

Daily at 07:30 UTC (after the 06:00 import), under the shared import lock:
1. refresh the per-day arrivals cache (data/derived/days/v<N>/), rebuild the training tables;
2. monitor yesterday: coverage, model vs baselines on the real landings, input drift (PSI)
   -> data/monitoring/DAY.json, Sentry warning only on real problems at sufficient coverage;
3. retrain only if the eligible (full-coverage, pre-benchmark) days or the feature code changed; the
   challenger replaces the champion only if it is not worse on the frozen benchmark
   (history.jsonl row with promoted true/false, MLflow registry alias "champion");
   after a promotion: learning curve + replay files rebuilt.

By hand: `docker compose run --rm jobs python -m airspace.pipeline retrain --force --note "why"`.
MLflow UI on the server (through the SSH tunnel): `docker compose run --rm -p 127.0.0.1:5000:5000 jobs
mlflow ui --backend-store-uri sqlite:////data/mlflow/mlflow.db --host 0.0.0.0`.

## Everyday commands (on the server, in ~/airspace)

```bash
docker compose ps                  # is it running?
docker compose logs --tail 20      # recent polls
docker compose restart             # restart (buffer is flushed on stop)
du -sh data                        # how much data so far
free -h                            # memory use
```

## Updating the code
Repeat the `scp` from step 3, then `docker compose up -d --build`.
