#!/usr/bin/env bash
# One-time server hardening for the collector VPS (Ubuntu). Run as root. Idempotent.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

apt-get update -qq
apt-get -y -qq -o Dpkg::Options::=--force-confold upgrade
apt-get -y -qq install ufw unattended-upgrades

# non-root user, key-only login. Passwordless sudo so automation can run admin commands;
# acceptable because SSH allows key authentication only (see 00-hardening.conf).
id deploy >/dev/null 2>&1 || adduser --disabled-password --gecos "" deploy
usermod -aG sudo deploy
echo 'deploy ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/90-deploy
chmod 440 /etc/sudoers.d/90-deploy
visudo -cf /etc/sudoers.d/90-deploy
mkdir -p /home/deploy/.ssh
cp /root/.ssh/authorized_keys /home/deploy/.ssh/
chown -R deploy:deploy /home/deploy/.ssh
chmod 700 /home/deploy/.ssh
chmod 600 /home/deploy/.ssh/authorized_keys

# firewall: only SSH in
ufw allow OpenSSH >/dev/null
ufw --force enable

# 1 GB swap as a safety buffer (server has 1 GB RAM)
if [ ! -f /swapfile ]; then
  fallocate -l 1G /swapfile
  chmod 600 /swapfile
  mkswap -q /swapfile
  swapon /swapfile
  echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

ufw status | head -5
swapon --show
systemctl is-enabled unattended-upgrades
if [ -f /var/run/reboot-required ]; then echo "REBOOT REQUIRED"; else echo "no reboot needed"; fi
