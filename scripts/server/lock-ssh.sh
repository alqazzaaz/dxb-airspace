#!/usr/bin/env bash
# Disable root and password SSH login. Run as root ONLY after `ssh deploy@SERVER` works.
set -euo pipefail
cat > /etc/ssh/sshd_config.d/00-hardening.conf <<'EOF'
PermitRootLogin no
PasswordAuthentication no
EOF
sshd -t
systemctl restart ssh
echo "ssh locked down"
