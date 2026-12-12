#!/usr/bin/env bash
# Set the username/password that protects the site while it is private. Run it yourself on the
# server; the password is typed hidden and only its bcrypt hash is stored (~/airspace/caddy/auth.caddy).
#   bash ~/airspace/set-site-password.sh
set -euo pipefail
cd ~/airspace
read -rp "username: " user
read -rsp "password: " pw; echo
read -rsp "repeat:   " pw2; echo
[ "$pw" = "$pw2" ] || { echo "passwords differ"; exit 1; }
[ ${#pw} -ge 12 ] || { echo "use at least 12 characters"; exit 1; }
hash=$(docker run --rm caddy:2.11.9-alpine caddy hash-password --plaintext "$pw")   # single-user server
mkdir -p caddy
umask 077
printf 'basic_auth {\n\t%s %s\n}\n' "$user" "$hash" > caddy/auth.caddy
echo "saved. reload: docker compose exec caddy caddy reload --config /etc/caddy/Caddyfile"
