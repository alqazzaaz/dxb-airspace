#!/usr/bin/env bash
# Set KEY=<value from stdin> in ~/airspace/.env without the value appearing in args, history or output.
# Usage (from laptop):  <produce value> | ssh deploy@SERVER "bash ~/airspace/set-env.sh KEY"
set -euo pipefail
key="$1"
[[ "$key" =~ ^[A-Z_][A-Z0-9_]*$ ]] || { echo "bad key"; exit 1; }
IFS= read -r value
value="${value%$'\r'}"
# Windows PowerShell 5.1 prepends a UTF-8 BOM when piping to native commands: strip it
value="$(printf '%s' "$value" | LC_ALL=C sed '1s/^\xEF\xBB\xBF//')"
[ -n "$value" ] || { echo "empty value"; exit 1; }
cd ~/airspace
umask 077
{ grep -v "^${key}=" .env || true; printf '%s=%s\n' "$key" "$value"; } > .env.new
mv .env.new .env
echo "set ${key} (length ${#value})"
