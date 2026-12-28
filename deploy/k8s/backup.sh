#!/usr/bin/env bash
# Copies the database of the cluster kubectl points at into a folder on this
# computer. It holds spending, hashed keys and the summaries of chats, so keep it
# private and out of git.
#
#   ./backup.sh <folder>
set -euo pipefail
folder=${1:-}
[ -n "$folder" ] || { sed -n '2,6s/^# \{0,1\}//p' "$0" >&2; exit 1; }

umask 077
mkdir -p "$folder"
file="$folder/prism-$(date -u +%Y-%m-%dT%H-%M-%SZ).dump"
trap 'rm -f "$file.part"' EXIT
postgres() { kubectl -n prism exec -i postgres-0 -- "$@"; }

postgres pg_dump -U prism -Fc prism > "$file.part"
# Read it back in full, so a copy that was cut off never looks like a good one.
postgres pg_restore -f /dev/null < "$file.part"
mv "$file.part" "$file"
echo "$file"
