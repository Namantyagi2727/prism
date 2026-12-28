#!/usr/bin/env bash
# Replaces the database of the cluster kubectl points at with a backup. Prism is
# away meanwhile. The database that's there now is saved next to the backup first,
# and stays in place if anything goes wrong.
#
#   ./restore.sh local <file>
#   ./restore.sh local <file> --without-copy   if the one there now can't be read
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
setup=${1:-} file=${2:-} option=${3:-}
if [ ! -f "$here/$setup/kustomization.yaml" ] || [ ! -f "$file" ] ||
  { [ -n "$option" ] && [ "$option" != --without-copy ]; }; then
  sed -n '2,7s/^# \{0,1\}//p' "$0" >&2
  exit 1
fi
postgres() { kubectl -n prism exec -i postgres-0 -- "$@"; }
# Without input of its own, or it would take the answer typed further down.
sql() { postgres psql -U prism -d postgres -v ON_ERROR_STOP=1 -qAtc "$1" </dev/null; }

if [ "$(sql "SELECT 1 FROM pg_database WHERE datname = 'replaced'")" = 1 ]; then
  echo "An earlier restore was cut off after it had put the backup in place. The" >&2
  echo "database from before it is still there, under the name replaced. Once you" >&2
  echo "don't need it any more, remove it and start again:" >&2
  echo "  kubectl -n prism exec postgres-0 -- dropdb -U prism replaced" >&2
  exit 1
fi
postgres pg_restore -f /dev/null < "$file" || { echo "Can't read $file" >&2; exit 1; }
echo "Cluster: $(kubectl config current-context)"
read -rp "This replaces its database with $file. Type 'restore' to go on: " answer
[ "$answer" = restore ] || { echo "Nothing was changed."; exit 1; }

# From here on Prism has to come back, whatever happens.
running=$(kubectl -n prism get deploy prism -o name --ignore-not-found)
done=
again() {
  sql "DROP DATABASE IF EXISTS restoring" || true
  # Asked, because the connection may have been lost right after the change.
  old=$(sql "SELECT 1 FROM pg_database WHERE datname = 'replaced'") || old=unknown
  [ -z "$running" ] || kubectl -n prism scale deploy/prism --replicas=1
  if [ -z "$done" ] && [ "$old" = unknown ]; then
    echo "It didn't work, and Postgres doesn't say which database it has now." >&2
  elif [ -n "$done" ] || [ "$old" = 1 ]; then
    echo "It stopped after the database was replaced with the backup." >&2
    echo "Run ./deploy.sh $setup to finish." >&2
  else
    echo "It didn't work. The database is still the one from before." >&2
  fi
}
trap again EXIT
if [ -n "$running" ]; then
  kubectl -n prism scale deploy/prism --replicas=0
  kubectl -n prism wait --for=delete pod -l app=prism --timeout=3m
fi
if [ "$option" != --without-copy ]; then
  # On a line of its own, so that a copy that fails stops everything.
  saved=$("$here/backup.sh" "$(dirname "$file")/before-restore")
  echo "Saved the current one: $saved"
fi

sql "DROP DATABASE IF EXISTS restoring"
sql "CREATE DATABASE restoring"
postgres pg_restore -U prism -d restoring --no-owner --exit-on-error \
  --single-transaction < "$file"
# Only now is the old one let go. Both steps happen or neither does.
postgres psql -U prism -d postgres -v ON_ERROR_STOP=1 -q <<'SQL'
SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = 'prism' \g /dev/null
BEGIN;
ALTER DATABASE prism RENAME TO replaced;
ALTER DATABASE restoring RENAME TO prism;
COMMIT;
SQL
done=yes
sql "DROP DATABASE replaced"

# An older backup may need newer migrations. This also starts Prism again.
"$here/deploy.sh" "$setup"
trap - EXIT
echo "Restored $file"
