#!/usr/bin/env bash
# Passwords for the cluster kubectl points at. They go straight into it and never
# onto the screen or into a file.
#
#   ./secrets.sh create       makes them up, once
#   ./secrets.sh claude-key   asks for a Claude key and stores it
set -euo pipefail
cd "$(dirname "$0")"

exists() { kubectl -n prism get secret prism-secrets >/dev/null 2>&1; }
random() { openssl rand -hex 24; }

case "${1:-}" in
create)
  kubectl apply -f base/namespace.yaml
  if exists; then
    # The database only knows the old password, so a new one would lock Prism out.
    echo "There already are passwords. Nothing was changed." >&2
    exit 1
  fi
  printf '{"apiVersion":"v1","kind":"Secret","metadata":{"name":"prism-secrets","namespace":"prism"},"stringData":{"POSTGRES_PASSWORD":"%s","REDIS_PASSWORD":"%s","ADMIN_SECRET":"%s"}}' \
    "$(random)" "$(random)" "$(random)" | kubectl create -f -
  ;;
claude-key)
  exists || { echo "Run ./secrets.sh create first." >&2; exit 1; }
  read -rsp "Claude key (it won't be shown): " key
  echo
  [[ "$key" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "That isn't a key." >&2; exit 1; }
  printf '{"stringData":{"ANTHROPIC_API_KEY":"%s"}}' "$key" |
    kubectl -n prism patch secret prism-secrets --patch-file /dev/stdin
  if kubectl -n prism get deploy prism >/dev/null 2>&1; then
    kubectl -n prism rollout restart deploy/prism  # it reads the key when it starts
  fi
  ;;
*)
  sed -n '2,6s/^# \{0,1\}//p' "$0" >&2
  exit 1
  ;;
esac
