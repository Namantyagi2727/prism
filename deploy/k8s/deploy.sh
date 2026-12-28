#!/usr/bin/env bash
# Puts Prism on the cluster kubectl points at: the databases first, then the
# migrations, then Prism. If a migration fails, the version that runs stays.
#
#   ./deploy.sh local
set -euo pipefail
cd "$(dirname "$0")"
[ -f "${1:-}/kustomization.yaml" ] || { sed -n '2,5s/^# \{0,1\}//p' "$0" >&2; exit 1; }

echo "Cluster: $(kubectl config current-context)"
if ! kubectl -n prism get secret prism-secrets >/dev/null; then
  echo "It has no passwords yet. Run ./secrets.sh create first." >&2
  exit 1
fi
files=$(kubectl kustomize "$1")
apply() { kubectl apply -l "prism/step=$1" -f - <<<"$files"; }

apply data
kubectl -n prism rollout status statefulset/postgres --timeout=5m
kubectl -n prism rollout status deploy/redis --timeout=5m

kubectl -n prism delete job migrate --ignore-not-found  # a job can't run twice
apply migrate
until [ "$(kubectl -n prism get job migrate -o jsonpath='{.status.succeeded}')" = 1 ]; do
  if kubectl -n prism get job migrate -o jsonpath='{.status.conditions[*].type}' |
    grep -qw Failed; then
    kubectl -n prism logs -l app=migrate --tail=30 >&2 || true
    echo "The migration failed. Prism itself wasn't touched." >&2
    exit 1
  fi
  sleep 1
done
echo "The database is up to date."

apply app
for name in prism prometheus entrance; do
  kubectl -n prism rollout status "deploy/$name" --timeout=5m
done
