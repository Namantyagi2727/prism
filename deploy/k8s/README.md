# Prism on Kubernetes

Everything Prism needs on one server: Prism, Postgres, Redis, Prometheus, an
entrance and a nightly backup. It has been tested on a local Kubernetes (minikube)
only. It isn't tied to a cloud, and no cloud has been chosen yet.

## Try it on your own computer

Needs Docker, `kubectl` and `minikube`. From the root of the repository:

```bash
minikube start --cni=kindnet
docker build -f deploy/docker/Dockerfile -t prism:local .
minikube image load prism:local
cd deploy/k8s
./secrets.sh create
./deploy.sh local
kubectl -n prism port-forward svc/entrance 8080:80
```

`--cni=kindnet` picks a network that enforces the rules in `network.yaml`.
minikube's usual one accepts them and ignores them. k3s enforces them by itself.

The status page is at <http://localhost:8080/status>. For the rest you need a key.

k3s hasn't been tried yet. It normally starts an entrance of its own, Traefik, on the
same two ports, which would have to be switched off with `--disable=traefik`.

## Keys, the dashboard and Prometheus

None of these can be reached from outside. `kubectl` opens a way in for as long as
the command runs:

```bash
kubectl -n prism port-forward deploy/prism 8000        # /admin and /docs
kubectl -n prism port-forward deploy/prometheus 9090   # numbers and alerts
```

Then, in another terminal, a team and a key:

```bash
ADMIN_SECRET=$(kubectl -n prism get secret prism-secrets -o jsonpath='{.data.ADMIN_SECRET}' | base64 -d)
curl localhost:8000/admin/teams -H "Authorization: Bearer $ADMIN_SECRET" \
  -H "Content-Type: application/json" -d '{"name": "me", "monthly_budget_usd": 1}'
curl localhost:8000/admin/keys -H "Authorization: Bearer $ADMIN_SECRET" \
  -H "Content-Type: application/json" -d '{"team_id": "<id from above>"}'
```

`mock-fast` answers with canned replies and costs nothing. For Claude, run
`./secrets.sh claude-key` and paste a key. It isn't shown, and it's only stored in
the cluster. There's no Ollama here, so ask for a Claude model by its name.

No team gets a budget above `MAX_TEAM_BUDGET_USD` a month, $5 in
`base/kustomization.yaml`. A team without a budget is refused, and one that's already
in the database is held to the same limit. Prism works with estimates while requests
run, so a team can end up somewhat over it. **Before you store a Claude key, give it a
low monthly limit of its own in the Claude Console.** That's the limit nothing here can
get around.

## What gets through the entrance

| Address | What for |
|---|---|
| `POST /v1/chat/completions` | Chats, with a Prism key and at most 2 MB |
| `GET /healthz` | Whether Prism runs |
| `GET /status` | The public status page |

Everything else gets a 404 from the entrance and never arrives at Prism. To check
that from outside, with nothing but Python:

```bash
python3 scripts/check_entrance.py https://prism.example.com
```

With a domain name as `PRISM_ADDRESS` in `base/kustomization.yaml`, the entrance gets
an HTTPS certificate and renews it by itself. That has only been tried with
`localhost` and a certificate of its own.

Someone without a key can't make Prism read a request. But the entrance doesn't limit
how many requests or connections one address may have. It holds about 5,000 connections
at once and closes unused ones after 30 seconds, so someone who opens thousands can keep
others waiting for as long as they go on. Limiting that is a job for the server's
firewall, and isn't set up.

## A new version, and back again

```bash
docker build -f deploy/docker/Dockerfile -t prism:<version> .
```

Put the version into `newTag` in the setup's `kustomization.yaml` and run
`./deploy.sh` again. The migrations run first. If one fails, the old version keeps
running. Then the new copy starts, and the old one stops once the new one is ready.
While that happens two copies run, and the old one works on the new database. So a
migration may only add things. Remove what's no longer used one version later.

Back to the version before:

```bash
kubectl -n prism rollout undo deploy/prism
```

That changes Prism only. The database keeps the new migrations. Put the old version
back into `newTag` as well, or the next `./deploy.sh` or `./restore.sh` brings the new
one again.

## Backups

Every night at 03:15 UTC a copy of the database goes to a disk of its own, and the
last 14 are kept. That disk is on the same server, so it helps after a mistake and
not after losing the server. This one makes a new copy on your computer:

```bash
./backup.sh ~/prism-backups
```

And this gets one of the nightly ones:

```bash
kubectl -n prism exec postgres-0 -- ls /backups
kubectl -n prism exec postgres-0 -- cat /backups/<file> > <file>
```

A backup holds hashed keys, spending and the summaries of chats, so treat it as
private. To put one back:

```bash
./restore.sh local ~/prism-backups/<file>
```

It asks first, saves what's there now, and only replaces the database once the
backup has been read in completely. If what's there now is too broken to save, add
`--without-copy`. Spending goes back to what it was at the time of the backup, and the
time since then counts as downtime on the status page. On an empty cluster, run `./secrets.sh create`
and `./deploy.sh` first. The old Prism keys work again afterwards. The passwords
and the Claude key aren't in a backup.

## Alerts

`base/alerts.yml` has five: Prism is down for 5 minutes, it keeps restarting, more than 5% of the requests
fail, more than $8 was spent this month, the disk is over 85% full. They show up in
Prometheus under Alerts. **Nothing sends them anywhere yet**, and a server that's off
can't report itself, so that takes a check from somewhere else. A nightly backup that
fails doesn't set off anything either: `kubectl -n prism get jobs` shows it.

## Prism is down, what now?

1. **What does the status page say?** Open `/status`.
   - "Prism can't answer requests right now": Prism runs, but its database doesn't
     answer. Go to 3 with `postgres-0`. In step 2, `prism` shows `0/1` meanwhile.
   - "Prism is down": the entrance runs, but Prism doesn't. Go to 2.
   - Nothing at all: the entrance, the server or the network. Go to 2.
2. **What's running?** `kubectl -n prism get pods`. All of `prism`, `postgres-0`,
   `redis`, `prometheus` and `entrance` should be `Running` and `1/1`. If `kubectl`
   itself doesn't answer, it's the server.
3. **Why?**
   ```bash
   kubectl -n prism describe pod <name>            # the end says what went wrong
   kubectl -n prism logs <name> --previous         # the last words before a restart
   ```
   `OOMKilled` means it ran out of memory. `Evicted` or `DiskPressure` means the disk
   is full.
4. **Did it start with a new version?** Go back:
   `kubectl -n prism rollout undo deploy/prism`.
5. **Otherwise restart the part that's stuck:** `kubectl -n prism delete pod <name>`.
   It's started again by itself, and nothing that's saved is lost.
6. **The database is broken:** restore the newest backup, see above.

Redis being down isn't an outage. Prism goes on without its cache, and the status page
says so.

## Taking it away

```bash
kubectl delete namespace prism   # with the database, its nightly backups and the keys
```
