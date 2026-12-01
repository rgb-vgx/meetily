#!/usr/bin/env bash
# Apply a conf/conf.json change to the running workloads.
#
# ArgoCD syncs the ConfigMap, but containers read it at start-up, so a change
# needs a rollout. Run this after `git push` + ArgoCD sync (or use the ArgoCD
# UI "Restart" action on each Deployment).
set -euo pipefail
for app in web asr embed diar; do
  kubectl -n meetily rollout restart "deployment/meetily-$app"
done
kubectl -n meetily rollout status deployment/meetily-web --timeout=300s
