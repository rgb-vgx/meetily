#!/usr/bin/env bash
# Install ArgoCD into the current kube context and register the meetily app.
#
# Prerequisites: kubectl pointing at a cluster that can run the pods from
# deploy/k8s (the k3d recipe in deploy/README.md mounts the model directories).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[argocd] applying upstream install manifests"
kubectl apply -n argocd \
  -f https://raw.githubusercontent.com/argoproj/argo-cd/stable/manifests/install.yaml

echo "[argocd] waiting for the API server"
kubectl -n argocd rollout status deploy/argocd-server --timeout=600s

echo "[argocd] registering the meetily application"
kubectl apply -f "$HERE/application.yaml"

PASSWORD="$(kubectl -n argocd get secret argocd-initial-admin-secret \
  -o jsonpath='{.data.password}' | base64 -d)"
cat <<INFO

ArgoCD UI (port-forward):
  kubectl -n argocd port-forward svc/argocd-server 8090:443
  open https://localhost:8090  (user: admin)
  password: $PASSWORD

App status:
  kubectl -n argocd get applications
  kubectl -n meetily get pods
INFO
