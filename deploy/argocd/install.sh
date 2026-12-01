#!/usr/bin/env bash
# Install ArgoCD into the current kube context and register the meetily app.
#
# Prerequisites: kubectl pointing at a cluster that can run the pods from
# deploy/k8s (the k3d recipe in deploy/README.md mounts the model directories).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[argocd] creating the argocd namespace"
kubectl create namespace argocd --dry-run=client -o yaml | kubectl apply -f -

echo "[argocd] applying upstream install manifests"
# --server-side avoids the 262144-byte annotation limit on the CRDs.
kubectl apply --server-side --force-conflicts -n argocd \
  -f https://raw.githubusercontent.com/argoproj/argo-cd/stable/manifests/install.yaml

echo "[argocd] allowing kustomize to read conf/conf.json outside the chart dir"
kubectl -n argocd patch configmap argocd-cm --type merge \
  -p '{"data":{"kustomize.buildOptions":"--load-restrictor LoadRestrictionsNone"}}'

echo "[argocd] serving the API over HTTP for the local port-forward"
kubectl -n argocd patch configmap argocd-cmd-params-cm --type merge \
  -p '{"data":{"server.insecure":"true"}}'
kubectl -n argocd rollout restart deployment/argocd-server >/dev/null

echo "[argocd] waiting for the API server"
kubectl -n argocd rollout status deploy/argocd-server --timeout=600s

echo "[argocd] serving the API over HTTP for the local port-forward"
kubectl -n argocd patch configmap argocd-cmd-params-cm --type merge \
  -p '{"data":{"server.insecure":"true"}}'
kubectl -n argocd rollout restart deployment/argocd-server >/dev/null

echo "[argocd] registering one Application per service"
kubectl apply -f "$HERE/applications/"

PASSWORD="$(kubectl -n argocd get secret argocd-initial-admin-secret \
  -o jsonpath='{.data.password}' | base64 -d)"
cat <<INFO

ArgoCD UI (port-forward):
  kubectl -n argocd port-forward svc/argocd-server 8090:80
  open http://localhost:8090  (user: admin)
  password: $PASSWORD

App status:
  kubectl -n argocd get applications
  kubectl -n meetily get pods
INFO
