#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
profile=s2fp-replay
namespace=s2fp-replay
image=string2fingerprint-replay:local
umask 077
if [[ $# -lt 1 ]]; then
  echo "usage: $0 EMPTY_WORK_DIRECTORY [--smoke] [--external-corpus FILE --external-manifest FILE] --only NAME [NAME ...]" >&2
  exit 2
fi
work="$(realpath -m "$1")"
shift
if [[ "$work" == "$repo" || "$work" == "$repo/"* ]]; then
  echo "work directory must be outside the checkout" >&2
  exit 2
fi
if [[ -e "$work" && ( ! -d "$work" || -n "$(find "$work" -mindepth 1 -maxdepth 1 -print -quit)" ) ]]; then
  echo "work directory must be new or empty: $work" >&2
  exit 2
fi
mkdir -p -m 0700 "$work"
chmod 0700 "$work"
smoke=()
if [[ "${1-}" == "--smoke" ]]; then
  smoke=(--smoke)
  shift
fi
external_corpus=""
external_manifest=""
while [[ "${1-}" == "--external-corpus" || "${1-}" == "--external-manifest" ]]; do
  [[ $# -ge 2 ]] || { echo "external option needs a file" >&2; exit 2; }
  case "$1" in
    --external-corpus) external_corpus="$(realpath "$2")" ;;
    --external-manifest) external_manifest="$(realpath "$2")" ;;
  esac
  shift 2
done
if [[ -n "$external_corpus" && -z "$external_manifest" || -z "$external_corpus" && -n "$external_manifest" ]]; then
  echo "external corpus and manifest must be supplied together" >&2
  exit 2
fi
if [[ "${1-}" != "--only" ]]; then
  echo "supply [--smoke] --only NAME [NAME ...]" >&2
  exit 2
fi
shift
if [[ $# -eq 0 ]]; then echo "at least one preset name is required" >&2; exit 2; fi
names=("$@")
for name in "${names[@]}"; do
  case "$name" in
    default|compact|large|strict) ;;
    *) echo "unknown preset: $name" >&2; exit 2 ;;
  esac
done

docker build -f "$repo/tools/train/minikube/Dockerfile" -t "$image" "$repo"
image_id="$(docker image inspect "$image" --format '{{.Id}}')"
minikube -p "$profile" start --driver=docker --container-runtime=containerd \
  --kubernetes-version=v1.37.0 --cni=calico --cpus=8 --memory=24576 --disk-size=40g
minikube -p "$profile" image load "$image"

node=s2fp-replay
node_parent="/tmp/s2fp-replay-$$-$RANDOM"
git_archive="$(mktemp /tmp/s2fp-replay-git.XXXXXX.tgz)"
metadata_dir="$(mktemp -d /tmp/s2fp-replay-meta.XXXXXX)"
image_metadata_dir="$(mktemp -d /tmp/s2fp-replay-image.XXXXXX)"
cleanup() {
  local status=$?
  if [[ -n "$node_parent" ]]; then
    if [[ "$status" -ne 0 ]]; then
      minikube -p "$profile" kubectl -- -n "$namespace" logs job/s2fp-replay --tail=20 >&2 || true
    fi
    minikube -p "$profile" kubectl -- -n "$namespace" delete job s2fp-replay --ignore-not-found --wait=false >/dev/null 2>&1 || true
    minikube -p "$profile" ssh -- "sudo rm -rf '$node_parent'" >/dev/null 2>&1 || true
  fi
  rm -f "$git_archive"
  rm -rf "$metadata_dir"
  rm -rf "$image_metadata_dir"
  return "$status"
}
trap cleanup EXIT
docker image inspect "$image" > "$image_metadata_dir/local.json"
minikube -p "$profile" ssh -- "sudo crictl inspecti '$image'" > "$image_metadata_dir/node.json"
node_image_id="$(python3 -B "$repo/tools/train/minikube/verify_image.py" \
  "$image_metadata_dir/local.json" "$image_metadata_dir/node.json" "$image_id")"
branch="$(git -C "$repo" symbolic-ref --quiet --short HEAD)"
git clone --quiet --no-checkout --depth=2 --branch "$branch" "file://$repo" "$metadata_dir/repo"
git -C "$metadata_dir/repo" read-tree HEAD
git -C "$metadata_dir/repo" remote remove origin
tar -C "$metadata_dir/repo" -czf "$git_archive" .git
minikube -p "$profile" ssh -- "sudo mkdir -p '$node_parent/work' '$node_parent/git' '$node_parent/external' && sudo chown docker:docker '$node_parent' '$node_parent/external' && sudo chown 65532:65532 '$node_parent/work' && sudo chmod 0711 '$node_parent' '$node_parent/git' && sudo chmod 0700 '$node_parent/work' '$node_parent/external'"
minikube -p "$profile" cp "$git_archive" "$node:$node_parent/git.tgz"
minikube -p "$profile" ssh -- "sudo tar -xzf '$node_parent/git.tgz' -C '$node_parent/git' && sudo chown -R 65532:65532 '$node_parent/git' && sudo chmod -R go-rwx '$node_parent/git' && sudo chmod 0711 '$node_parent/git'"
rm -f "$git_archive"
external_args=()
if [[ -n "$external_corpus" ]]; then
  minikube -p "$profile" cp "$external_corpus" "$node:$node_parent/external/corpus.bin"
  minikube -p "$profile" cp "$external_manifest" "$node:$node_parent/external/manifest.json"
  minikube -p "$profile" ssh -- "sudo chown -R 65532:65532 '$node_parent/external' && sudo chmod -R go-rwx '$node_parent/external'"
  external_args=(--external-corpus /external/corpus.bin --external-manifest /external/manifest.json)
fi

args=(--work /work --binaries /usr/local/bin "${smoke[@]}" "${external_args[@]}" --only "${names[@]}")
minikube -p "$profile" kubectl -- create namespace "$namespace" --dry-run=client -o yaml \
  | minikube -p "$profile" kubectl -- apply -f - >/dev/null
minikube -p "$profile" kubectl -- apply -f - <<EOF
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: deny-egress
  namespace: $namespace
spec:
  podSelector: {}
  policyTypes: [Egress]
  egress: []
EOF
minikube -p "$profile" kubectl -- -n "$namespace" delete job s2fp-replay --ignore-not-found >/dev/null
minikube -p "$profile" kubectl -- apply -f - <<EOF
apiVersion: batch/v1
kind: Job
metadata:
  name: s2fp-replay
  namespace: $namespace
spec:
  backoffLimit: 0
  template:
    spec:
      automountServiceAccountToken: false
      restartPolicy: Never
      containers:
        - name: replay
          image: $image
          imagePullPolicy: Never
          args: [$(printf '"%s",' "${args[@]}" | sed 's/,$//')]
          securityContext:
            runAsNonRoot: true
            runAsUser: 65532
            runAsGroup: 65532
            allowPrivilegeEscalation: false
            readOnlyRootFilesystem: true
            capabilities:
              drop: [ALL]
          resources:
            requests: {cpu: "1", memory: "2Gi"}
            limits: {cpu: "4", memory: "8Gi"}
          volumeMounts:
            - {name: work, mountPath: /work}
            - {name: git, mountPath: /opt/repo/.git, readOnly: true}
            - {name: external, mountPath: /external, readOnly: true}
            - {name: tmp, mountPath: /tmp}
      volumes:
        - name: work
          hostPath: {path: $node_parent/work, type: Directory}
        - name: git
          hostPath: {path: $node_parent/git/.git, type: Directory}
        - name: external
          hostPath: {path: $node_parent/external, type: Directory}
        - name: tmp
          emptyDir: {medium: Memory, sizeLimit: 1Gi}
EOF
minikube -p "$profile" kubectl -- -n "$namespace" wait --for=condition=complete job/s2fp-replay --timeout=24h
minikube -p "$profile" kubectl -- -n "$namespace" logs job/s2fp-replay
pod_image_id="$(minikube -p "$profile" kubectl -- -n "$namespace" get pod -l job-name=s2fp-replay -o jsonpath='{.items[0].status.containerStatuses[0].imageID}')"
if [[ "$pod_image_id" != "$node_image_id" ]]; then
  echo "Job pod used a different image ID from the verified loaded image" >&2
  exit 1
fi
minikube -p "$profile" kubectl -- -n "$namespace" delete job s2fp-replay
minikube -p "$profile" ssh -- "sudo tar -C '$node_parent/work' -czf '$node_parent/results.tgz' runs/run-001/replay-report.json runs/run-001/complete runs/run-001/selected && sudo chown docker:docker '$node_parent/results.tgz'"
minikube -p "$profile" cp "$node:$node_parent/results.tgz" "$work/results.tgz"
tar -C "$work" -xzf "$work/results.tgz"
rm -f "$work/results.tgz"
printf 'docker_image_id %s\npod_image_id %s\n' "$image_id" "$pod_image_id" > "$work/image-identity.txt"
minikube -p "$profile" ssh -- "sudo rm -rf '$node_parent'"
node_parent=""
