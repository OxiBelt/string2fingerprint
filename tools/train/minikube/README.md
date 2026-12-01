# Manual minikube replay

Builds the four release examples and packages the replay, training, robustness,
and frozen baseline files into a Linux image. Both base images use the pinned
digests already used by `tests/docker/Dockerfile`. Python 3 and its standard
library are installed in the pinned Debian runtime image; no separate Python
base image or unverified Python digest is used.

Run from any directory, supplying a new empty work directory outside the
checkout and one or more preset names:

```sh
tools/train/minikube/run.sh /tmp/s2fp-minikube --only default compact
tools/train/minikube/run.sh /tmp/s2fp-minikube-smoke --smoke --only compact

# A separately reviewed external corpus, kept outside the checkout:
tools/train/minikube/run.sh /tmp/s2fp-external \
  --external-corpus /private/reviewed.bin \
  --external-manifest /private/reviewed.json --only default
```

The wrapper builds the image with Docker, starts only the `s2fp-replay`
minikube profile, then runs the equivalent of:

```sh
python3 -B tools/train/replay.py --work /work --only default compact \
  --binaries /usr/local/bin
```

The requested work directory must be empty and remains owner-only on the
host. The wrapper creates a shallow, two-commit Git metadata snapshot for
the current branch and transfers it to the isolated node. The Job then
writes its generated data to a private node directory.
After completion, only the aggregate report, selected models, and golden
vectors are copied back. Generated and external corpora are never baked into
the image; a supplied external source is copied to a private node path and
mounted read-only. The pod runs as UID/GID 65532, has no service account token, drops
all capabilities, cannot escalate privileges, and has a read-only root file
system. A namespace network policy denies egress. `kubectl logs`
contains replay progress and selected model hashes; corpus samples are not
printed. Temporary node inputs are removed after success or failure. Aggregate
reports and model artifacts are written under `runs/` in the work directory.
Node data and metadata directories are restricted to their owner. Their
parents grant traverse-only access so the rootless kubelet can mount them;
the copied Git metadata and external files remain unreadable to other node
users. This dedicated local profile is not a security
boundary against a privileged workload with node host-path access.

For local-versus-minikube comparison, run the same preset list locally with
the same replay source and then compare the two work directories:

```sh
python3 -B tools/train/replay.py --work /tmp/s2fp-local --only default compact
python3 -B tools/train/minikube/compare.py /tmp/s2fp-local /tmp/s2fp-minikube
```

When the local presets were built in separate attempts, pass each completed
run directory with `--additional-local`. The command combines their model
rows only when the recorded source inputs are identical.

The comparison reports canonical aggregate digests and checks source/corpus
digests, a digest of the relevant training and scoring source, normalized
tuning-measurement digests, base and selected model digests, generated golden
vectors, and aggregate validation, tuning, test, and guardrail metrics. Reports
also record the frozen base digest, run-local restated base digest, and library
requirement used for each preset. Both local and minikube runs verify frozen
hashes and restate copies with the same `model_info` executable.

To regenerate and compare all eight active architecture/preset records, run
the following on both an x86-64 host and an Arm64 host. Minikube uses the local
Docker architecture. Each preset gets an independent working directory:

```sh
for preset in default compact large strict; do
  local_work="/tmp/s2fp-local-${preset}"
  cluster_work="/tmp/s2fp-minikube-${preset}"
  python3 -B tools/train/replay.py --work "$local_work" --only "$preset"
  tools/train/minikube/run.sh "$cluster_work" --only "$preset"
  python3 -B tools/train/minikube/compare.py "$local_work" "$cluster_work"
done
```

The executables used by each side are recorded by digest; their bytes may differ
between native and image builds, so source and result parity are checked
separately. The runner records the built Docker image and pod image IDs in
`image-identity.txt`, after checking the node's root filesystem and runtime
configuration against the local build and the Job's image ID against the
loaded node image. The comparator rejects incomplete or empty model
artifacts and paths outside a completed run. It never emits sample contents.
Run this manual path where Docker and minikube use the intended local setup.
It creates or reuses the named profile and leaves it available after the job
finishes.
