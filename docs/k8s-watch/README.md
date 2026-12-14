# K8s Watch — Kind Cluster Visualizer

WARNING: THIS IS AN AI GENERATED APP AND THE QUALITY OR CORRECTNESS IS NOT GUARANTEED! USE AT YOUR OWN RISK.


A lightweight, zero-dependency local web dashboard that auto-refreshes and visualizes your Kind Kubernetes cluster in real time.

## Features
- **Auto-refreshing live view** (`1s`, `2s`, `5s`, `10s`, or Pause) of your active `kubectl` context.
- **Workloads & Pod Topology**: Groups Pods under their Deployments with live status indicators (`Running`, `Pending`, `Terminating`, `ImagePullBackOff`, etc.).
- **Live Cluster Changes ticker**: Highlights pod creations, state transitions, and terminations as they happen (great alongside `scripts/chaos-monkey.sh`).
- **Cluster Events stream**: Shows live Kubernetes events (`Scheduled`, `Pulling`, `Started`, `Killing`, `BackOff`, etc.) with `All` / `Warnings` filtering.
- **Pod Inspector & Logs**: Click any pod card to inspect its metadata, container states, and live `kubectl logs`.

## Usage

No extra packages are required—only `python3` and `kubectl`.

```shell
python3 docs/k8s-watch/server.py
```

Then open **http://127.0.0.1:8090** in your browser.

To use a custom port:
```shell
python3 docs/k8s-watch/server.py --port 8095
```
