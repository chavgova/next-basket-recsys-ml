#!/usr/bin/env python3
"""
Lightweight zero-dependency local web server for K8s Watch.
Queries the active kubectl context (e.g. kind-kind) and serves a live dashboard.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

STATIC_DIR = Path(__file__).resolve().parent


def run_kubectl(args: list[str], timeout: int = 8) -> tuple[bool, str]:
    """Run a kubectl command and return (ok, stdout_or_stderr)."""
    try:
        proc = subprocess.run(
            ["kubectl", *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode == 0:
            return True, proc.stdout
        return False, (proc.stderr or proc.stdout).strip()
    except FileNotFoundError:
        return False, "kubectl not found in PATH"
    except subprocess.TimeoutExpired:
        return False, f"kubectl {' '.join(args)} timed out after {timeout}s"


def get_json_resource(args: list[str]) -> dict:
    ok, out = run_kubectl([*args, "-o", "json"])
    if not ok:
        return {"items": [], "error": out}
    try:
        return json.loads(out)
    except json.JSONDecodeError as exc:
        return {"items": [], "error": f"Invalid JSON from kubectl: {exc}"}


def summarize_pod(pod: dict) -> dict:
    meta = pod.get("metadata", {})
    spec = pod.get("spec", {})
    status = pod.get("status", {})

    container_statuses = status.get("containerStatuses") or []
    ready_count = sum(1 for c in container_statuses if c.get("ready"))
    total_containers = len(spec.get("containers") or [])
    restarts = sum(c.get("restartCount", 0) for c in container_statuses)

    phase = status.get("phase", "Unknown")
    state_reason = phase

    if meta.get("deletionTimestamp"):
        state_reason = "Terminating"
    else:
        for cs in container_statuses:
            state = cs.get("state", {})
            if "waiting" in state and state["waiting"].get("reason"):
                state_reason = state["waiting"]["reason"]
                break
            if "terminated" in state and state["terminated"].get("reason"):
                state_reason = state["terminated"]["reason"]
                break

    owners = [
        {"kind": o.get("kind"), "name": o.get("name")}
        for o in (meta.get("ownerReferences") or [])
    ]

    containers = []
    for c in spec.get("containers") or []:
        cs = next((s for s in container_statuses if s.get("name") == c.get("name")), {})
        state = cs.get("state", {})
        c_state = "Unknown"
        c_detail = ""
        if "running" in state:
            c_state = "Running"
        elif "waiting" in state:
            c_state = state["waiting"].get("reason", "Waiting")
            c_detail = state["waiting"].get("message", "")
        elif "terminated" in state:
            c_state = state["terminated"].get("reason", "Terminated")
            c_detail = state["terminated"].get("message", "")

        containers.append(
            {
                "name": c.get("name"),
                "image": c.get("image"),
                "ready": bool(cs.get("ready", False)),
                "restarts": cs.get("restartCount", 0),
                "state": c_state,
                "detail": c_detail,
                "ports": [p.get("containerPort") for p in (c.get("ports") or [])],
            }
        )

    return {
        "uid": meta.get("uid"),
        "name": meta.get("name"),
        "namespace": meta.get("namespace"),
        "labels": meta.get("labels") or {},
        "createdAt": meta.get("creationTimestamp"),
        "terminating": bool(meta.get("deletionTimestamp")),
        "phase": phase,
        "status": state_reason,
        "ready": f"{ready_count}/{total_containers}",
        "readyCount": ready_count,
        "totalContainers": total_containers,
        "restarts": restarts,
        "nodeName": spec.get("nodeName") or "Unscheduled",
        "podIP": status.get("podIP") or "-",
        "owners": owners,
        "containers": containers,
    }


def summarize_deployment(dep: dict) -> dict:
    meta = dep.get("metadata", {})
    spec = dep.get("spec", {})
    status = dep.get("status", {})
    desired = spec.get("replicas", 1)
    ready = status.get("readyReplicas", 0)
    available = status.get("availableReplicas", 0)
    updated = status.get("updatedReplicas", 0)
    selector = (spec.get("selector") or {}).get("matchLabels") or {}

    return {
        "uid": meta.get("uid"),
        "name": meta.get("name"),
        "namespace": meta.get("namespace"),
        "labels": meta.get("labels") or {},
        "selector": selector,
        "createdAt": meta.get("creationTimestamp"),
        "desired": desired,
        "ready": ready,
        "available": available,
        "updated": updated,
        "images": [
            c.get("image")
            for c in ((spec.get("template") or {}).get("spec") or {}).get("containers", [])
        ],
    }


def summarize_replicaset(rs: dict) -> dict:
    meta = rs.get("metadata", {})
    spec = rs.get("spec", {})
    status = rs.get("status", {})
    owners = [
        {"kind": o.get("kind"), "name": o.get("name")}
        for o in (meta.get("ownerReferences") or [])
    ]
    return {
        "name": meta.get("name"),
        "namespace": meta.get("namespace"),
        "desired": spec.get("replicas", 0),
        "ready": status.get("readyReplicas", 0),
        "owners": owners,
    }


def summarize_service(svc: dict) -> dict:
    meta = svc.get("metadata", {})
    spec = svc.get("spec", {})
    ports = []
    for p in spec.get("ports") or []:
        entry = f"{p.get('port')}->{p.get('targetPort')}"
        if p.get("nodePort"):
            entry += f" (NodePort {p.get('nodePort')})"
        ports.append(entry)
    return {
        "name": meta.get("name"),
        "namespace": meta.get("namespace"),
        "type": spec.get("type", "ClusterIP"),
        "clusterIP": spec.get("clusterIP", "-"),
        "selector": spec.get("selector") or {},
        "ports": ports,
    }


def summarize_node(node: dict) -> dict:
    meta = node.get("metadata", {})
    status = node.get("status", {})
    conditions = status.get("conditions") or []
    ready_cond = next((c for c in conditions if c.get("type") == "Ready"), {})
    ready = ready_cond.get("status") == "True"
    info = status.get("nodeInfo") or {}
    capacity = status.get("capacity") or {}
    labels = meta.get("labels") or {}
    roles = [
        k.replace("node-role.kubernetes.io/", "")
        for k in labels
        if k.startswith("node-role.kubernetes.io/")
    ] or ["worker"]
    addresses = {a.get("type"): a.get("address") for a in (status.get("addresses") or [])}

    return {
        "name": meta.get("name"),
        "ready": ready,
        "roles": roles,
        "kubeletVersion": info.get("kubeletVersion", "-"),
        "containerRuntime": info.get("containerRuntimeVersion", "-"),
        "cpu": capacity.get("cpu", "-"),
        "memory": capacity.get("memory", "-"),
        "internalIP": addresses.get("InternalIP", "-"),
        "createdAt": meta.get("creationTimestamp"),
    }


def summarize_event(ev: dict) -> dict:
    meta = ev.get("metadata", {})
    involved = ev.get("involvedObject") or {}
    ts = (
        ev.get("lastTimestamp")
        or ev.get("eventTime")
        or meta.get("creationTimestamp")
        or ""
    )
    return {
        "uid": meta.get("uid"),
        "namespace": meta.get("namespace"),
        "type": ev.get("type", "Normal"),
        "reason": ev.get("reason", ""),
        "message": ev.get("message", ""),
        "count": ev.get("count", 1),
        "timestamp": ts,
        "objectKind": involved.get("kind", ""),
        "objectName": involved.get("name", ""),
        "source": (ev.get("source") or {}).get("component", ""),
    }


def fetch_cluster_snapshot(namespace: str) -> dict:
    ns_args = ["--all-namespaces"] if namespace == "_all" else ["-n", namespace]

    with concurrent.futures.ThreadPoolExecutor(max_workers=7) as pool:
        f_ctx = pool.submit(run_kubectl, ["config", "current-context"])
        f_ns = pool.submit(get_json_resource, ["get", "namespaces"])
        f_nodes = pool.submit(get_json_resource, ["get", "nodes"])
        f_deps = pool.submit(get_json_resource, ["get", "deployments", *ns_args])
        f_rs = pool.submit(get_json_resource, ["get", "replicasets", *ns_args])
        f_pods = pool.submit(get_json_resource, ["get", "pods", *ns_args])
        f_svcs = pool.submit(get_json_resource, ["get", "services", *ns_args])
        f_events = pool.submit(get_json_resource, ["get", "events", *ns_args])

        ctx_ok, ctx_out = f_ctx.result()
        raw_ns = f_ns.result()
        raw_nodes = f_nodes.result()
        raw_deps = f_deps.result()
        raw_rs = f_rs.result()
        raw_pods = f_pods.result()
        raw_svcs = f_svcs.result()
        raw_events = f_events.result()

    errors = [
        err
        for err in [
            None if ctx_ok else ctx_out,
            raw_ns.get("error"),
            raw_nodes.get("error"),
            raw_deps.get("error"),
            raw_pods.get("error"),
        ]
        if err
    ]

    namespaces = sorted(
        [n.get("metadata", {}).get("name") for n in raw_ns.get("items", []) if n.get("metadata", {}).get("name")]
    )
    nodes = [summarize_node(n) for n in raw_nodes.get("items", [])]
    deployments = [summarize_deployment(d) for d in raw_deps.get("items", [])]
    replicasets = [summarize_replicaset(r) for r in raw_rs.get("items", [])]
    pods = [summarize_pod(p) for p in raw_pods.get("items", [])]
    services = [summarize_service(s) for s in raw_svcs.get("items", [])]

    events = [summarize_event(e) for e in raw_events.get("items", [])]
    events.sort(key=lambda e: e.get("timestamp") or "", reverse=True)
    events = events[:60]

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "context": ctx_out.strip() if ctx_ok else "unavailable",
        "selectedNamespace": namespace,
        "namespaces": namespaces,
        "nodes": nodes,
        "deployments": deployments,
        "replicasets": replicasets,
        "pods": pods,
        "services": services,
        "events": events,
        "errors": errors,
    }


class K8sWatchHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def log_message(self, format: str, *args) -> None:
        # Keep console output clean; only log errors.
        pass

    def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)

        if parsed.path == "/api/cluster":
            qs = parse_qs(parsed.query)
            namespace = (qs.get("namespace") or ["default"])[0]
            snapshot = fetch_cluster_snapshot(namespace)
            self._send_json(snapshot)
            return

        if parsed.path == "/api/logs":
            qs = parse_qs(parsed.query)
            namespace = (qs.get("namespace") or ["default"])[0]
            pod = (qs.get("pod") or [""])[0]
            tail = (qs.get("tail") or ["120"])[0]
            if not pod:
                self._send_json({"error": "Missing 'pod' query parameter"}, HTTPStatus.BAD_REQUEST)
                return
            ok, out = run_kubectl(["logs", "-n", namespace, pod, f"--tail={tail}"], timeout=8)
            self._send_json({"pod": pod, "namespace": namespace, "ok": ok, "logs": out})
            return

        if parsed.path == "/":
            self.path = "/index.html"

        super().do_GET()


def main() -> None:
    parser = argparse.ArgumentParser(description="K8s Watch — local Kind cluster visualizer")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8090, help="Bind port (default: 8090)")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), K8sWatchHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"🔭 K8s Watch running at {url}")
    print("   Auto-refreshing dashboard for your active kubectl context. Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n👋 Stopping K8s Watch...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
