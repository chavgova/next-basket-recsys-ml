const PACING = {
  EVENT_DRIP_MS: 1100,
  CHANGE_DRIP_MS: 950,
  GHOST_DURATION_MS: 3400,
  SNAPSHOT_REVEAL_DELAY_MS: 700,
  BIRTH_PENDING_MS: 2000,
  BIRTH_CREATING_MS: 2200,
};

const state = {
  namespace: "default",
  intervalMs: 3000,
  paused: false,
  eventFilter: "all",
  timerId: null,
  previousPods: new Map(), // uid -> full pod snapshot + depKey
  newlyAddedUids: new Set(),
  statusChangedUids: new Set(),
  podBirthStages: new Map(), // uid -> { stage, timers }
  ghostPods: [], // { pod, depKey, expiresAt }
  seenEventUids: new Set(),
  displayedEvents: [],
  pendingEvents: [],
  eventDripTimer: null,
  hasLoadedOnce: false,
  changes: [],
  pendingChanges: [],
  changeDripTimer: null,
  prevStats: {},
  activePod: null,
  lastSnapshot: null,
  revealTimerId: null,
};

const els = {
  contextName: document.getElementById("context-name"),
  nsSelect: document.getElementById("namespace-select"),
  intervalSelect: document.getElementById("interval-select"),
  togglePause: document.getElementById("toggle-pause"),
  refreshNow: document.getElementById("refresh-now"),
  liveIndicator: document.getElementById("live-indicator"),
  lastUpdated: document.getElementById("last-updated"),
  errorBanner: document.getElementById("error-banner"),
  statNodes: document.getElementById("stat-nodes"),
  statNodesSub: document.getElementById("stat-nodes-sub"),
  statDeployments: document.getElementById("stat-deployments"),
  statDeploymentsSub: document.getElementById("stat-deployments-sub"),
  statPods: document.getElementById("stat-pods"),
  statPodsSub: document.getElementById("stat-pods-sub"),
  statServices: document.getElementById("stat-services"),
  statServicesSub: document.getElementById("stat-services-sub"),
  statWarnings: document.getElementById("stat-warnings"),
  statWarningsSub: document.getElementById("stat-warnings-sub"),
  changesFeed: document.getElementById("changes-feed"),
  clearChanges: document.getElementById("clear-changes"),
  topology: document.getElementById("topology-container"),
  nodes: document.getElementById("nodes-container"),
  services: document.getElementById("services-container"),
  events: document.getElementById("events-container"),
  modal: document.getElementById("pod-modal"),
  modalBackdrop: document.getElementById("modal-backdrop"),
  modalClose: document.getElementById("modal-close"),
  modalPodName: document.getElementById("modal-pod-name"),
  modalPodMeta: document.getElementById("modal-pod-meta"),
  modalPodDetails: document.getElementById("modal-pod-details"),
  modalPodLogs: document.getElementById("modal-pod-logs"),
  modalRefreshLogs: document.getElementById("modal-refresh-logs"),
};

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatAge(iso) {
  if (!iso) return "-";
  const diffSec = Math.max(0, Math.floor((Date.now() - new Date(iso).getTime()) / 1000));
  if (diffSec < 60) return `${diffSec}s`;
  if (diffSec < 3600) return `${Math.floor(diffSec / 60)}m${diffSec % 60}s`;
  if (diffSec < 86400) return `${Math.floor(diffSec / 3600)}h${Math.floor((diffSec % 3600) / 60)}m`;
  return `${Math.floor(diffSec / 86400)}d`;
}

function classifyPodStatus(pod) {
  const s = (pod.status || "").toLowerCase();
  if (pod.terminating || s === "terminating") return "terminating";
  if (s === "running" && pod.readyCount === pod.totalContainers && pod.totalContainers > 0) return "running";
  if (s === "succeeded" || s === "completed") return "running";
  if (
    s.includes("backoff") ||
    s.includes("err") ||
    s.includes("fail") ||
    s.includes("oom")
  ) {
    return "error";
  }
  return "pending";
}

function resolvePodDepKey(pod, rsToDep) {
  for (const owner of pod.owners || []) {
    if (owner.kind === "ReplicaSet") {
      const mapped = rsToDep.get(`${pod.namespace}/${owner.name}`);
      if (mapped) return mapped;
    }
  }
  return null;
}

function buildRsToDepMap(replicasets) {
  const rsToDep = new Map();
  for (const rs of replicasets || []) {
    const depOwner = (rs.owners || []).find((o) => o.kind === "Deployment");
    if (depOwner) {
      rsToDep.set(`${rs.namespace}/${rs.name}`, `${rs.namespace}/${depOwner.name}`);
    }
  }
  return rsToDep;
}

function enqueueChange(change) {
  state.pendingChanges.push(change);
  if (!state.changeDripTimer) {
    state.changeDripTimer = setTimeout(dripNextChange, PACING.CHANGE_DRIP_MS);
  }
}

function dripNextChange() {
  state.changeDripTimer = null;
  if (state.pendingChanges.length === 0) return;

  const next = state.pendingChanges.shift();
  const entry = { ...next, isNew: true };
  state.changes.unshift(entry);
  state.changes = state.changes.slice(0, 20);
  renderChanges();

  // Clear isNew flag after animation so subsequent re-renders don't replay it
  setTimeout(() => {
    entry.isNew = false;
  }, 1300);

  if (state.pendingChanges.length > 0) {
    state.changeDripTimer = setTimeout(dripNextChange, PACING.CHANGE_DRIP_MS);
  }
}

function clearPodBirthStage(uid) {
  const entry = state.podBirthStages.get(uid);
  if (!entry) return;
  for (const t of entry.timers) clearTimeout(t);
  state.podBirthStages.delete(uid);
}

function clearAllBirthStages() {
  for (const uid of Array.from(state.podBirthStages.keys())) {
    clearPodBirthStage(uid);
  }
}

function startPodBirthStaging(pod) {
  clearPodBirthStage(pod.uid);

  const rerenderFromLastSnapshot = () => {
    if (!state.lastSnapshot) return;
    const rsToDep = buildRsToDepMap(state.lastSnapshot.replicasets);
    renderTopology(state.lastSnapshot, rsToDep);
    renderStats(state.lastSnapshot);
  };

  const t1 = setTimeout(() => {
    const entry = state.podBirthStages.get(pod.uid);
    if (!entry) return;
    entry.stage = "ContainerCreating";
    state.newlyAddedUids = new Set();
    state.statusChangedUids = new Set([pod.uid]);
    enqueueChange({
      kind: "changed",
      icon: "⚙️",
      text: `${pod.name}: Pending → ContainerCreating`,
      time: new Date().toLocaleTimeString(),
    });
    rerenderFromLastSnapshot();
  }, PACING.BIRTH_PENDING_MS);

  const t2 = setTimeout(() => {
    if (!state.podBirthStages.has(pod.uid)) return;
    clearPodBirthStage(pod.uid);
    state.newlyAddedUids = new Set();
    state.statusChangedUids = new Set([pod.uid]);
    enqueueChange({
      kind: "added",
      icon: "🚀",
      text: `${pod.name}: ContainerCreating → Running`,
      time: new Date().toLocaleTimeString(),
    });
    rerenderFromLastSnapshot();
  }, PACING.BIRTH_PENDING_MS + PACING.BIRTH_CREATING_MS);

  state.podBirthStages.set(pod.uid, {
    stage: "Pending",
    timers: [t1, t2],
  });
}

function getEffectivePod(pod) {
  const birth = state.podBirthStages.get(pod.uid);
  if (!birth) return pod;
  // Never mask real errors or terminating state
  const realCls = classifyPodStatus(pod);
  if (pod.terminating || realCls === "terminating" || realCls === "error") {
    clearPodBirthStage(pod.uid);
    return pod;
  }
  return {
    ...pod,
    status: birth.stage,
    readyCount: 0,
    ready: `0/${pod.totalContainers}`,
  };
}

function diffPods(pods, rsToDep) {
  const current = new Map();
  for (const p of pods) {
    current.set(p.uid, {
      pod: p,
      depKey: resolvePodDepKey(p, rsToDep),
      name: p.name,
      status: p.status,
      namespace: p.namespace,
    });
  }

  state.newlyAddedUids = new Set();
  state.statusChangedUids = new Set();

  const nowMs = Date.now();
  state.ghostPods = state.ghostPods.filter((g) => g.expiresAt > nowMs && !current.has(g.pod.uid));

  if (state.hasLoadedOnce) {
    const now = new Date().toLocaleTimeString();

    for (const [uid, entry] of current.entries()) {
      const prev = state.previousPods.get(uid);
      if (!prev) {
        state.newlyAddedUids.add(uid);
        const realCls = classifyPodStatus(entry.pod);
        if (!entry.pod.terminating && realCls !== "terminating" && realCls !== "error") {
          startPodBirthStaging(entry.pod);
          enqueueChange({
            kind: "added",
            icon: "✨",
            text: `${entry.name} created (Pending)`,
            time: now,
          });
        } else {
          enqueueChange({
            kind: "added",
            icon: "✨",
            text: `${entry.name} created (${entry.status})`,
            time: now,
          });
        }
      } else if (prev.status !== entry.status && !state.podBirthStages.has(uid)) {
        state.statusChangedUids.add(uid);
        const isTerm = entry.status === "Terminating";
        enqueueChange({
          kind: isTerm ? "removed" : "changed",
          icon: isTerm ? "💀" : "🔄",
          text: `${entry.name}: ${prev.status} → ${entry.status}`,
          time: now,
        });
      }
    }

    for (const [uid, prev] of state.previousPods.entries()) {
      if (!current.has(uid)) {
        clearPodBirthStage(uid);
        state.ghostPods.push({
          pod: { ...prev.pod, status: "Removed", terminating: true },
          depKey: prev.depKey,
          expiresAt: nowMs + PACING.GHOST_DURATION_MS,
        });
        enqueueChange({
          kind: "removed",
          icon: "🗑️",
          text: `${prev.name} removed`,
          time: now,
        });
      }
    }
  }

  state.previousPods = current;
  state.hasLoadedOnce = true;
}

function renderChanges() {
  if (state.changes.length === 0) {
    els.changesFeed.innerHTML =
      '<div class="empty-inline">Watching for pod births, state changes, and terminations…</div>';
    return;
  }

  els.changesFeed.innerHTML = state.changes
    .map(
      (c, idx) =>
        `<div class="change-chip ${c.kind} ${idx === 0 && c.isNew ? "chip-new" : ""}">
          <span>${c.icon}</span>
          <span class="mono">${escapeHtml(c.text)}</span>
          <span style="color: var(--text-muted); font-size: 11px;">${escapeHtml(c.time)}</span>
        </div>`
    )
    .join("");
}

function updateNamespacesDropdown(namespaces) {
  if (!namespaces || namespaces.length === 0) return;
  const currentVal = state.namespace;
  const options = ['<option value="_all">All Namespaces</option>'].concat(
    namespaces.map((ns) => `<option value="${escapeHtml(ns)}">${escapeHtml(ns)}</option>`)
  );
  els.nsSelect.innerHTML = options.join("");
  if (currentVal === "_all" || namespaces.includes(currentVal)) {
    els.nsSelect.value = currentVal;
  } else {
    els.nsSelect.value = "default";
    state.namespace = "default";
  }
}

function updateStatValue(el, key, newValue) {
  const prev = state.prevStats[key];
  el.textContent = newValue;
  if (prev !== undefined && prev !== newValue) {
    const card = el.closest(".stat-card");
    if (card) {
      card.classList.remove("stat-updated");
      void card.offsetWidth; // restart animation
      card.classList.add("stat-updated");
    }
  }
  state.prevStats[key] = newValue;
}

function renderStats(data) {
  const readyNodes = data.nodes.filter((n) => n.ready).length;
  updateStatValue(els.statNodes, "nodes", `${readyNodes}/${data.nodes.length}`);
  els.statNodesSub.textContent = data.nodes.map((n) => n.name).join(", ") || "No nodes";

  const healthyDeps = data.deployments.filter((d) => d.ready === d.desired && d.desired > 0).length;
  updateStatValue(els.statDeployments, "deployments", `${healthyDeps}/${data.deployments.length}`);
  els.statDeploymentsSub.textContent =
    data.deployments.length === 0
      ? "None in namespace"
      : `${data.deployments.reduce((acc, d) => acc + d.ready, 0)}/${data.deployments.reduce(
          (acc, d) => acc + d.desired,
          0
        )} desired replicas ready`;

  const effectivePods = data.pods.map(getEffectivePod);
  const runningPods = effectivePods.filter((p) => classifyPodStatus(p) === "running").length;
  const issuePods = effectivePods.filter((p) => ["error", "terminating"].includes(classifyPodStatus(p))).length;
  updateStatValue(els.statPods, "pods", `${runningPods}/${data.pods.length}`);
  els.statPodsSub.textContent =
    issuePods > 0 ? `${issuePods} terminating or failing` : "All pods healthy or starting";

  updateStatValue(els.statServices, "services", String(data.services.length));
  els.statServicesSub.textContent =
    data.services.map((s) => s.name).slice(0, 3).join(", ") || "No services";

  const warnings = state.displayedEvents.filter((e) => e.type === "Warning").length;
  updateStatValue(els.statWarnings, "warnings", String(warnings));
  els.statWarningsSub.textContent = `${state.displayedEvents.length} shown${
    state.pendingEvents.length > 0 ? ` (+${state.pendingEvents.length} queued)` : ""
  }`;
}

function renderPodCard(pod, isGhost = false) {
  const cls = isGhost ? "terminating" : classifyPodStatus(pod);
  let animClass = "";
  if (isGhost) {
    animClass = "anim-ghost-exit";
  } else if (state.newlyAddedUids.has(pod.uid)) {
    animClass = "anim-enter";
  } else if (state.statusChangedUids.has(pod.uid)) {
    animClass = "anim-changed";
  }

  return `
    <div class="pod-card status-${cls} ${animClass}" data-pod-uid="${escapeHtml(pod.uid)}" data-pod-cls="${cls}" ${
    isGhost ? 'data-ghost="true"' : 'title="Click to inspect pod & logs"'
  }>
      <div class="pod-top">
        <div class="pod-name-wrap">
          <span class="pod-indicator ${cls}" aria-hidden="true"></span>
          <span class="pod-name">${escapeHtml(pod.name)}</span>
        </div>
        <span class="status-badge ${cls}">${isGhost ? "💥 Killed" : escapeHtml(pod.status)}</span>
      </div>
      <div class="pod-meta">
        <span>Ready: ${escapeHtml(pod.ready)}</span>
        <span>Restarts: ${pod.restarts}</span>
        <span>Age: ${formatAge(pod.createdAt)}</span>
        <span>IP: ${escapeHtml(pod.podIP)}</span>
      </div>
    </div>
  `;
}

let connectorAnimRaf = null;

function drawTopologyConnectors() {
  document.querySelectorAll(".workload-group[data-has-connectors='true']").forEach((group) => {
    const svg = group.querySelector(".topology-svg");
    const grid = group.querySelector(".pods-grid");
    if (!svg || !grid) return;

    const wrapRect = svg.getBoundingClientRect();
    if (wrapRect.width <= 0) return;

    const cards = Array.from(grid.querySelectorAll(".pod-card"));
    if (cards.length === 0) {
      svg.innerHTML = "";
      return;
    }

    const startX = wrapRect.width / 2;
    const startY = 4;
    const endY = wrapRect.height - 2;
    const midY = wrapRect.height * 0.55;

    svg.setAttribute("viewBox", `0 0 ${wrapRect.width} ${wrapRect.height}`);

    const existingBg = svg.querySelectorAll(".flow-path-bg");
    const existingFg = svg.querySelectorAll(".flow-path");
    const existingHub = svg.querySelector(".flow-hub-dot");
    const canUpdateInPlace =
      existingBg.length === cards.length &&
      existingFg.length === cards.length &&
      existingHub !== null;

    if (canUpdateInPlace) {
      cards.forEach((card, i) => {
        const cardRect = card.getBoundingClientRect();
        const targetX = cardRect.left + cardRect.width / 2 - wrapRect.left;
        const cls = card.getAttribute("data-pod-cls") || "pending";
        const d = `M ${startX.toFixed(1)} ${startY} C ${startX.toFixed(1)} ${midY.toFixed(1)}, ${targetX.toFixed(
          1
        )} ${(midY - 6).toFixed(1)}, ${targetX.toFixed(1)} ${endY}`;
        existingBg[i].setAttribute("d", d);
        existingFg[i].setAttribute("d", d);
        existingFg[i].setAttribute("class", `flow-path ${cls}`);
      });
      existingHub.setAttribute("cx", startX.toFixed(1));
      existingHub.setAttribute("cy", String(startY));
      return;
    }

    const paths = [];
    for (const card of cards) {
      const cardRect = card.getBoundingClientRect();
      const targetX = cardRect.left + cardRect.width / 2 - wrapRect.left;
      const cls = card.getAttribute("data-pod-cls") || "pending";
      const d = `M ${startX.toFixed(1)} ${startY} C ${startX.toFixed(1)} ${midY.toFixed(1)}, ${targetX.toFixed(
        1
      )} ${(midY - 6).toFixed(1)}, ${targetX.toFixed(1)} ${endY}`;
      paths.push(`<path class="flow-path-bg" d="${d}" />`);
      paths.push(`<path class="flow-path ${cls}" d="${d}" />`);
    }

    paths.push(`<circle class="flow-hub-dot" cx="${startX.toFixed(1)}" cy="${startY}" r="4.5" />`);
    svg.innerHTML = paths.join("");
  });
}

function animateConnectorsFor(durationMs) {
  if (connectorAnimRaf) cancelAnimationFrame(connectorAnimRaf);
  const endTime = performance.now() + durationMs;

  function step(now) {
    drawTopologyConnectors();
    if (now < endTime) {
      connectorAnimRaf = requestAnimationFrame(step);
    } else {
      connectorAnimRaf = null;
    }
  }
  connectorAnimRaf = requestAnimationFrame(step);
}

function capturePodPositions() {
  const positions = new Map();
  els.topology.querySelectorAll(".pod-card[data-pod-uid]").forEach((card) => {
    const uid = card.getAttribute("data-pod-uid");
    const rect = card.getBoundingClientRect();
    positions.set(uid, { left: rect.left, top: rect.top });
  });
  return positions;
}

function animatePodRearrangement(prevPositions) {
  let anyMoved = false;
  const durationMs = 1150;

  els.topology.querySelectorAll(".pod-card[data-pod-uid]").forEach((card) => {
    if (card.classList.contains("anim-enter") || card.classList.contains("anim-ghost-exit")) {
      return;
    }
    const uid = card.getAttribute("data-pod-uid");
    const prev = prevPositions.get(uid);
    if (!prev) return;

    const next = card.getBoundingClientRect();
    const dx = prev.left - next.left;
    const dy = prev.top - next.top;
    if (Math.abs(dx) < 1.5 && Math.abs(dy) < 1.5) return;

    anyMoved = true;
    card.style.transition = "none";
    card.style.transform = `translate(${dx}px, ${dy}px)`;
    // Force reflow so the browser registers the inverted start position
    void card.offsetWidth;
    card.style.transition = `transform ${durationMs}ms cubic-bezier(0.22, 1, 0.36, 1)`;
    card.style.transform = "translate(0, 0)";

    setTimeout(() => {
      card.style.transition = "";
      card.style.transform = "";
    }, durationMs + 60);
  });

  if (anyMoved) {
    animateConnectorsFor(durationMs + 100);
  } else {
    requestAnimationFrame(drawTopologyConnectors);
  }
}

function renderTopology(data, rsToDep) {
  // Group pods by Deployment key
  const podsByDep = new Map();
  const standalonePods = [];

  for (const rawPod of data.pods) {
    const pod = getEffectivePod(rawPod);
    const depKey = resolvePodDepKey(pod, rsToDep);
    if (depKey) {
      if (!podsByDep.has(depKey)) podsByDep.set(depKey, []);
      podsByDep.get(depKey).push({ pod, isGhost: false });
    } else {
      standalonePods.push({ pod, isGhost: false });
    }
  }

  // Include recently-removed ghost pods so they animate out smoothly
  for (const ghost of state.ghostPods) {
    if (ghost.depKey) {
      if (!podsByDep.has(ghost.depKey)) podsByDep.set(ghost.depKey, []);
      podsByDep.get(ghost.depKey).push({ pod: ghost.pod, isGhost: true });
    } else {
      standalonePods.push({ pod: ghost.pod, isGhost: true });
    }
  }

  const sections = [];

  for (const dep of data.deployments) {
    const key = `${dep.namespace}/${dep.name}`;
    const podEntries = podsByDep.get(key) || [];
    const stagingCount = podEntries.filter(({ pod, isGhost }) => !isGhost && state.podBirthStages.has(pod.uid)).length;
    const visualReady = Math.max(0, dep.ready - stagingCount);
    const isReconciling = visualReady < dep.desired;
    const healthClass =
      visualReady === dep.desired && dep.desired > 0
        ? "healthy"
        : visualReady > 0
        ? "degraded"
        : "down";
    const pct = dep.desired > 0 ? Math.min(100, Math.round((visualReady / dep.desired) * 100)) : 0;

    sections.push(`
      <div class="workload-group ${isReconciling ? "reconciling" : ""}" data-has-connectors="true">
        <div class="workload-header">
          <div>
            <div class="workload-title">
              <span class="kind-pill">Deployment</span>
              <strong class="mono">${escapeHtml(dep.name)}</strong>
              ${
                state.namespace === "_all"
                  ? `<span class="badge-subtle mono">${escapeHtml(dep.namespace)}</span>`
                  : ""
              }
            </div>
            <div class="workload-meta mono">
              Image: ${escapeHtml((dep.images || []).join(", ") || "-")}
            </div>
          </div>
          <span class="replica-badge ${healthClass}">
            ${visualReady}/${dep.desired} Ready${isReconciling ? " · Reconciling" : ""}
          </span>
        </div>
        <div class="replica-bar-track" aria-hidden="true">
          <div class="replica-bar-fill ${healthClass}" style="width: ${pct}%"></div>
        </div>
        ${
          podEntries.length > 0
            ? `<div class="topology-links-wrap" aria-hidden="true"><svg class="topology-svg"></svg></div>`
            : ""
        }
        <div class="pods-grid">
          ${
            podEntries.length > 0
              ? podEntries.map(({ pod, isGhost }) => renderPodCard(pod, isGhost)).join("")
              : '<div class="empty-inline">No pods currently scheduled for this deployment.</div>'
          }
        </div>
      </div>
    `);
  }

  if (standalonePods.length > 0) {
    sections.push(`
      <div class="workload-group">
        <div class="workload-header">
          <div class="workload-title">
            <span class="kind-pill standalone">Standalone / System Pods</span>
            <strong>${standalonePods.filter((p) => !p.isGhost).length} pod(s)</strong>
          </div>
        </div>
        <div class="pods-grid">
          ${standalonePods.map(({ pod, isGhost }) => renderPodCard(pod, isGhost)).join("")}
        </div>
      </div>
    `);
  }

  if (sections.length === 0) {
    els.topology.innerHTML = `<div class="empty-state">No deployments or pods found in namespace <strong>${escapeHtml(
      state.namespace
    )}</strong>.</div>`;
    return;
  }

  const prevPositions = capturePodPositions();
  els.topology.innerHTML = sections.join("");

  // Smoothly FLIP-animate surviving pods into their new positions & track SVG lines at 60fps
  animatePodRearrangement(prevPositions);

  // Attach click handlers for pod inspection (ignore ghosts)
  els.topology.querySelectorAll(".pod-card:not([data-ghost='true'])").forEach((card) => {
    card.addEventListener("click", () => {
      const uid = card.getAttribute("data-pod-uid");
      const pod = data.pods.find((p) => p.uid === uid);
      if (pod) openPodModal(pod);
    });
  });
}

function renderNodes(nodes) {
  if (!nodes.length) {
    els.nodes.innerHTML = '<div class="empty-state">No nodes found.</div>';
    return;
  }
  els.nodes.innerHTML = nodes
    .map(
      (n) => `
      <div class="node-card">
        <div class="node-head">
          <strong class="mono">${escapeHtml(n.name)}</strong>
          <span class="status-badge ${n.ready ? "running" : "error"}">${n.ready ? "Ready" : "NotReady"}</span>
        </div>
        <div class="node-specs">
          <span>Role: ${escapeHtml(n.roles.join(","))}</span>
          <span>IP: ${escapeHtml(n.internalIP)}</span>
          <span>CPU: ${escapeHtml(n.cpu)}</span>
          <span>Mem: ${escapeHtml(n.memory)}</span>
          <span>K8s: ${escapeHtml(n.kubeletVersion)}</span>
          <span>Age: ${formatAge(n.createdAt)}</span>
        </div>
      </div>
    `
    )
    .join("");
}

function renderServices(services) {
  if (!services.length) {
    els.services.innerHTML = '<div class="empty-inline">No services in this namespace.</div>';
    return;
  }
  els.services.innerHTML = services
    .map(
      (s) => `
      <div class="service-row">
        <div>
          <strong class="mono">${escapeHtml(s.name)}</strong>
          <span class="badge-subtle mono" style="margin-left: 6px;">${escapeHtml(s.type)}</span>
        </div>
        <div class="mono" style="color: var(--text-muted);">
          ${escapeHtml(s.clusterIP)} · ${escapeHtml(s.ports.join(", ") || "no ports")}
        </div>
      </div>
    `
    )
    .join("");
}

function ingestEvents(events) {
  if (!state.hasLoadedOnce) {
    state.displayedEvents = events.slice(0, 60);
    for (const e of state.displayedEvents) {
      if (e.uid) state.seenEventUids.add(e.uid);
    }
    renderEvents(state.displayedEvents);
    return;
  }

  // Queue genuinely new events (oldest first so they play in chronological order)
  const fresh = [];
  for (const e of events) {
    const key = e.uid || `${e.objectName}:${e.reason}:${e.timestamp}`;
    if (!state.seenEventUids.has(key)) {
      state.seenEventUids.add(key);
      fresh.push({ ...e, _key: key });
    }
  }
  fresh.reverse();

  if (fresh.length > 0) {
    state.pendingEvents.push(...fresh);
    if (!state.eventDripTimer) {
      state.eventDripTimer = setTimeout(dripNextEvent, PACING.EVENT_DRIP_MS);
    }
  }
}

function dripNextEvent() {
  state.eventDripTimer = null;
  if (state.pendingEvents.length === 0) return;

  const next = state.pendingEvents.shift();
  const entry = { ...next, _justArrived: true };
  state.displayedEvents.unshift(entry);
  state.displayedEvents = state.displayedEvents.slice(0, 60);
  renderEvents(state.displayedEvents);

  if (state.lastSnapshot) {
    renderStats(state.lastSnapshot);
  }

  setTimeout(() => {
    entry._justArrived = false;
  }, 1450);

  if (state.pendingEvents.length > 0) {
    state.eventDripTimer = setTimeout(dripNextEvent, PACING.EVENT_DRIP_MS);
  }
}

function classifyEventStyle(ev) {
  const reason = (ev.reason || "").toLowerCase();
  const isWarn = ev.type === "Warning";

  if (
    reason.includes("kill") ||
    reason.includes("delete") ||
    reason.includes("evict") ||
    reason.includes("preempt") ||
    reason.includes("oom")
  ) {
    return { cls: "ev-killing", icon: "💥" };
  }

  if (
    reason.includes("fail") ||
    reason.includes("backoff") ||
    reason.includes("err") ||
    reason.includes("unhealthy") ||
    reason.includes("crash")
  ) {
    return { cls: "ev-failed", icon: "🚨" };
  }

  if (reason === "started" || reason.includes("ready")) {
    return { cls: "ev-started", icon: "🚀" };
  }

  if (reason.includes("create") || reason === "pulled") {
    return { cls: "ev-created", icon: "✨" };
  }

  if (reason.includes("schedul")) {
    return { cls: "ev-scheduled", icon: "📍" };
  }

  if (reason.includes("pull") || reason.includes("sandbox")) {
    return { cls: "ev-pulling", icon: "⬇️" };
  }

  if (reason.includes("scal")) {
    return { cls: "ev-scaling", icon: "⚖️" };
  }

  if (isWarn) {
    return { cls: "ev-warning", icon: "⚠️" };
  }

  return { cls: "ev-normal", icon: "ℹ️" };
}

function renderEvents(events) {
  const filtered =
    state.eventFilter === "all" ? events : events.filter((e) => e.type === state.eventFilter);

  if (!filtered.length) {
    els.events.innerHTML = '<div class="empty-state">No matching events yet.</div>';
    return;
  }

  els.events.innerHTML = filtered
    .map((e, idx) => {
      const { cls, icon } = classifyEventStyle(e);
      const isNew = idx === 0 && e._justArrived;
      return `
        <div class="event-item ${cls} ${isNew ? "event-new" : ""}">
          <div class="event-head">
            <span class="event-reason">${icon} ${escapeHtml(e.reason || e.type)}${
        e.count > 1 ? ` (×${e.count})` : ""
      }</span>
            <span class="event-time">${formatAge(e.timestamp)} ago</span>
          </div>
          <div class="event-obj">${escapeHtml(e.objectKind)}/${escapeHtml(e.objectName)}</div>
          <div class="event-msg">${escapeHtml(e.message)}</div>
        </div>
      `;
    })
    .join("");
}

async function fetchPodLogs(pod) {
  els.modalPodLogs.textContent = "Loading logs…";
  try {
    const res = await fetch(
      `/api/logs?namespace=${encodeURIComponent(pod.namespace)}&pod=${encodeURIComponent(pod.name)}&tail=120`
    );
    const data = await res.json();
    els.modalPodLogs.textContent = data.logs && data.logs.trim() ? data.logs : "(No log output yet)";
  } catch (err) {
    els.modalPodLogs.textContent = `Failed to load logs: ${err.message}`;
  }
}

function openPodModal(pod) {
  state.activePod = pod;
  els.modalPodName.textContent = pod.name;
  els.modalPodMeta.textContent = `Namespace: ${pod.namespace} · Node: ${pod.nodeName} · Status: ${pod.status}`;

  const labelsStr =
    Object.entries(pod.labels || {})
      .map(([k, v]) => `${k}=${v}`)
      .join(", ") || "-";

  const containersStr = (pod.containers || [])
    .map((c) => `${c.name} (${c.state}${c.detail ? `: ${c.detail}` : ""})`)
    .join(" | ");

  els.modalPodDetails.innerHTML = `
    <div class="detail-item"><span>Pod IP</span><strong class="mono">${escapeHtml(pod.podIP)}</strong></div>
    <div class="detail-item"><span>Ready / Restarts</span><strong class="mono">${escapeHtml(pod.ready)} · ${pod.restarts} restarts</strong></div>
    <div class="detail-item"><span>Age</span><strong class="mono">${formatAge(pod.createdAt)}</strong></div>
    <div class="detail-item"><span>Labels</span><strong class="mono">${escapeHtml(labelsStr)}</strong></div>
    <div class="detail-item" style="grid-column: 1 / -1;"><span>Containers</span><strong class="mono">${escapeHtml(containersStr)}</strong></div>
  `;

  els.modal.classList.remove("hidden");
  fetchPodLogs(pod);
}

function closePodModal() {
  state.activePod = null;
  els.modal.classList.add("hidden");
}

async function fetchSnapshot() {
  try {
    const res = await fetch(`/api/cluster?namespace=${encodeURIComponent(state.namespace)}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    state.lastSnapshot = data;

    els.contextName.textContent = data.context || "unknown";
    updateNamespacesDropdown(data.namespaces);

    if (data.errors && data.errors.length > 0) {
      els.errorBanner.textContent = `Cluster query warning: ${data.errors.join(" | ")}`;
      els.errorBanner.classList.remove("hidden");
      els.liveIndicator.classList.add("error");
    } else {
      els.errorBanner.classList.add("hidden");
      els.liveIndicator.classList.remove("error");
    }

    const applySnapshot = () => {
      const rsToDep = buildRsToDepMap(data.replicasets);
      ingestEvents(data.events);
      diffPods(data.pods, rsToDep);
      renderChanges();
      renderStats(data);
      renderTopology(data, rsToDep);
      renderNodes(data.nodes);
      renderServices(data.services);
      els.lastUpdated.textContent = new Date().toLocaleTimeString();
    };

    if (!state.hasLoadedOnce) {
      applySnapshot();
    } else {
      if (state.revealTimerId) clearTimeout(state.revealTimerId);
      state.revealTimerId = setTimeout(applySnapshot, PACING.SNAPSHOT_REVEAL_DELAY_MS);
    }
  } catch (err) {
    els.errorBanner.textContent = `Failed to reach K8s Watch backend: ${err.message}`;
    els.errorBanner.classList.remove("hidden");
    els.liveIndicator.classList.add("error");
  }
}

function restartPolling() {
  if (state.timerId) clearInterval(state.timerId);
  if (!state.paused) {
    state.timerId = setInterval(fetchSnapshot, state.intervalMs);
  }
}

// Event listeners
els.nsSelect.addEventListener("change", () => {
  state.namespace = els.nsSelect.value;
  clearAllBirthStages();
  state.previousPods = new Map();
  state.ghostPods = [];
  state.seenEventUids = new Set();
  state.displayedEvents = [];
  state.pendingEvents = [];
  state.pendingChanges = [];
  state.prevStats = {};
  if (state.eventDripTimer) clearTimeout(state.eventDripTimer);
  if (state.changeDripTimer) clearTimeout(state.changeDripTimer);
  if (state.revealTimerId) clearTimeout(state.revealTimerId);
  state.eventDripTimer = null;
  state.changeDripTimer = null;
  state.revealTimerId = null;
  state.hasLoadedOnce = false;
  state.changes = [];
  fetchSnapshot();
});

window.addEventListener("resize", () => {
  requestAnimationFrame(drawTopologyConnectors);
});

els.intervalSelect.addEventListener("change", () => {
  state.intervalMs = Number(els.intervalSelect.value);
  restartPolling();
});

els.togglePause.addEventListener("click", () => {
  state.paused = !state.paused;
  els.togglePause.textContent = state.paused ? "Resume" : "Pause";
  els.liveIndicator.classList.toggle("paused", state.paused);
  restartPolling();
});

els.refreshNow.addEventListener("click", fetchSnapshot);

els.clearChanges.addEventListener("click", () => {
  state.changes = [];
  renderChanges();
});

document.querySelectorAll("[data-event-filter]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-event-filter]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.eventFilter = btn.getAttribute("data-event-filter");
    renderEvents(state.displayedEvents);
  });
});

els.modalClose.addEventListener("click", closePodModal);
els.modalBackdrop.addEventListener("click", closePodModal);
els.modalRefreshLogs.addEventListener("click", () => {
  if (state.activePod) fetchPodLogs(state.activePod);
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !els.modal.classList.contains("hidden")) closePodModal();
});

// Boot
fetchSnapshot();
restartPolling();
