<template>
  <Teleport to="body">
    <div class="backdrop" @click.self="$emit('close')" />
    <div class="panel">
      <!-- Header -->
      <div class="panel-header">
        <div class="panel-title">
          <span class="label">Individual</span>
          <span class="hash mono">{{ individual.individual_id }}</span>
        </div>
        <button class="close-btn" @click="$emit('close')">✕</button>
      </div>

      <div class="panel-body">
        <!-- Objectives -->
        <section class="section">
          <div class="section-title">Objectives</div>
          <div class="objectives-grid">
            <div v-for="(val, i) in individual.objectives" :key="i" class="obj-card">
              <div class="obj-name">{{ objectiveNames[i] ?? `obj${i}` }}</div>
              <div class="obj-val">{{ val.toFixed(6) }}</div>
            </div>
          </div>
        </section>

        <!-- Topology (not applicable to synthetic problems — no real topology) -->
        <section v-if="!isSynthetic && individual.topology_picture_id" class="section">
          <div class="section-title">Topology</div>
          <div class="topology-wrap">
            <div v-if="loadingTopology" class="topology-placeholder">Loading…</div>
            <img
              v-else-if="topologyBlobUrl"
              :src="topologyBlobUrl"
              class="topology-img"
              alt="Network topology"
            />
            <div v-else class="topology-placeholder error">Not available</div>
          </div>
        </section>

        <!-- What the objectives rest on -->
        <section class="section">
          <div class="section-title">Evaluation</div>
          <div class="evaluation">
            <span :class="['level', `level--${completenessTone(individual.completeness)}`]">
              {{ completenessLabel(individual.completeness) }}
            </span>
            <ul v-if="completenessDetail(individual.completeness).length" class="eval-detail">
              <li v-for="line in completenessDetail(individual.completeness)" :key="line">
                {{ line }}
              </li>
            </ul>
          </div>
        </section>

        <!-- Chromosome -->
        <section class="section">
          <div class="section-title">Chromosome</div>
          <div class="kv-table">
            <div v-for="(val, key) in individual.chromosome" :key="key" class="kv-row">
              <span class="kv-key">{{ key }}</span>
              <span class="kv-val mono">{{ formatGene(val) }}</span>
            </div>
          </div>
        </section>

        <!-- Simulations -->
        <section class="section">
          <div class="section-title">
            Simulations
            <span v-if="!loadingSims" class="count">({{ simulations.length }})</span>
          </div>

          <div v-if="loadingSims" class="loading-sims">Loading simulations…</div>
          <div v-else-if="simError" class="sim-error">{{ simError }}</div>
          <div v-else-if="simulations.length === 0" class="empty-sims">
            No simulations registered.
          </div>

          <div v-else class="sim-list">
            <div v-for="sim in simulations" :key="sim.id" class="sim-card">
              <div class="sim-header">
                <StatusBadge :status="sim.status" />
                <span class="sim-meta">
                  <span v-if="sim.start_time">{{ formatDate(sim.start_time) }}</span>
                  <span v-if="sim.start_time && sim.end_time">
                    → {{ formatDate(sim.end_time) }}</span
                  >
                </span>
                <span class="sim-seed mono">seed {{ sim.random_seed }}</span>
              </div>

              <!--
                Where it ran. Two simulations of the same individual differ by
                seed *and* by machine, and until now the panel showed only the
                seed — so a difference between replicas could not be told apart
                from a difference between workers.
              -->
              <div v-if="sim.placement" class="sim-where">
                <span class="sim-where-label">ran on</span>
                <span class="mono" :title="placementTitle(sim)">
                  {{ placementLabel(sim.placement) }}
                </span>
              </div>

              <div v-if="sim.system_message" class="sim-message">
                {{ sim.system_message }}
              </div>

              <!--
                The run finished after the simulation had been failed: its log
                and CSV below are that run's, and its metrics are not used.
              -->
              <div v-if="sim.late_result" class="sim-late" :title="lateTitle(sim)">
                <span class="sim-late-label">late result</span>
                {{ lateLabel(sim) }}
              </div>

              <!-- Raw metrics (network_metrics) -->
              <div v-if="Object.keys(sim.network_metrics).length > 0" class="metrics-wrap">
                <div class="metrics-label">Raw metrics (network_metrics)</div>
                <div class="metrics-grid">
                  <div
                    v-for="(val, key) in sim.network_metrics"
                    :key="key"
                    class="metric-item"
                    :class="{ 'metric-item--used': isUsedForObjective(String(key)) }"
                    :title="isUsedForObjective(String(key)) ? 'Used in objective calculation' : ''"
                  >
                    <span class="metric-key">{{ key }}</span>
                    <span class="metric-val mono">{{ val.toFixed(6) }}</span>
                    <span v-if="isUsedForObjective(String(key))" class="used-badge">obj</span>
                  </div>
                </div>
              </div>

              <!-- RPL DODAG formation & tree -->
              <div v-if="sim.dodag" class="dodag-wrap">
                <div class="dodag-head">
                  <div class="metrics-label">RPL DODAG</div>
                  <button class="dodag-graph-btn" @click="dodagSim = sim">
                    View tree on topology
                  </button>
                </div>
                <div class="dodag-stats">
                  <span class="dodag-stat">
                    <span class="dodag-stat-key">Convergence</span>
                    <span class="dodag-stat-val mono">{{ fmtDodagTime(sim.dodag) }}</span>
                  </span>
                  <span
                    class="dodag-badge"
                    :class="
                      sim.dodag.convergence.converged ? 'dodag-badge--ok' : 'dodag-badge--warn'
                    "
                  >
                    {{ sim.dodag.convergence.converged ? "converged" : "not converged" }}
                  </span>
                  <span class="dodag-stat">
                    <span class="dodag-stat-key">Joined</span>
                    <span class="dodag-stat-val mono">
                      {{ sim.dodag.convergence.n_nodes }}/{{ sim.dodag.deployed_nodes }}
                    </span>
                  </span>
                  <span v-if="dodagMaxDepth(sim.dodag) !== null" class="dodag-stat">
                    <span class="dodag-stat-key">Max depth</span>
                    <span class="dodag-stat-val mono">{{ dodagMaxDepth(sim.dodag) }}</span>
                  </span>
                  <span class="dodag-stat">
                    <span class="dodag-stat-key">Parent switches</span>
                    <span class="dodag-stat-val mono">{{
                      sim.dodag.convergence.total_parent_switches
                    }}</span>
                  </span>
                </div>

                <!-- Exact tree edges (child → parent), when available -->
                <div v-if="dodagEdges(sim.dodag).length > 0" class="dodag-tree">
                  <div class="dodag-tree-title">
                    Tree ({{ dodagEdges(sim.dodag).length }} edges)
                  </div>
                  <div class="dodag-edges">
                    <div
                      v-for="edge in dodagEdges(sim.dodag)"
                      :key="edge.node"
                      class="dodag-edge mono"
                    >
                      <span class="dodag-edge-node">{{ edge.node }}</span>
                      <span class="dodag-edge-arrow">→</span>
                      <span class="dodag-edge-parent">{{ edge.parent }}</span>
                      <span v-if="edge.depth !== null" class="dodag-edge-depth"
                        >d{{ edge.depth }}</span
                      >
                    </div>
                  </div>
                </div>
                <div v-else class="dodag-approx-note">
                  No parent-switch events in log — showing approximate formation only (legacy
                  firmware).
                </div>
              </div>

              <!-- File links -->
              <div v-if="hasFiles(sim)" class="file-links">
                <button
                  v-for="field in fileFields"
                  v-show="sim[field.key as keyof typeof sim]"
                  :key="field.key"
                  class="file-btn"
                  @click="downloadSimFile(sim.id, field.key, field.ext)"
                >
                  {{ field.label }}
                </button>
              </div>
            </div>
          </div>
        </section>
      </div>
    </div>

    <SimulationDodagModal v-if="dodagSim" :sim="dodagSim" @close="dodagSim = null" />
  </Teleport>
</template>

<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount } from "vue";
import StatusBadge from "../common/StatusBadge.vue";
import SimulationDodagModal from "./SimulationDodagModal.vue";
import type { DodagInfo, IndividualDto, SimulationDto } from "../../types/simlab";
import { getSimulationsByIndividual } from "../../api/simulations";
import { fetchBlobUrl, downloadFile } from "../../api/files";
import { placementLabel } from "../../services/placement";
import {
  completenessDetail,
  completenessLabel,
  completenessTone,
} from "../../services/completeness";

const props = defineProps<{
  individual: IndividualDto;
  /**
   * The experiment being looked at.
   *
   * Required to list this individual's simulations: `individual_id` is a
   * chromosome hash and the same chromosome reappears in later experiments,
   * so the simulations of all of them pile up under one id.
   */
  experimentId: string;
  objectiveNames: string[];
  metricColumns: string[]; // columns used in objective computation (data_conversion_config.metrics[].column)
  isSynthetic?: boolean;
}>();

defineEmits<{ (e: "close"): void }>();

// Topology
const topologyBlobUrl = ref<string | null>(null);
const loadingTopology = ref(false);

// Simulations
const simulations = ref<SimulationDto[]>([]);
const loadingSims = ref(false);
const simError = ref<string | null>(null);

// DODAG tree-on-topology modal (holds the simulation being visualized)
const dodagSim = ref<SimulationDto | null>(null);

const fileFields = [
  { key: "log_cooja_id", label: "Cooja Log", ext: "log" },
  { key: "csv_log_id", label: "CSV", ext: "csv" },
  { key: "runtime_log_id", label: "Runtime Log", ext: "log" },
  { key: "csc_file_id", label: "CSC", ext: "csc" },
];

/**
 * Everything known about where a run executed, for the hover.
 *
 * The card shows host and worker, which is what answers "did these two run in
 * the same place?". The container id and the attempt belong here rather than
 * on the card: they matter when something looks wrong, not while reading
 * results.
 */
function placementTitle(sim: SimulationDto): string {
  const placement = sim.placement;
  if (!placement) return "";
  const lines = [
    `host: ${placement.host_name || "?"}`,
    `worker: ${placement.resource_name || "?"}`,
  ];
  if (placement.container_id) lines.push(`container: ${placement.container_id}`);
  if (placement.attempt_id) lines.push(`attempt: ${placement.attempt_id}`);
  if (placement.remote_pid) lines.push(`pid: ${placement.remote_pid}`);
  if (placement.assigned_at) {
    lines.push(`placed: ${formatDate(placement.assigned_at)}`);
  }
  return lines.join("\n");
}

/** One line for a result that came back after the simulation was failed. */
function lateLabel(sim: SimulationDto): string {
  const late = sim.late_result;
  if (!late) return "";
  const ended =
    late.exit_code === null || late.exit_code === undefined
      ? "ended without an exit code"
      : `exited ${late.exit_code}`;
  const when = late.collected_at ? `, collected ${formatDate(late.collected_at)}` : "";
  return `the run ${ended}${when}; its files are kept and its metrics are not used`;
}

function lateTitle(sim: SimulationDto): string {
  const late = sim.late_result;
  if (!late) return "";
  const lines = [late.note || ""];
  if (late.attempt_id) lines.push(`attempt: ${late.attempt_id}`);
  if (late.collected_by) lines.push(`collected by: ${late.collected_by}`);
  return lines.filter(Boolean).join("\n");
}

function hasFiles(sim: SimulationDto): boolean {
  return fileFields.some((f) => !!sim[f.key as keyof SimulationDto]);
}

function isUsedForObjective(column: string): boolean {
  return props.metricColumns.includes(column);
}

/** DODAG convergence time, preferring the exact value, falling back to approx. */
function fmtDodagTime(dodag: DodagInfo): string {
  const ms = dodag.convergence.convergence_time_ms ?? dodag.approx.approx_formation_time_ms;
  if (ms === null || ms === undefined) return "—";
  return `${(ms / 1000).toFixed(1)} s`;
}

function dodagMaxDepth(dodag: DodagInfo): number | null {
  const depths = Object.values(dodag.tree.depth ?? {});
  if (depths.length > 0) return Math.max(...depths);
  return dodag.approx.approx_max_depth;
}

/** Exact tree edges (child → parent) sorted by depth, when firmware events exist. */
function dodagEdges(dodag: DodagInfo): { node: string; parent: string; depth: number | null }[] {
  const edges = dodag.tree.edges ?? {};
  return Object.entries(edges)
    .map(([node, parent]) => ({ node, parent, depth: dodag.tree.depth?.[node] ?? null }))
    .sort((a, b) => (a.depth ?? 99) - (b.depth ?? 99) || a.node.localeCompare(b.node));
}

async function downloadSimFile(simId: string, fieldKey: string, ext: string) {
  try {
    const sim = simulations.value.find((s) => s.id === simId);
    const fileId = sim?.[fieldKey as keyof SimulationDto] as string | undefined;
    if (fileId) await downloadFile(fileId, ext);
  } catch (e) {
    console.error("Error downloading file:", e);
  }
}

function formatDate(iso: string): string {
  return new Date(iso).toLocaleString("en-US", {
    day: "2-digit",
    month: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function formatGene(val: unknown): string {
  if (Array.isArray(val)) {
    const parts = (val as unknown[]).map((el) =>
      typeof el === "object" && el !== null ? JSON.stringify(el) : String(el),
    );
    return `[${parts.join(", ")}]`;
  }
  if (typeof val === "number") return Number.isInteger(val) ? String(val) : val.toFixed(6);
  if (typeof val === "object" && val !== null) return JSON.stringify(val);
  return String(val);
}

onMounted(async () => {
  // Load topology inline (not applicable to synthetic problems)
  if (!props.isSynthetic && props.individual.topology_picture_id) {
    loadingTopology.value = true;
    try {
      topologyBlobUrl.value = await fetchBlobUrl(
        `/files/${props.individual.topology_picture_id}/as/png`,
      );
    } catch {
      // silent — shows "Not available"
    } finally {
      loadingTopology.value = false;
    }
  }

  // Load simulations
  loadingSims.value = true;
  simError.value = null;
  try {
    simulations.value = await getSimulationsByIndividual(
      props.individual.individual_id,
      props.experimentId,
    );
  } catch (e: unknown) {
    simError.value = e instanceof Error ? e.message : String(e);
  } finally {
    loadingSims.value = false;
  }
});

onBeforeUnmount(() => {
  if (topologyBlobUrl.value) URL.revokeObjectURL(topologyBlobUrl.value);
});
</script>

<style scoped>
.backdrop {
  position: fixed;
  inset: 0;
  background: rgba(0, 0, 0, 0.25);
  z-index: 100;
}

.panel {
  position: fixed;
  top: 0;
  right: 0;
  bottom: 0;
  width: 720px;
  max-width: 100vw;
  background: var(--color-surface);
  border-left: 1px solid var(--color-border);
  box-shadow: -8px 0 32px rgba(0, 0, 0, 0.12);
  z-index: 101;
  display: flex;
  flex-direction: column;
  overflow: hidden;
}

/* Header */
.panel-header {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 12px;
  padding: 16px 20px;
  border-bottom: 1px solid var(--color-border);
  flex-shrink: 0;
}

.panel-title {
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
}

.label {
  font-size: 11px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--color-text-muted);
}

.hash {
  font-size: 12px;
  color: var(--color-text);
  word-break: break-all;
}

.close-btn {
  flex-shrink: 0;
  width: 28px;
  height: 28px;
  border-radius: var(--radius-md);
  font-size: 14px;
  color: var(--color-text-muted);
  display: flex;
  align-items: center;
  justify-content: center;
  transition: background 0.15s;
}

.close-btn:hover {
  background: var(--color-bg);
  color: var(--color-text);
}

/* Body */
.panel-body {
  flex: 1;
  overflow-y: auto;
  padding: 20px;
  display: flex;
  flex-direction: column;
  gap: 24px;
}

.section {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

/* Objetivos */
.objectives-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(140px, 1fr));
  gap: 8px;
}

.obj-card {
  background: var(--color-bg);
  border: 1px solid var(--color-border);
  border-radius: var(--radius-md);
  padding: 10px 14px;
}

.obj-name {
  font-size: 11px;
  color: var(--color-text-muted);
  margin-bottom: 4px;
  font-weight: 500;
}

.obj-val {
  font-size: 16px;
  font-weight: 700;
  font-family: "SFMono-Regular", Consolas, monospace;
}

/* Topologia */
.topology-wrap {
  border: 1px solid var(--color-border);
  border-radius: var(--radius-md);
  overflow: hidden;
  background: var(--color-bg);
  min-height: 80px;
  display: flex;
  align-items: center;
  justify-content: center;
}

.topology-img {
  width: 100%;
  height: auto;
  display: block;
}

.topology-placeholder {
  padding: 24px;
  font-size: 13px;
  color: var(--color-text-muted);
  font-style: italic;
}

.topology-placeholder.error {
  color: var(--status-error);
}

/* Chromosome */
.kv-table {
  border: 1px solid var(--color-border);
  border-radius: var(--radius-md);
  overflow: hidden;
  font-size: 12px;
}

.kv-row {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 12px;
  padding: 6px 12px;
}

.kv-row:nth-child(even) {
  background: var(--color-bg);
}

.kv-key {
  color: var(--color-text-muted);
  flex-shrink: 0;
}

.kv-val {
  text-align: right;
  word-break: break-all;
  font-size: 11px;
  color: var(--color-text);
}

/* Evaluation */
.evaluation {
  font-size: 12px;
}

.eval-detail {
  margin: 4px 0 0;
  padding-left: 16px;
  color: var(--color-text-muted);
  font-size: 11px;
}

.level {
  font-weight: 600;
}

.level--ok {
  color: var(--status-done);
}

.level--warn {
  color: var(--status-running);
}

.level--bad {
  color: var(--status-error);
}

.level--unknown {
  color: var(--color-text-muted);
  font-style: italic;
}

/* Simulations */
.loading-sims,
.empty-sims {
  font-size: 13px;
  color: var(--color-text-muted);
  font-style: italic;
  padding: 8px 0;
}

.sim-error {
  font-size: 13px;
  color: var(--status-error);
}

.count {
  font-size: 12px;
  font-weight: 400;
  color: var(--color-text-muted);
  margin-left: 4px;
}

.sim-list {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.sim-card {
  border: 1px solid var(--color-border);
  border-radius: var(--radius-md);
  overflow: hidden;
}

.sim-header {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 8px 12px;
  background: var(--color-bg);
  border-bottom: 1px solid var(--color-border);
  flex-wrap: wrap;
}

.sim-meta {
  font-size: 12px;
  color: var(--color-text-muted);
  flex: 1;
}

.sim-seed {
  font-size: 11px;
  color: var(--color-text-muted);
}

.sim-where {
  display: flex;
  gap: 0.4rem;
  align-items: baseline;
  font-size: 0.78rem;
  color: var(--text-muted, #6b7280);
}

.sim-where-label {
  text-transform: uppercase;
  letter-spacing: 0.04em;
  font-size: 0.66rem;
}

.sim-where-sep {
  opacity: 0.5;
}

.sim-message {
  padding: 6px 12px;
  font-size: 12px;
  color: var(--status-error);
  font-style: italic;
  border-bottom: 1px solid var(--color-border);
}

.sim-late {
  padding: 6px 12px;
  font-size: 12px;
  color: var(--color-text-muted);
  border-bottom: 1px solid var(--color-border);
}

.sim-late-label {
  text-transform: uppercase;
  letter-spacing: 0.04em;
  font-size: 0.66rem;
  margin-right: 0.4rem;
}

/* Metrics */
.metrics-wrap {
  padding: 10px 12px;
}

.metrics-label {
  font-size: 11px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--color-text-muted);
  margin-bottom: 8px;
}

.metrics-grid {
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.metric-item {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 3px 6px;
  border-radius: var(--radius-sm);
  font-size: 12px;
}

.metric-item--used {
  background: var(--color-primary-light);
}

.metric-key {
  color: var(--color-text-muted);
  flex: 1;
}

.metric-val {
  font-weight: 600;
  font-size: 11px;
}

.used-badge {
  font-size: 10px;
  font-weight: 700;
  background: var(--color-primary);
  color: #fff;
  padding: 1px 5px;
  border-radius: 999px;
}

/* DODAG */
.dodag-wrap {
  padding: 10px 12px;
  border-top: 1px solid var(--color-border);
}

.dodag-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}

.dodag-graph-btn {
  font-size: 11px;
  font-weight: 600;
  padding: 3px 10px;
  border: 1px solid var(--color-primary);
  border-radius: var(--radius-sm);
  background: var(--color-primary-light);
  color: var(--color-primary);
  transition:
    background 0.15s,
    color 0.15s;
}

.dodag-graph-btn:hover {
  background: var(--color-primary);
  color: #fff;
}

.dodag-stats {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 14px;
}

.dodag-stat {
  display: inline-flex;
  align-items: baseline;
  gap: 5px;
  font-size: 12px;
}

.dodag-stat-key {
  color: var(--color-text-muted);
}

.dodag-stat-val {
  font-weight: 600;
  font-size: 11px;
}

.dodag-badge {
  font-size: 10px;
  font-weight: 700;
  padding: 1px 7px;
  border-radius: 999px;
  text-transform: uppercase;
  letter-spacing: 0.03em;
}

.dodag-badge--ok {
  background: var(--color-primary);
  color: #fff;
}

.dodag-badge--warn {
  background: var(--color-warning, #b45309);
  color: #fff;
}

.dodag-tree {
  margin-top: 8px;
}

.dodag-tree-title {
  font-size: 11px;
  color: var(--color-text-muted);
  margin-bottom: 4px;
}

.dodag-edges {
  display: flex;
  flex-direction: column;
  gap: 1px;
  max-height: 180px;
  overflow-y: auto;
}

.dodag-edge {
  display: flex;
  align-items: center;
  gap: 6px;
  font-size: 11px;
  padding: 2px 6px;
  border-radius: var(--radius-sm);
}

.dodag-edge:nth-child(odd) {
  background: var(--color-bg);
}

.dodag-edge-arrow {
  color: var(--color-text-muted);
}

.dodag-edge-parent {
  font-weight: 600;
}

.dodag-edge-depth {
  margin-left: auto;
  color: var(--color-text-muted);
  font-size: 10px;
}

.dodag-approx-note {
  margin-top: 6px;
  font-size: 11px;
  color: var(--color-text-muted);
  font-style: italic;
}

/* File links */
.file-links {
  display: flex;
  gap: 6px;
  flex-wrap: wrap;
  padding: 8px 12px;
  border-top: 1px solid var(--color-border);
}

.file-btn {
  font-size: 11px;
  font-weight: 500;
  padding: 3px 10px;
  border: 1px solid var(--color-border);
  border-radius: var(--radius-sm);
  background: var(--color-surface);
  color: var(--color-text);
  transition:
    background 0.15s,
    border-color 0.15s;
}

.file-btn:hover {
  background: var(--color-bg);
  border-color: var(--color-primary);
  color: var(--color-primary);
}

.mono {
  font-family: "SFMono-Regular", Consolas, monospace;
}
</style>
