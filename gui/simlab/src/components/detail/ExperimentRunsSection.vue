<template>
  <div class="card runs-card">
    <div class="section-title runs-title">
      <span>
        Earlier runs
        <span class="runs-count">({{ runs.length }})</span>
      </span>
    </div>

    <p class="runs-note">
      This experiment was run again {{ runs.length === 1 ? "once" : `${runs.length} times` }}.
      Each run continued from the last generation of the one before it, so the
      generations and the Pareto front span every run. The start and end, the
      firmware and the runtime metrics shown above are run {{ currentNumber }}'s;
      each earlier run keeps its own below.
    </p>

    <details v-for="run in newestFirst" :key="run.number" class="run">
      <summary class="run-head">
        <span class="run-number">Run {{ run.number }}</span>
        <StatusBadge :status="run.status || 'Unknown'" />
        <span class="run-window">{{ windowLabel(run) }}</span>
        <span v-if="durationLabel(run)" class="run-duration">({{ durationLabel(run) }})</span>
      </summary>

      <div class="run-body">
        <p v-if="run.system_message" class="run-message">{{ run.system_message }}</p>
        <p v-if="run.resumed_at" class="run-meta">
          Picked up again after an engine restart at {{ formatDate(run.resumed_at) }}.
        </p>

        <FirmwareSnapshotSection
          :experiment-id="experimentId"
          :snapshot="run.firmware_snapshot"
          :started="!!run.start_time"
          :run="run.number"
        />
        <RuntimeMetricsSection
          :experiment-id="experimentId"
          :metrics="run.runtime_metrics"
          :start-time="run.start_time"
          :end-time="run.end_time"
          :run="run.number"
        />
      </div>
    </details>
  </div>
</template>

<script setup lang="ts">
import { computed } from "vue";
import StatusBadge from "../common/StatusBadge.vue";
import FirmwareSnapshotSection from "./FirmwareSnapshotSection.vue";
import RuntimeMetricsSection from "./RuntimeMetricsSection.vue";
import type { ExperimentRunDto } from "../../types/simlab";

const props = defineProps<{
  experimentId: string;
  /** Archived runs, oldest first, as the API returns them. */
  runs: ExperimentRunDto[];
}>();

/** The current execution's number: the one after the last archived run. */
const currentNumber = computed(() => props.runs.length + 1);

const newestFirst = computed(() =>
  [...props.runs].sort((a, b) => (b.number ?? 0) - (a.number ?? 0)),
);

function formatDate(value: string | null | undefined): string {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? String(value) : date.toLocaleString();
}

function windowLabel(run: ExperimentRunDto): string {
  if (!run.start_time) return "never started";
  if (!run.end_time) return `from ${formatDate(run.start_time)}`;
  return `${formatDate(run.start_time)} → ${formatDate(run.end_time)}`;
}

function durationLabel(run: ExperimentRunDto): string {
  if (!run.start_time || !run.end_time) return "";
  const ms = new Date(run.end_time).getTime() - new Date(run.start_time).getTime();
  if (!Number.isFinite(ms) || ms < 0) return "";
  const s = Math.floor(ms / 1000);
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${s % 60}s`;
  return `${Math.floor(m / 60)}h ${m % 60}m`;
}
</script>

<style scoped>
.runs-card {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.runs-count {
  font-weight: 400;
  color: var(--color-text-muted);
}

.runs-note {
  margin: 0;
  font-size: 13px;
  color: var(--color-text-muted);
}

.run {
  border: 1px solid var(--color-border);
  border-radius: 6px;
}

.run-head {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 8px 12px;
  cursor: pointer;
  font-size: 13px;
}

.run-number {
  font-weight: 600;
}

.run-window,
.run-duration {
  color: var(--color-text-muted);
}

.run-body {
  display: flex;
  flex-direction: column;
  gap: 12px;
  padding: 0 12px 12px;
}

.run-message {
  margin: 0;
  font-size: 12px;
  font-style: italic;
}

.run-meta {
  margin: 0;
  font-size: 12px;
  color: var(--color-text-muted);
}
</style>
