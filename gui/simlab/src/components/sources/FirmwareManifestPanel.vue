<template>
  <section class="manifest" :class="`manifest--${state}`">
    <div class="manifest-head">
      <span class="manifest-title">
        Metrics manifest
        <span class="state-pill">{{ STATE_LABEL[state] }}</span>
      </span>
      <button class="secondary-btn" :disabled="refreshing" @click="emit('refresh')">
        {{ refreshing ? "Reading…" : "Read again" }}
      </button>
    </div>

    <template v-if="manifest">
      <p v-if="manifest.description" class="manifest-desc">{{ manifest.description }}</p>
      <dl class="facts">
        <div><dt>Contract</dt><dd class="mono">{{ manifest.contract }}</dd></div>
        <div><dt>MAC</dt><dd class="mono">{{ manifest.mac }}</dd></div>
        <div><dt>Node column</dt><dd class="mono">{{ manifest.roles.node }}</dd></div>
        <div><dt>Time column</dt><dd class="mono">{{ manifest.roles.time }} ({{ manifest.time_unit }})</dd></div>
        <div><dt>Hops column</dt><dd class="mono">{{ manifest.roles.hops ?? "—" }}</dd></div>
      </dl>
      <div class="sub-title">Columns the root prints ({{ manifest.columns.length }})</div>
      <p class="columns mono">{{ manifest.columns.join(", ") }}</p>
      <div class="sub-title">Metrics an experiment can optimise ({{ manifest.metrics.length }})</div>
      <div class="metric-table">
        <div v-for="m in manifest.metrics" :key="m.name" class="metric-row">
          <span class="mono metric-name">{{ m.name }}</span>
          <span class="mono">{{ m.kind }}</span>
          <span class="mono">{{ m.column }}<template v-if="m.denominator"> ÷ {{ m.denominator }}</template></span>
        </div>
      </div>
    </template>

    <template v-else>
      <p class="why">
        <template v-if="state === 'invalid'">{{ error }}</template>
        <template v-else>This repository has no <code>{{ MANIFEST_FILE }}</code>.</template>
      </p>
      <p class="hint">
        SimLab does not offer this firmware in any experiment, seed study or benchmark until it has a
        valid manifest: nothing would say which metrics it gives. Add the file with
        <em>+ Add Files</em>; its format is in <code>docs/markdown/FIRMWARE_MANIFEST.md</code>, and the
        firmware shipped in <code>firmware/</code> has examples.
      </p>
    </template>
  </section>
</template>

<script setup lang="ts">
import { computed } from "vue";
import { MANIFEST_FILE } from "../../lib/firmwareContract";
import type { SourceRepositoryDto } from "../../types/simlab";

const props = defineProps<{ repository: SourceRepositoryDto; refreshing?: boolean }>();
const emit = defineEmits<{ refresh: [] }>();

const STATE_LABEL = { valid: "available to experiments", invalid: "invalid", missing: "missing" } as const;

const manifest = computed(() => props.repository.manifest ?? null);
const error = computed(() => props.repository.manifest_error ?? "");
const state = computed(() => (manifest.value ? "valid" : error.value ? "invalid" : "missing"));
</script>

<style scoped>
.manifest {
  border: 1px solid var(--color-border); border-radius: var(--radius-md);
  padding: 14px 16px; display: flex; flex-direction: column; gap: 10px; background: var(--color-surface);
}
.manifest--invalid, .manifest--missing { border-color: #fbbf24; }
.manifest-head { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
.manifest-title { font-size: 13px; font-weight: 700; color: var(--color-text); display: flex; align-items: center; gap: 8px; }
.state-pill {
  font-size: 11px; font-weight: 600; border-radius: 999px; padding: 1px 8px;
  border: 1px solid var(--color-border); color: var(--color-text-muted);
}
.manifest--valid .state-pill { border-color: #86efac; color: #15803d; }
.manifest--invalid .state-pill, .manifest--missing .state-pill { border-color: #fbbf24; color: #b45309; }
.manifest-desc, .hint { font-size: 12px; color: var(--color-text-muted); margin: 0; line-height: 1.5; }
.why { font-size: 12px; color: #b45309; margin: 0; word-break: break-word; }
.facts { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 8px; margin: 0; }
.facts dt { font-size: 11px; color: var(--color-text-muted); }
.facts dd { margin: 0; font-size: 12px; color: var(--color-text); }
.sub-title {
  font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em;
  color: var(--color-text-muted);
}
.columns { font-size: 12px; margin: 0; color: var(--color-text); word-break: break-word; }
.metric-table { display: flex; flex-direction: column; border: 1px solid var(--color-border); border-radius: var(--radius-sm); }
.metric-row {
  display: grid; grid-template-columns: 1.2fr 1fr 2fr; gap: 8px; padding: 4px 10px;
  font-size: 12px; border-top: 1px solid var(--color-border);
}
.metric-row:first-child { border-top: none; }
.metric-name { font-weight: 600; }
.mono { font-family: var(--font-mono, monospace); }
.secondary-btn {
  padding: 4px 10px; border: 1px solid var(--color-border); border-radius: var(--radius-sm);
  background: none; font-size: 12px; color: var(--color-text); cursor: pointer;
}
.secondary-btn:disabled { opacity: 0.5; cursor: not-allowed; }
</style>
