<template>
  <div class="step">
    <p class="hint">
      How each simulation's log becomes the metrics the objectives are chosen from (next step). It
      starts from the metrics the firmware declares in its manifest; you may change them, remove them
      or add your own, over the columns the firmware prints.
    </p>

    <div v-if="!manifest" class="empty-metrics">
      Choose a firmware in step 2: the columns and metrics come from its manifest.
    </div>

    <template v-else>
      <div class="section-divider">
        Firmware columns
        <span class="metrics-count">{{ manifest.contract }}</span>
      </div>

      <div class="fields-row three">
        <div class="field-group">
          <span class="field-label">Node column</span>
          <div class="fixed-col"><code>{{ modelValue.node_col }}</code></div>
        </div>
        <div class="field-group">
          <span class="field-label">Time column ({{ manifest.time_unit }})</span>
          <div class="fixed-col"><code>{{ modelValue.time_col }}</code></div>
        </div>
        <div class="field-group">
          <span class="field-label">Hops column</span>
          <div class="fixed-col"><code>{{ modelValue.hops_col ?? '—' }}</code></div>
        </div>
      </div>
      <p class="hint-small">
        Named by the firmware, not chosen here. Printed columns:
        <code>{{ manifest.columns.join(', ') }}</code>.
      </p>

      <div class="section-divider">
        Metrics
        <span class="metrics-count">({{ modelValue.metrics.length }})</span>
        <button v-if="edited" class="reset-btn" title="Discard your changes" @click="reset">
          Use the firmware's metrics
        </button>
      </div>

      <div v-if="modelValue.metrics.length === 0" class="empty-metrics">
        No metrics configured. Add one below.
      </div>

      <div v-for="(m, i) in modelValue.metrics" :key="i" class="metric-card">
        <div class="metric-header">
          <span class="metric-index">#{{ i + 1 }}</span>
          <button class="remove-metric" title="Remove metric" @click="removeMetric(i)">Remove</button>
        </div>
        <div class="metric-fields">
          <div class="field-group">
            <label class="field-label">Name <span class="required">*</span></label>
            <input
              :value="m.name"
              type="text"
              placeholder="e.g. latency_p99"
              :class="{ invalid: showValidation && !m.name.trim() }"
              @input="updateMetric(i, 'name', ($event.target as HTMLInputElement).value)"
            />
          </div>
          <div class="field-group">
            <label class="field-label">Kind <span class="required">*</span></label>
            <select
              :value="m.kind"
              :class="{ invalid: showValidation && !metricKind(m.kind) }"
              @change="updateMetric(i, 'kind', ($event.target as HTMLSelectElement).value)"
            >
              <option value="">Select...</option>
              <option v-for="k in METRIC_KINDS" :key="k.value" :value="k.value">{{ k.value }}</option>
            </select>
            <span v-if="metricKind(m.kind)" class="kind-hint">{{ metricKind(m.kind)?.hint }}</span>
          </div>
          <div class="field-group">
            <label class="field-label">Column <span class="required">*</span></label>
            <select
              :value="m.column"
              :class="{ invalid: (showValidation && !m.column) || undeclared(m.column) }"
              @change="updateMetric(i, 'column', ($event.target as HTMLSelectElement).value)"
            >
              <option value="">Select...</option>
              <option v-if="undeclared(m.column)" :value="m.column">{{ m.column }} (not printed)</option>
              <option v-for="c in manifest.columns" :key="c" :value="c">{{ c }}</option>
            </select>
          </div>
          <div v-if="uses(m, 'denominator')" class="field-group">
            <label class="field-label">Denominator column <span class="required">*</span></label>
            <select
              :value="m.denominator ?? ''"
              :class="{ invalid: (showValidation && !(m.denominator ?? '')) || undeclared(m.denominator) }"
              @change="updateMetric(i, 'denominator', ($event.target as HTMLSelectElement).value)"
            >
              <option value="">Select...</option>
              <option v-if="undeclared(m.denominator)" :value="m.denominator">{{ m.denominator }} (not printed)</option>
              <option v-for="c in manifest.columns" :key="c" :value="c">{{ c }}</option>
            </select>
          </div>
          <div v-if="uses(m, 'q')" class="field-group">
            <label class="field-label">Quantile (q)</label>
            <input
              :value="m.q ?? ''"
              type="number"
              min="0" max="1" step="0.01"
              placeholder="0.5 if empty; e.g. 0.95"
              :class="{ invalid: showValidation && m.q !== undefined && !(m.q > 0 && m.q <= 1) }"
              @input="updateMetricNum(i, 'q', ($event.target as HTMLInputElement).value)"
            />
          </div>
          <div v-if="uses(m, 'scale')" class="field-group">
            <label class="field-label">Scale</label>
            <input
              :value="m.scale ?? ''"
              type="number"
              step="any"
              placeholder="1.0 if empty"
              @input="updateMetricNum(i, 'scale', ($event.target as HTMLInputElement).value)"
            />
          </div>
        </div>
      </div>

      <button class="add-metric-btn" @click="addMetric">+ Add metric</button>

      <ul v-if="problems.length" class="issues">
        <li v-for="p in problems" :key="p" class="err">{{ p }}</li>
      </ul>
    </template>
  </div>
</template>

<script setup lang="ts">
import { computed } from 'vue'
import type { DataConversionConfigDto, FirmwareManifest, MetricItem } from '../../../../types/simlab'
import { METRIC_KINDS, metricKind, type MetricKind } from '../../../../services/metricKinds'
import { manifestConversion } from '../../../../lib/firmwareContract'

const props = defineProps<{
  modelValue: DataConversionConfigDto
  /** The chosen firmware's manifest; the columns a metric may read. */
  manifest: FirmwareManifest | null
  /** What in the conversion the firmware cannot give (lib/firmwareContract.ts). */
  problems: string[]
  showValidation: boolean
}>()
const emit = defineEmits<{ 'update:modelValue': [v: DataConversionConfigDto] }>()

function uses(m: MetricItem, field: MetricKind['uses'][number]): boolean {
  return metricKind(m.kind)?.uses.includes(field) ?? false
}

/** A column the firmware does not print: kept visible so it can be replaced. */
function undeclared(column: string | undefined): boolean {
  return !!column && !!props.manifest && !props.manifest.columns.includes(column)
}

const edited = computed(() => !!props.manifest &&
  JSON.stringify(props.modelValue.metrics) !== JSON.stringify(props.manifest.metrics))

function reset() {
  if (props.manifest) emit('update:modelValue', manifestConversion(props.manifest))
}

function updateMetric(i: number, field: keyof MetricItem, value: string) {
  const metrics = props.modelValue.metrics.map((m, idx) =>
    idx === i ? { ...m, [field]: value } : m
  )
  emit('update:modelValue', { ...props.modelValue, metrics })
}

function updateMetricNum(i: number, field: 'q' | 'scale', raw: string) {
  const v = raw === '' ? undefined : parseFloat(raw)
  const metrics = props.modelValue.metrics.map((m, idx) =>
    idx === i ? { ...m, [field]: v } : m
  )
  emit('update:modelValue', { ...props.modelValue, metrics })
}

function removeMetric(i: number) {
  const metrics = props.modelValue.metrics.filter((_, idx) => idx !== i)
  emit('update:modelValue', { ...props.modelValue, metrics })
}

function addMetric() {
  const metrics: MetricItem[] = [...props.modelValue.metrics, { name: '', kind: 'mean', column: '' }]
  emit('update:modelValue', { ...props.modelValue, metrics })
}
</script>

<style scoped>
.step { display: flex; flex-direction: column; gap: 14px; }
.hint { font-size: 12px; color: var(--color-text-muted); line-height: 1.5; }
.section-divider {
  font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em;
  color: var(--color-text-muted); border-bottom: 1px solid var(--color-border); padding-bottom: 4px;
  display: flex; align-items: center; gap: 6px;
}
.metrics-count { font-size: 11px; background: var(--color-bg); border: 1px solid var(--color-border); border-radius: 99px; padding: 0 6px; }
.fields-row { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
.fields-row.three { grid-template-columns: 1fr 1fr 1fr; }
.fixed-col {
  padding: 7px 10px; border: 1px dashed var(--color-border); border-radius: var(--radius-sm);
  font-size: 12px; color: var(--color-text-muted); background: var(--color-bg);
}
.hint-small { font-size: 11px; color: var(--color-text-muted); line-height: 1.4; margin-top: -6px; word-break: break-word; }
.reset-btn {
  margin-left: auto; font-size: 11px; text-transform: none; letter-spacing: 0;
  padding: 2px 8px; border: 1px solid var(--color-border); border-radius: var(--radius-sm);
  background: var(--color-surface); color: var(--color-text); cursor: pointer;
}
.reset-btn:hover { border-color: var(--color-primary); color: var(--color-primary); }
.issues { margin: 0; padding-left: 18px; display: flex; flex-direction: column; gap: 2px; }
.err { font-size: 11px; color: #ef4444; }
.field-group { display: flex; flex-direction: column; gap: 4px; }
.field-label { font-size: 12px; font-weight: 500; color: var(--color-text); }
.required { color: var(--color-primary); }
input, select {
  padding: 7px 10px; border: 1px solid var(--color-border); border-radius: var(--radius-sm);
  font-size: 13px; color: var(--color-text); background: var(--color-surface);
  outline: none; width: 100%;
}
input:focus, select:focus { border-color: var(--color-primary); }
input.invalid, select.invalid { border-color: #ef4444; }
.kind-hint { font-size: 11px; color: var(--color-text-muted); line-height: 1.4; }
.empty-metrics { font-size: 13px; color: var(--color-text-muted); text-align: center; padding: 16px; background: var(--color-bg); border: 1px dashed var(--color-border); border-radius: var(--radius-md); }
.metric-card {
  border: 1px solid var(--color-border); border-radius: var(--radius-md);
  padding: 12px; display: flex; flex-direction: column; gap: 10px;
  background: var(--color-bg);
}
.metric-header { display: flex; align-items: center; justify-content: space-between; }
.metric-index { font-size: 11px; font-weight: 700; color: var(--color-text-muted); }
.remove-metric {
  font-size: 11px; background: none; border: 1px solid #fecaca; border-radius: var(--radius-sm);
  color: #ef4444; padding: 2px 8px; cursor: pointer;
}
.metric-fields { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
.add-metric-btn {
  align-self: flex-start; padding: 8px 14px; background: var(--color-bg);
  border: 1px solid var(--color-border); border-radius: var(--radius-sm);
  font-size: 13px; color: var(--color-text); cursor: pointer;
}
.add-metric-btn:hover { border-color: var(--color-primary); color: var(--color-primary); }
</style>
