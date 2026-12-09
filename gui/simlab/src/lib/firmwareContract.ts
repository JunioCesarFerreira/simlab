/**
 * What an experiment may ask of the firmware it runs: the GUI's copy of
 * pylib/firmware_contract.py (docs/markdown/FIRMWARE_MANIFEST.md).
 *
 * A firmware declares what it prints in its manifest, simlab-metrics.json. A
 * firmware without a valid manifest cannot be chosen; a csma+tsch pair must
 * follow the same contract and print the same columns; the conversion may
 * only read declared columns; an objective must be a metric of the conversion.
 *
 * The API and the engine apply the Python rules; the wizard applies these, so
 * the operator sees the same reasons before submitting. Both run the cases in
 * pylib/tests/fixtures/firmware_contract_cases.json and must give the same
 * messages, word for word.
 */
import { METRIC_KINDS } from "../services/metricKinds";
import type {
  DataConversionConfigDto,
  FirmwareManifest,
  MetricItem,
  ObjectiveItem,
  SourceRepositoryDto,
} from "../types/simlab";

export const MANIFEST_FILE = "simlab-metrics.json";
export const MANIFEST_VERSION = 1;
export const MAC_PROTOCOLS = ["csma", "tsch"] as const;
export const TIME_UNITS = ["ms"] as const;
const REQUIRED_ROLES = ["node", "time"];
const OPTIONAL_ROLES = ["hops"];
const MANIFEST_KEYS = new Set([
  "manifest_version", "contract", "mac", "description", "roles", "time_unit", "columns", "metrics",
]);
const METRIC_KEYS = new Set(["name", "kind", "column", "denominator", "q", "scale"]);

const KINDS = new Set(METRIC_KINDS.map((k) => k.value));
const RATIO_KINDS = new Set(
  METRIC_KINDS.filter((k) => k.uses.includes("denominator")).map((k) => k.value),
);

type Obj = Record<string, unknown>;
/** A repository as the rules read it: the API's document, or nothing. */
export type RepositoryLike = Partial<SourceRepositoryDto> | Obj;

// ── Python's view of values, so the messages match ───────────────────────────

function isObj(value: unknown): value is Obj {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Truthiness as Python sees it: empty strings, lists and objects are false. */
function truthy(value: unknown): boolean {
  if (Array.isArray(value)) return value.length > 0;
  if (isObj(value)) return Object.keys(value).length > 0;
  return Boolean(value);
}

/** str(value) as Python writes it in an f-string. */
function py(value: unknown): string {
  if (value === undefined || value === null) return "None";
  if (value === true) return "True";
  if (value === false) return "False";
  return String(value);
}

function isName(value: unknown): value is string {
  return typeof value === "string" && value.trim() === value && value.length > 0;
}

function isNumber(value: unknown): value is number {
  return typeof value === "number";
}

function sorted(values: Iterable<string>): string[] {
  return [...values].sort();
}

/** JSON with sorted keys: equality of plain data, as Python's == on dicts. */
function canonical(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonical).join(",")}]`;
  if (isObj(value)) {
    return `{${sorted(Object.keys(value)).map((k) => `${JSON.stringify(k)}:${canonical(value[k])}`).join(",")}}`;
  }
  return JSON.stringify(value);
}

function unique(problems: string[]): string[] {
  return [...new Set(problems)];
}

function duplicated(names: unknown[]): string[] {
  const strings = names.filter((n): n is string => typeof n === "string");
  return sorted(new Set(strings.filter((n) => strings.indexOf(n) !== strings.lastIndexOf(n))));
}

// ── Objectives ───────────────────────────────────────────────────────────────

export function isSynthetic(parameters: unknown): boolean {
  const simulation = isObj(parameters) ? parameters.simulation : undefined;
  const synthetic = isObj(simulation) ? simulation.synthetic : undefined;
  return isObj(synthetic) && Boolean(synthetic.enabled);
}

function metricsOf(conversion: unknown): Obj[] {
  const items = isObj(conversion) ? conversion.metrics : undefined;
  return Array.isArray(items) ? items.filter(isObj) : [];
}

export function objectiveProblems(
  objectives: unknown[],
  conversion: unknown,
  field = "parameters.objectives",
): string[] {
  const produced = new Set(metricsOf(conversion).map((m) => m.name));
  const problems: string[] = [];
  (objectives ?? []).forEach((objective, index) => {
    const name = isObj(objective) ? objective.metric_name : undefined;
    if (typeof name !== "string" || !name) {
      problems.push(`${field}[${index}].metric_name is required`);
    } else if (!produced.has(name)) {
      problems.push(`${field}[${index}]: no metric '${name}' in data_conversion_config`);
    }
  });
  return problems;
}

// ── The manifest ─────────────────────────────────────────────────────────────

/** The columns a metric reads: its column and, for a ratio, the denominator. */
export function metricColumns(item: Partial<MetricItem> | Obj): string[] {
  const columns = [item.column];
  if (RATIO_KINDS.has(item.kind as string)) columns.push(item.denominator);
  return columns.filter((c): c is string => truthy(c));
}

function metricProblems(item: unknown, columns: Set<string> | null, at: string): string[] {
  if (!isObj(item)) return [`${at} must be an object`];
  const problems = sorted(Object.keys(item).filter((k) => !METRIC_KEYS.has(k)))
    .map((k) => `${at}: unknown key '${k}'`);
  if (!isName(item.name)) problems.push(`${at}.name must be a non-empty name`);
  const kind = item.kind;
  if (!KINDS.has(kind as string)) problems.push(`${at}.kind '${py(kind)}' is not a kind the evaluator knows`);
  if (!isName(item.column)) {
    problems.push(`${at}.column must be a non-empty name`);
  } else if (columns !== null && !columns.has(item.column)) {
    problems.push(`${at}.column '${item.column}' is not in columns`);
  }
  if (RATIO_KINDS.has(kind as string)) {
    const denominator = item.denominator;
    if (!isName(denominator)) {
      problems.push(`${at}: a ${py(kind)} needs a denominator column`);
    } else if (columns !== null && !columns.has(denominator)) {
      problems.push(`${at}.denominator '${denominator}' is not in columns`);
    }
  }
  if ("q" in item && !(isNumber(item.q) && item.q > 0 && item.q <= 1)) {
    problems.push(`${at}.q must be a number in (0, 1]`);
  }
  if ("scale" in item && !isNumber(item.scale)) problems.push(`${at}.scale must be a number`);
  return problems;
}

/** Everything wrong with a manifest, each naming its field; empty when valid. */
export function manifestProblems(manifest: unknown): string[] {
  if (!isObj(manifest)) return ["the manifest must be a JSON object"];
  const problems = sorted(Object.keys(manifest).filter((k) => !MANIFEST_KEYS.has(k)))
    .map((k) => `unknown key '${k}'`);
  if (manifest.manifest_version !== MANIFEST_VERSION) problems.push(`manifest_version must be ${MANIFEST_VERSION}`);
  if (!isName(manifest.contract)) problems.push("contract must be a non-empty name");
  if (!(MAC_PROTOCOLS as readonly unknown[]).includes(manifest.mac)) {
    problems.push(`mac must be one of ${MAC_PROTOCOLS.join(", ")}`);
  }
  if ("description" in manifest && typeof manifest.description !== "string") {
    problems.push("description must be text");
  }
  if (!(TIME_UNITS as readonly unknown[]).includes(manifest.time_unit)) {
    problems.push(`time_unit must be one of ${TIME_UNITS.join(", ")}`);
  }

  const rawColumns = manifest.columns;
  let columns: Set<string> | null;
  if (!Array.isArray(rawColumns) || rawColumns.length === 0 || !rawColumns.every(isName)) {
    problems.push("columns must be a non-empty list of names");
    columns = null;
  } else {
    columns = new Set(rawColumns);
    if (columns.size !== rawColumns.length) problems.push("columns names a column twice");
  }

  const roles = manifest.roles;
  if (!isObj(roles)) {
    problems.push("roles must be an object");
  } else {
    for (const key of sorted(Object.keys(roles).filter((k) => ![...REQUIRED_ROLES, ...OPTIONAL_ROLES].includes(k)))) {
      problems.push(`roles: unknown role '${key}'`);
    }
    for (const key of [...REQUIRED_ROLES, ...OPTIONAL_ROLES]) {
      if (!(key in roles) && OPTIONAL_ROLES.includes(key)) continue;
      const value = roles[key];
      if (!isName(value)) {
        problems.push(`roles.${key} must name a column`);
      } else if (columns !== null && !columns.has(value)) {
        problems.push(`roles.${key} '${value}' is not in columns`);
      }
    }
  }

  const metrics = manifest.metrics;
  if (!Array.isArray(metrics) || metrics.length === 0) {
    problems.push("metrics must be a non-empty list");
  } else {
    for (const name of duplicated(metrics.filter(isObj).map((m) => m.name))) {
      problems.push(`metrics: '${name}' is defined twice`);
    }
    metrics.forEach((item, index) => problems.push(...metricProblems(item, columns, `metrics[${index}]`)));
  }
  return problems;
}

/** The data conversion a manifest declares: what an experiment starts from. */
export function manifestConversion(manifest: FirmwareManifest): DataConversionConfigDto {
  const conversion: DataConversionConfigDto = {
    node_col: manifest.roles.node,
    time_col: manifest.roles.time,
    metrics: manifest.metrics.map((m) => ({ ...m })),
  };
  if (manifest.roles.hops) conversion.hops_col = manifest.roles.hops;
  // Same key order as the Python copy, so the two serialise alike.
  return { node_col: conversion.node_col, time_col: conversion.time_col,
    ...(conversion.hops_col ? { hops_col: conversion.hops_col } : {}), metrics: conversion.metrics };
}

/** A repository's manifest, as the API stored it, or why it has none. */
export function repositoryManifest(
  repository: RepositoryLike | null | undefined,
): [FirmwareManifest | null, string | null] {
  if (!repository || !truthy(repository)) return [null, "the repository does not exist"];
  if (truthy(repository.manifest)) return [repository.manifest as FirmwareManifest, null];
  if (truthy(repository.manifest_error)) return [null, String(repository.manifest_error)];
  return [null, `it has no ${MANIFEST_FILE}`];
}

// ── Firmware pairs and experiments ───────────────────────────────────────────

function metricMap(manifest: Obj): string {
  const items = Array.isArray(manifest.metrics) ? manifest.metrics.filter(isObj) : [];
  return canonical(Object.fromEntries(items.map((m) => [m.name as string, m])));
}

/** Why firmwares mapped to different MAC protocols cannot share a Pareto front. */
export function pairProblems(manifests: Record<string, FirmwareManifest | Obj>): string[] {
  const keys = sorted(Object.keys(manifests));
  if (keys.length < 2) return [];
  const [firstKey, ...others] = keys as [string, ...string[]];
  const first = manifests[firstKey] as Obj;
  const problems: string[] = [];
  for (const key of others) {
    const other = manifests[key] as Obj;
    const pair = `source_repository_options.${firstKey} and .${key}`;
    if (other.contract !== first.contract) {
      problems.push(
        `${pair} follow different contracts ('${py(first.contract)}' and '${py(other.contract)}'): ` +
        "their metrics are not the same quantities");
      continue;
    }
    const a = new Set((first.columns as string[]) ?? []);
    const b = new Set((other.columns as string[]) ?? []);
    const differing = sorted([...a, ...b].filter((c) => a.has(c) !== b.has(c)));
    if (differing.length) problems.push(`${pair} print different columns: ${[...new Set(differing)].join(", ")}`);
    if (canonical(other.roles ?? {}) !== canonical(first.roles ?? {})) {
      problems.push(`${pair} name their node, time or hops columns differently`);
    }
    if (other.time_unit !== first.time_unit) problems.push(`${pair} use different time units`);
    if (metricMap(other) !== metricMap(first)) problems.push(`${pair} declare different metrics`);
  }
  return problems;
}

/** What in a data conversion the firmware cannot give. */
export function conversionProblems(
  conversion: unknown,
  manifests: Record<string, FirmwareManifest>,
  field = "data_conversion_config",
): string[] {
  if (!isObj(conversion)) return [`${field} is required`];
  const items = conversion.metrics;
  if (!Array.isArray(items)) return [`${field}.metrics must be a list`];
  const problems: string[] = [];
  for (const name of duplicated(items.filter(isObj).map((m) => m.name))) {
    problems.push(`${field}.metrics: '${name}' is defined twice`);
  }
  for (const key of sorted(Object.keys(manifests))) {
    const manifest = manifests[key]!;
    const where = `source_repository_options.${key}`;
    const roles = manifest.roles;
    const columns = new Set(manifest.columns);
    for (const [convKey, role] of [["node_col", "node"], ["time_col", "time"]] as const) {
      if (conversion[convKey] !== roles[role]) {
        problems.push(
          `${field}.${convKey} is '${py(conversion[convKey])}', but the firmware of ${where} names it '${roles[role]}'`);
      }
    }
    const hops = conversion.hops_col;
    if (hops !== undefined && hops !== null && hops !== roles.hops) {
      problems.push(
        `${field}.hops_col is '${py(hops)}', but the firmware of ${where} ` +
        (roles.hops ? `names it '${roles.hops}'` : "prints no hops"));
    }
    items.forEach((item, index) => {
      const at = `${field}.metrics[${index}]`;
      if (!isObj(item)) {
        problems.push(`${at} must be an object`);
        return;
      }
      if (!KINDS.has(item.kind as string)) problems.push(`${at}.kind '${py(item.kind)}' is not a kind the evaluator knows`);
      if (RATIO_KINDS.has(item.kind as string) && !truthy(item.denominator)) {
        problems.push(`${at}: a ${py(item.kind)} needs a denominator column`);
      }
      for (const column of metricColumns(item)) {
        if (!columns.has(column)) {
          problems.push(`${at} ('${py(item.name)}') reads '${column}', which the firmware of ${where} does not print`);
        }
      }
    });
  }
  return unique(problems);
}

/** Problems with the chosen firmwares, and the manifests of those that have one. */
export function firmwareProblems(
  repositories: Record<string, RepositoryLike | null>,
): [string[], Record<string, FirmwareManifest>] {
  const problems: string[] = [];
  const manifests: Record<string, FirmwareManifest> = {};
  const keys = sorted(Object.keys(repositories));
  if (keys.length === 0) return [["source_repository_options must map a MAC protocol to a firmware"], manifests];
  for (const key of keys) {
    const repository = repositories[key];
    const where = `source_repository_options.${key}`;
    const isMac = (MAC_PROTOCOLS as readonly string[]).includes(key);
    if (!isMac) problems.push(`${where}: '${key}' is not a MAC protocol (${MAC_PROTOCOLS.join(", ")})`);
    if (repository === null || repository === undefined) {
      problems.push(`${where}: the repository does not exist`);
      continue;
    }
    const [manifest, reason] = repositoryManifest(repository);
    if (manifest === null) {
      problems.push(`${where}: firmware '${py(repository.name)}' cannot be chosen, ${reason}`);
      continue;
    }
    if (isMac && manifest.mac !== key) {
      problems.push(`${where}: firmware '${py(repository.name)}' is a ${manifest.mac} firmware`);
    }
    manifests[key] = manifest;
  }
  problems.push(...pairProblems(manifests));
  return [problems, manifests];
}

/** Every reason the experiment cannot run on its firmware; empty when it can. */
export function experimentProblems(
  parameters: unknown,
  conversion: unknown,
  repositories: Record<string, RepositoryLike | null>,
): string[] {
  if (isSynthetic(parameters)) return [];
  const [problems, manifests] = firmwareProblems(repositories);
  const keys = sorted(Object.keys(manifests));
  if (keys.length && problems.length === 0) {
    const key = keys[0]!;
    problems.push(...conversionProblems(conversion, { [key]: manifests[key]! }));
  }
  const objectives = isObj(parameters) && Array.isArray(parameters.objectives) ? parameters.objectives : [];
  problems.push(...objectiveProblems(objectives, conversion));
  return unique(problems);
}

// ── What the forms offer ─────────────────────────────────────────────────────

/** Whether SimLab may offer this firmware at all. */
export function isChoosable(repository: SourceRepositoryDto): boolean {
  return repositoryManifest(repository)[0] !== null;
}

/**
 * The firmwares a form may offer for one MAC protocol. With ``contract``, only
 * those that can share a front with a firmware already chosen.
 */
export function choosableFor(
  repositories: SourceRepositoryDto[],
  mac: string,
  contract?: string | null,
): SourceRepositoryDto[] {
  return repositories.filter((r) => {
    const [manifest] = repositoryManifest(r);
    return manifest !== null && manifest.mac === mac && (!contract || manifest.contract === contract);
  });
}

/** The newest firmware for a MAC: the highest contract version, then the name. */
export function preferredFirmware(
  repositories: SourceRepositoryDto[],
  mac: string,
): SourceRepositoryDto | undefined {
  const version = (r: SourceRepositoryDto) => {
    const match = /\/(\d+)$/.exec(r.manifest?.contract ?? "");
    return match ? Number(match[1]) : 0;
  };
  return [...choosableFor(repositories, mac)]
    .sort((a, b) => version(b) - version(a) || a.name.localeCompare(b.name))[0];
}

/**
 * The objectives after a change of conversion, and the metrics dropped.
 *
 * An objective the new conversion does not produce would be NaN in every
 * run, so its metric is cleared, in place: the operator picks the one that
 * takes its position. The order is kept because the optimiser reads the
 * objectives as axes, and NSGA-III's reference points, niching and tie
 * draws follow that order: [latency, energy, throughput] and
 * [latency, throughput, energy] are different runs.
 *
 * When no objective survives, the defaults take their place under the same
 * rule, if the conversion gives any of them; failing that, one empty
 * objective for the operator to fill.
 */
export function objectivesFor(
  objectives: ObjectiveItem[],
  conversion: DataConversionConfigDto,
  defaults: ObjectiveItem[],
): { objectives: ObjectiveItem[]; dropped: string[] } {
  const names = new Set(conversion.metrics.map((m) => m.name));
  const given = (o: ObjectiveItem) => !!o.metric_name && names.has(o.metric_name);
  const cleared = (list: ObjectiveItem[]) =>
    list.map((o) => (o.metric_name && !given(o) ? { ...o, metric_name: "" } : { ...o }));
  const dropped = objectives.filter((o) => o.metric_name && !given(o)).map((o) => o.metric_name);
  let next = objectives.some(given) ? cleared(objectives)
    : defaults.some(given) ? cleared(defaults)
    : [];
  if (!next.length) next = [{ ...(defaults[0] ?? { goal: "min" }), metric_name: "" } as ObjectiveItem];
  return { objectives: next, dropped };
}

/** Repositories mapped by option key, as the rules read them. */
export function repositoriesByKey(
  options: Record<string, string>,
  repositories: SourceRepositoryDto[],
): Record<string, RepositoryLike | null> {
  return Object.fromEntries(Object.entries(options).map(([key, id]) => [
    key, (repositories.find((r) => r.id === id) ?? null) as RepositoryLike | null,
  ]));
}
