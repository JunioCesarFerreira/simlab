// @vitest-environment vue-renderer
import { afterEach, describe, expect, it, vi } from "vitest";
import { h } from "vue";
import {
  buttonWithText, change, click, mount, optionValues, selects, textOf, unmountAll,
} from "../../../../test/hostRenderer";
import Step2Experiment from "../steps/Step2Experiment.vue";
import type { Step2Value } from "../steps/Step2Experiment.vue";
import Step4DataConversion from "../steps/Step4DataConversion.vue";
import Step5Objectives from "../steps/Step5Objectives.vue";
import { manifestConversion } from "../../../../lib/firmwareContract";
import type { FirmwareManifest, SourceRepositoryDto } from "../../../../types/simlab";
import V1_CSMA from "../../../../../../../firmware/rpl-udp-csma/simlab-metrics.json";
import V1_TSCH from "../../../../../../../firmware/rpl-udp-tsch/simlab-metrics.json";
import V2_CSMA from "../../../../../../../firmware/rpl-udp-csma-v2/simlab-metrics.json";
import V2_TSCH from "../../../../../../../firmware/rpl-udp-tsch-v2/simlab-metrics.json";

// RouterLink needs a router instance we do not have here.
vi.mock("vue-router", () => ({
  RouterLink: (props: { to?: string }, ctx: { slots: { default?: () => unknown } }) =>
    h("a", { href: props.to }, ctx.slots.default?.() as never),
}));

afterEach(unmountAll);

const repo = (id: string, manifest: unknown, extra: Partial<SourceRepositoryDto> = {}): SourceRepositoryDto => ({
  id, name: id, description: "", source_files: [],
  manifest: structuredClone(manifest) as FirmwareManifest | null, manifest_error: null, ...extra,
});
const REPOS = [
  repo("c1", V1_CSMA), repo("t1", V1_TSCH), repo("c2", V2_CSMA), repo("t2", V2_TSCH),
  repo("old", null), repo("bad", null, { manifest_error: "invalid" }),
];

describe("step 2: choosing the firmware", () => {
  function step2(sourceOptions: Step2Value["sourceOptions"], firmwareIssues: string[] = []) {
    const emitted: Step2Value[] = [];
    const modelValue = {
      name: "x", strategy: "nsga3", sourceOptions, populationSize: 10, numberOfGenerations: 1,
      randomSeed: 1, probCx: 0.8, probMt: 0.1, perGeneProb: 0.1, crossoverMethod: "",
      divisions: 4, applyCoverageRepair: true, extraParams: {},
    } satisfies Step2Value;
    const root = mount(Step2Experiment as never, {
      modelValue, problemName: "problem1", objectivesCount: 3, repositories: REPOS,
      repositoriesLoading: false, firmwareIssues, showValidation: false,
      "onUpdate:modelValue": (v: Step2Value) => emitted.push(v),
    });
    // Per row: the protocol select, then the firmware select.
    const firmwareSelects = selects(root).filter((s) => optionValues(s).includes(""));
    return { root, emitted, firmwareSelects };
  }

  it("offers only firmware with a manifest, of the row's MAC", () => {
    const { firmwareSelects } = step2([{ protocol: "csma", repoId: "" }]);
    expect(optionValues(firmwareSelects[0]!)).toEqual(["", "c1", "c2"]);
  });

  it("offers the second row only the contract of the first", () => {
    const { firmwareSelects } = step2([{ protocol: "csma", repoId: "c2" }, { protocol: "tsch", repoId: "t2" }]);
    expect(optionValues(firmwareSelects[1]!)).toEqual(["", "t2"]);
  });

  it("says how many repositories are not offered, and why", () => {
    expect(textOf(step2([{ protocol: "csma", repoId: "" }]).root))
      .toContain("2 repositories are not offered: without a valid manifest");
  });

  it("moves the second row to the new contract when the first changes", () => {
    const { emitted, firmwareSelects } = step2(
      [{ protocol: "csma", repoId: "c2" }, { protocol: "tsch", repoId: "t2" }]);
    change(firmwareSelects[0]!, "c1");
    expect(emitted[emitted.length - 1]!.sourceOptions).toEqual(
      [{ protocol: "csma", repoId: "c1" }, { protocol: "tsch", repoId: "t1" }]);
  });

  it("a new row gets a firmware of the first row's contract", () => {
    const { root, emitted } = step2([{ protocol: "csma", repoId: "c1" }]);
    click(buttonWithText(root, "Add protocol mapping"));
    expect(emitted[emitted.length - 1]!.sourceOptions[1]).toEqual({ protocol: "tsch", repoId: "t1" });
  });

  it("shows why the chosen firmware cannot run the experiment", () => {
    const { root } = step2([{ protocol: "csma", repoId: "c2" }], ["source_repository_options.csma: boom"]);
    expect(textOf(root)).toContain("source_repository_options.csma: boom");
  });
});

describe("step 4: the data conversion", () => {
  const manifest = structuredClone(V1_CSMA) as FirmwareManifest;

  it("asks for a firmware first", () => {
    const root = mount(Step4DataConversion as never, {
      modelValue: { node_col: "", time_col: "", metrics: [] }, manifest: null, problems: [], showValidation: false,
    });
    expect(textOf(root)).toContain("Choose a firmware in step 2");
  });

  it("shows the firmware's columns and offers only them", () => {
    const root = mount(Step4DataConversion as never, {
      modelValue: manifestConversion(manifest), manifest, problems: [], showValidation: false,
    });
    const text = textOf(root);
    expect(text).toContain("rpl-udp-report/1");
    expect(text).toContain("root_time_now");
    const column = selects(root).find((s) => optionValues(s).includes("rtt_latency"))!;
    expect(optionValues(column).slice(1)).toEqual(manifest.columns);
    expect(text).not.toContain("Use the firmware's metrics");
  });

  it("keeps a column the firmware does not print visible, marked, with the problem", () => {
    const conversion = manifestConversion(manifest);
    conversion.metrics[0] = { name: "latency", kind: "median", column: "latency" };
    const root = mount(Step4DataConversion as never, {
      modelValue: conversion, manifest, problems: ["reads 'latency', which the firmware does not print"],
      showValidation: false,
    });
    const text = textOf(root);
    expect(text).toContain("latency (not printed)");
    expect(text).toContain("which the firmware does not print");
    expect(text).toContain("Use the firmware's metrics");
  });

  it("goes back to the firmware's metrics", () => {
    const emitted: unknown[] = [];
    const conversion = { ...manifestConversion(manifest), metrics: [] };
    const root = mount(Step4DataConversion as never, {
      modelValue: conversion, manifest, problems: [], showValidation: false,
      "onUpdate:modelValue": (v: unknown) => emitted.push(v),
    });
    click(buttonWithText(root, "Use the firmware's metrics"));
    expect(emitted[emitted.length - 1]).toEqual(manifestConversion(manifest));
  });
});

describe("step 5: the objectives", () => {
  it("offers only the metrics of the conversion", () => {
    const root = mount(Step5Objectives as never, {
      modelValue: [{ metric_name: "latency", goal: "min" }], metricNames: ["latency", "energy"],
      seedsCount: 3, showValidation: false,
    });
    expect(optionValues(selects(root)[0]!)).toEqual(["", "latency", "energy"]);
  });

  it("flags an objective the conversion does not produce", () => {
    const root = mount(Step5Objectives as never, {
      modelValue: [{ metric_name: "power_mw", goal: "min" }], metricNames: ["latency", "energy"],
      seedsCount: 3, showValidation: false,
    });
    const text = textOf(root);
    expect(text).toContain("power_mw (not in the conversion)");
    expect(text).toContain("would be NaN in every simulation");
  });
});
