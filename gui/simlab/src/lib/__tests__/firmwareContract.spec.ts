import { describe, expect, it } from "vitest";
import {
  choosableFor,
  experimentProblems,
  isChoosable,
  manifestConversion,
  manifestProblems,
  metricColumns,
  objectivesFor,
  preferredFirmware,
  repositoriesByKey,
  type RepositoryLike,
} from "../firmwareContract";
import type { FirmwareManifest, ObjectiveItem, SourceRepositoryDto } from "../../types/simlab";
// The Python rules run the same file (pylib/tests/test_firmware_contract.py):
// the wizard must give the operator the reasons the API would.
import CASES from "../../../../../pylib/tests/fixtures/firmware_contract_cases.json";
import V1_CSMA from "../../../../../firmware/rpl-udp-csma/simlab-metrics.json";
import V1_TSCH from "../../../../../firmware/rpl-udp-tsch/simlab-metrics.json";
import V2_CSMA from "../../../../../firmware/rpl-udp-csma-v2/simlab-metrics.json";
import V2_TSCH from "../../../../../firmware/rpl-udp-tsch-v2/simlab-metrics.json";

const SHIPPED: Record<string, unknown> = {
  "rpl-udp-csma": V1_CSMA, "rpl-udp-tsch": V1_TSCH,
  "rpl-udp-csma-v2": V2_CSMA, "rpl-udp-tsch-v2": V2_TSCH,
};

describe("the cases shared with pylib/firmware_contract.py", () => {
  for (const c of CASES.manifest_cases) {
    it(`manifest: ${c.name}`, () => {
      expect(manifestProblems(c.manifest)).toEqual(c.problems);
    });
  }
  for (const c of CASES.experiment_cases) {
    it(`experiment: ${c.name}`, () => {
      expect(experimentProblems(c.parameters, c.conversion,
        c.repositories as Record<string, RepositoryLike | null>)).toEqual(c.problems);
    });
  }
});

const manifestOf = (directory: string): FirmwareManifest =>
  structuredClone(SHIPPED[directory]) as FirmwareManifest;

function repo(id: string, directory: string | null, extra: Partial<SourceRepositoryDto> = {}): SourceRepositoryDto {
  return {
    id, name: directory ?? id, description: "", source_files: [],
    manifest: directory ? manifestOf(directory) : null, manifest_error: null, ...extra,
  };
}

const REPOS = [
  repo("c1", "rpl-udp-csma"), repo("t1", "rpl-udp-tsch"),
  repo("c2", "rpl-udp-csma-v2"), repo("t2", "rpl-udp-tsch-v2"),
  repo("old", null), repo("bad", null, { manifest_error: "simlab-metrics.json: mac must be one of csma, tsch" }),
];

describe("what the forms offer", () => {
  it("never a firmware without a valid manifest", () => {
    expect(REPOS.filter(isChoosable).map((r) => r.id)).toEqual(["c1", "t1", "c2", "t2"]);
  });

  it("for a MAC, only its firmwares", () => {
    expect(choosableFor(REPOS, "tsch").map((r) => r.id)).toEqual(["t1", "t2"]);
  });

  it("for the second MAC, only the contract of the first", () => {
    expect(choosableFor(REPOS, "tsch", "rpl-udp-report/2").map((r) => r.id)).toEqual(["t2"]);
  });

  it("prefers the newest contract", () => {
    expect(preferredFirmware(REPOS, "csma")?.id).toBe("c2");
    expect(preferredFirmware([repo("old", null)], "csma")).toBeUndefined();
  });

  it("maps option keys to repositories, an unknown id to null", () => {
    expect(repositoriesByKey({ csma: "c2", tsch: "gone" }, REPOS)).toEqual({ csma: REPOS[2], tsch: null });
  });
});

describe("the shipped manifests", () => {
  it("are valid", () => {
    for (const d of ["rpl-udp-csma", "rpl-udp-tsch", "rpl-udp-csma-v2", "rpl-udp-tsch-v2"]) {
      expect(manifestProblems(manifestOf(d)), d).toEqual([]);
    }
  });

  it("give the conversion the Python copy gives", () => {
    const conversion = manifestConversion(manifestOf("rpl-udp-csma-v2"));
    expect(conversion.node_col).toBe("node");
    expect(conversion.time_col).toBe("root_time_now");
    expect(conversion.hops_col).toBe("hops");
    expect(conversion.metrics).toEqual(manifestOf("rpl-udp-csma-v2").metrics);
  });

  it("v2 accepts its own conversion and the default objectives; v1 does not have power_mw", () => {
    const objectives = ["latency", "power_mw", "throughput"].map((metric_name) => ({ metric_name }));
    const v2 = manifestConversion(manifestOf("rpl-udp-csma-v2"));
    expect(experimentProblems({ objectives }, v2, repositoriesByKey({ csma: "c2", tsch: "t2" }, REPOS))).toEqual([]);
    const v1 = manifestConversion(manifestOf("rpl-udp-csma"));
    expect(experimentProblems({ objectives }, v1, repositoriesByKey({ csma: "c1" }, REPOS))).toEqual([
      "parameters.objectives[1]: no metric 'power_mw' in data_conversion_config",
    ]);
  });
});

it("a ratio reads its denominator too", () => {
  expect(metricColumns({ kind: "ratio_sum", column: "e", denominator: "t" })).toEqual(["e", "t"]);
  expect(metricColumns({ kind: "mean", column: "e", denominator: "t" })).toEqual(["e"]);
});

describe("objectives when the firmware changes", () => {
  const DEFAULTS: ObjectiveItem[] = [
    { metric_name: "latency", goal: "min", aggregator: "mean" },
    { metric_name: "power_mw", goal: "min", aggregator: "mean" },
    { metric_name: "throughput", goal: "max", aggregator: "mean" },
  ];
  const v1 = manifestConversion(manifestOf("rpl-udp-csma"));

  it("clears, in place, those the new conversion does not give, and names them", () => {
    const { objectives, dropped } = objectivesFor(DEFAULTS, v1, DEFAULTS);
    expect(objectives.map((o) => o.metric_name)).toEqual(["latency", "", "throughput"]);
    expect(dropped).toEqual(["power_mw"]);
  });

  it("keeps the cleared objective's goal and aggregator, and the order", () => {
    // The order is the optimiser's order: the operator's replacement for
    // power_mw lands second, as energy did in the experiments run on v1
    // before the manifests ([latency, energy, throughput]).
    const { objectives } = objectivesFor(DEFAULTS, v1, DEFAULTS);
    expect(objectives[1]).toEqual({ metric_name: "", goal: "min", aggregator: "mean" });
    expect(objectives[2]).toEqual(DEFAULTS[2]);
  });

  it("does not change the objectives it is given", () => {
    const mine = DEFAULTS.map((o) => ({ ...o }));
    objectivesFor(mine, v1, DEFAULTS);
    expect(mine).toEqual(DEFAULTS);
  });

  it("keeps an objective left empty by the operator", () => {
    const { objectives, dropped } = objectivesFor(
      [{ metric_name: "", goal: "max" }, { metric_name: "latency", goal: "min" }], v1, DEFAULTS);
    expect(objectives.map((o) => o.metric_name)).toEqual(["", "latency"]);
    expect(dropped).toEqual([]);
  });

  it("falls back to the defaults, under the same rule, when none is left", () => {
    const { objectives, dropped } = objectivesFor([{ metric_name: "power_mw", goal: "min" }], v1, DEFAULTS);
    expect(objectives.map((o) => o.metric_name)).toEqual(["latency", "", "throughput"]);
    expect(dropped).toEqual(["power_mw"]);
  });

  it("leaves one empty objective when not even a default is given", () => {
    const { objectives } = objectivesFor(DEFAULTS, { node_col: "n", time_col: "t", metrics: [] }, DEFAULTS);
    expect(objectives).toHaveLength(1);
    expect(objectives[0]!.metric_name).toBe("");
  });
});
