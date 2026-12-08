// @vitest-environment vue-renderer
import { afterEach, describe, expect, it } from "vitest";
import FirmwareManifestPanel from "../FirmwareManifestPanel.vue";
import { buttonWithText, click, mount, textOf, unmountAll } from "../../../test/hostRenderer";
import type { FirmwareManifest, SourceRepositoryDto } from "../../../types/simlab";
import V2_CSMA from "../../../../../../firmware/rpl-udp-csma-v2/simlab-metrics.json";

afterEach(unmountAll);

const repository = (extra: Partial<SourceRepositoryDto>): SourceRepositoryDto => ({
  id: "r1", name: "fw", description: "", source_files: [], manifest: null, manifest_error: null, ...extra,
});

describe("FirmwareManifestPanel", () => {
  it("shows what a valid manifest declares", () => {
    const text = textOf(mount(FirmwareManifestPanel as never, {
      repository: repository({ manifest: structuredClone(V2_CSMA) as FirmwareManifest }),
    }));
    expect(text).toContain("available to experiments");
    expect(text).toContain("rpl-udp-report/2");
    expect(text).toContain("root_time_now (ms)");
    expect(text).toContain("power_mw ratio_sum total_energy_mj ÷ energy_time_ms");
  });

  it("says why an invalid manifest keeps the firmware out", () => {
    const text = textOf(mount(FirmwareManifestPanel as never, {
      repository: repository({ manifest_error: "simlab-metrics.json: mac must be one of csma, tsch" }),
    }));
    expect(text).toContain("invalid");
    expect(text).toContain("mac must be one of csma, tsch");
    expect(text).toContain("does not offer this firmware");
  });

  it("names the missing file", () => {
    const text = textOf(mount(FirmwareManifestPanel as never, { repository: repository({}) }));
    expect(text).toContain("missing");
    expect(text).toContain("has no simlab-metrics.json");
  });

  it("asks for the manifest to be read again", () => {
    let asked = 0;
    const root = mount(FirmwareManifestPanel as never, {
      repository: repository({}), onRefresh: () => { asked += 1; },
    });
    click(buttonWithText(root, "Read again"));
    expect(asked).toBe(1);
  });
});
