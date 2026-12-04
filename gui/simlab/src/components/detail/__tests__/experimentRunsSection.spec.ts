// @vitest-environment vue-renderer
import { afterEach, describe, expect, it, vi } from "vitest";
import { createRenderer, defineComponent, h } from "vue";
import ExperimentRunsSection from "../ExperimentRunsSection.vue";
import type { ExperimentRunDto } from "../../../types/simlab";

// The two sections each run is shown with are tested on their own; here only
// what they are given matters.
const received = vi.hoisted(() => ({
  firmware: [] as Record<string, unknown>[],
  metrics: [] as Record<string, unknown>[],
}));
vi.mock("../FirmwareSnapshotSection.vue", () => {
  const stub = (props: Record<string, unknown>) => {
    received.firmware.push(props);
    return h("div", { class: "fw-stub" });
  };
  stub.props = ["experimentId", "snapshot", "started", "run"];
  return { default: stub };
});
vi.mock("../RuntimeMetricsSection.vue", () => {
  const stub = (props: Record<string, unknown>) => {
    received.metrics.push(props);
    return h("div", { class: "rm-stub" });
  };
  stub.props = ["experimentId", "metrics", "startTime", "endTime", "run"];
  return { default: stub };
});

interface HostNode {
  tag: string;
  parent: HostNode | null;
  children: HostNode[];
  text: string;
  props: Record<string, unknown>;
}
const node = (tag = "", text = ""): HostNode => ({
  tag, parent: null, children: [], text, props: {},
});
function remove(child: HostNode) {
  const siblings = child.parent?.children;
  if (siblings) siblings.splice(siblings.indexOf(child), 1);
  child.parent = null;
}
const renderer = createRenderer<HostNode, HostNode>({
  createElement: (tag) => node(String(tag)),
  createText: (text) => node("#text", text),
  createComment: () => node("#comment"),
  setText: (el, text) => { el.text = text; },
  setElementText: (el, text) => { el.text = text; },
  parentNode: (el) => el.parent,
  nextSibling: (el) =>
    el.parent?.children[el.parent.children.indexOf(el) + 1] ?? null,
  patchProp: (el, key, _previous, value) => { el.props[key] = value; },
  remove,
  insert: (el, parent, anchor) => {
    if (el.parent) remove(el);
    el.parent = parent;
    parent.children.splice(
      anchor ? parent.children.indexOf(anchor) : parent.children.length, 0, el,
    );
  },
});
function textOf(el: HostNode): string {
  return (el.text + el.children.map(textOf).join(" ")).replace(/\s+/g, " ").trim();
}

const unmounts: (() => void)[] = [];
afterEach(() => {
  unmounts.splice(0).forEach((unmount) => unmount());
  received.firmware.length = 0;
  received.metrics.length = 0;
});

function mount(runs: ExperimentRunDto[]): HostNode {
  const root = node("root");
  const app = renderer.createApp(defineComponent({
    setup: () => () => h(ExperimentRunsSection, { experimentId: "exp-1", runs }),
  }));
  app.mount(root);
  unmounts.push(() => app.unmount());
  return root;
}

const first: ExperimentRunDto = {
  number: 1,
  status: "Done",
  system_message: "Experiment completed.",
  start_time: "2026-11-01T10:00:00Z",
  end_time: "2026-11-01T12:30:00Z",
  firmware_snapshot: { status: "captured", schema_version: 1, repositories: [] },
  runtime_metrics: { status: "completed", summary: {} },
};
const second: ExperimentRunDto = {
  number: 2,
  status: "Cancelled",
  start_time: "2026-11-02T09:00:00Z",
  end_time: "2026-11-02T09:00:45Z",
};

describe("ExperimentRunsSection", () => {
  it("lists the earlier runs, newest first, and names the current one", () => {
    const rendered = textOf(mount([first, second]));

    expect(rendered).toContain("Earlier runs (2)");
    expect(rendered).toContain("run again 2 times");
    expect(rendered).toContain("run 3's");
    expect(rendered.indexOf("Run 2")).toBeLessThan(rendered.indexOf("Run 1"));
    expect(rendered).toContain("Experiment completed.");
    expect(rendered).toContain("(2h 30m)");
    expect(rendered).toContain("(45s)");
  });

  it("shows each run's own firmware and telemetry, by its number", () => {
    mount([first]);

    expect(received.firmware).toEqual([
      expect.objectContaining({
        experimentId: "exp-1", snapshot: first.firmware_snapshot, run: 1, started: true,
      }),
    ]);
    expect(received.metrics).toEqual([
      expect.objectContaining({
        experimentId: "exp-1", metrics: first.runtime_metrics, run: 1,
        startTime: first.start_time, endTime: first.end_time,
      }),
    ]);
  });

  it("says once for a single earlier run", () => {
    expect(textOf(mount([first]))).toContain("run again once");
  });
});
