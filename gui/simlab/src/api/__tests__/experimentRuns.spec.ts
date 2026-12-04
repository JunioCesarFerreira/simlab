/**
 * An earlier run's firmware and telemetry are read by its number; left out,
 * the requests are the current run's, exactly as before runs were archived.
 */
import { beforeEach, describe, expect, it, vi } from "vitest";
import client from "../client";
import { getFirmwareFileContent, getRuntimeMetricsSeries } from "../experiments";

vi.mock("../client", () => ({ default: { get: vi.fn() } }));

describe("reading an earlier run", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(client.get).mockResolvedValue({ data: {} });
  });

  it("asks for that run's telemetry series", async () => {
    await getRuntimeMetricsSeries("exp1", 500, 2);

    const [url, config] = vi.mocked(client.get).mock.calls[0]!;
    expect(url).toBe("/experiments/exp1/runtime-metrics");
    expect(config?.params).toEqual({ max_points: 500, run: 2 });
  });

  it("asks for the current run's series when no run is given", async () => {
    await getRuntimeMetricsSeries("exp1", 500);

    expect(vi.mocked(client.get).mock.calls[0]![1]?.params).toEqual({ max_points: 500 });
  });

  it("scopes a firmware file to that run's snapshot", async () => {
    await getFirmwareFileContent("exp1", "f1", 1);

    const [url, config] = vi.mocked(client.get).mock.calls[0]!;
    expect(url).toBe("/experiments/exp1/firmware/files/f1/content");
    expect(config?.params).toEqual({ run: 1 });
    expect(config?.responseType).toBe("text");
  });

  it("sends no run for the current snapshot", async () => {
    await getFirmwareFileContent("exp1", "f1");

    expect(vi.mocked(client.get).mock.calls[0]![1]?.params).toBeUndefined();
  });
});
