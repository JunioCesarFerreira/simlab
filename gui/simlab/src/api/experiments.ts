import client from "./client";
import type {
  ExperimentCreateDto,
  ExperimentDto,
  ExperimentFullDto,
  ExperimentInfoDto,
  ExperimentStatus,
  FirmwareSnapshotDto,
  PlacementDistributionDto,
  RuntimeMetricsDto,
  RuntimeMetricsSeriesResponseDto,
  RuntimeMetricsStatus,
} from "../types/simlab";

type BackendExperimentInfo = Omit<ExperimentInfoDto, "status">;

export async function getExperimentsByStatus(
  status: ExperimentStatus,
): Promise<ExperimentInfoDto[]> {
  const { data } = await client.get<BackendExperimentInfo[]>(`/experiments/by-status/${status}`);
  return data.map((e) => ({ ...e, status }));
}

export async function getAllExperiments(): Promise<ExperimentInfoDto[]> {
  // Single listing endpoint: the status comes from the backend, so experiments
  // never silently vanish if a new status value is introduced server-side.
  const { data } = await client.get<ExperimentInfoDto[]>("/experiments/");
  return data;
}

export async function getExperiment(id: string): Promise<ExperimentDto> {
  const { data } = await client.get<ExperimentDto>(`/experiments/${id}`);
  return data;
}

export async function getExperimentFull(
  id: string,
  signal?: AbortSignal,
): Promise<ExperimentFullDto> {
  const { data } = await client.get<ExperimentFullDto>(`/experiments/${id}/full`, { signal });
  return data;
}

export async function updateExperiment(id: string, updates: { name?: string }): Promise<boolean> {
  const { data } = await client.put<boolean>(`/experiments/${id}`, updates);
  return data;
}

export async function deleteExperiment(id: string): Promise<boolean> {
  const { data } = await client.delete<boolean>(`/experiments/${id}`);
  return data;
}

export async function updateExperimentStatus(
  id: string,
  status: ExperimentStatus,
): Promise<boolean> {
  const { data } = await client.patch<boolean>(`/experiments/${id}/status`, null, {
    params: { new_status: status },
  });
  return data;
}

export async function createExperiment(payload: ExperimentCreateDto): Promise<string> {
  const { data } = await client.post<string>("/experiments/", payload);
  return data;
}

/**
 * The telemetry series of the current run, or of the earlier run numbered
 * `run` (1 is the first; see `ExperimentDto.runs`).
 */
export async function getRuntimeMetricsSeries(
  id: string,
  maxPoints = 1000,
  run?: number,
): Promise<RuntimeMetricsSeriesResponseDto> {
  const params: Record<string, number> = { max_points: maxPoints };
  if (run !== undefined) params.run = run;
  const { data } = await client.get<RuntimeMetricsSeriesResponseDto>(
    `/experiments/${id}/runtime-metrics`,
    { params },
  );
  return data;
}

export interface CollectRuntimeMetricsResponse {
  status: RuntimeMetricsStatus;
  runtime_metrics: RuntimeMetricsDto | null;
}

/**
 * Manually (re)collect runtime metrics from Prometheus for an experiment.
 * Optionally overrides the [start, end] window (naive ISO strings, no timezone
 * suffix — interpreted in the server's local time, matching stored timestamps).
 */
export async function collectRuntimeMetrics(
  id: string,
  interval?: { start?: string; end?: string },
): Promise<CollectRuntimeMetricsResponse> {
  const { data } = await client.post<CollectRuntimeMetricsResponse>(
    `/experiments/${id}/runtime-metrics/collect`,
    { start: interval?.start ?? null, end: interval?.end ?? null },
  );
  return data;
}

export async function plotParetoResults(
  id: string,
  objectives: string[],
  minimize: boolean[],
): Promise<{ status: string; output: string }> {
  const { data } = await client.post<{ status: string; output: string }>(
    `/experiments/${id}/plot-pareto`,
    { objectives, minimize },
  );
  return data;
}

/**
 * Firmware captured when the experiment started. Rejects with a 404 for runs
 * that predate firmware tracking — snapshots are never backfilled.
 */
export async function getFirmwareSnapshot(id: string): Promise<FirmwareSnapshotDto> {
  const { data } = await client.get<FirmwareSnapshotDto>(`/experiments/${id}/firmware`);
  return data;
}

/**
 * Raw text of one firmware file, scoped to this experiment's snapshot.
 * The default transform is disabled so a source file that happens to be valid
 * JSON still comes back as text rather than a parsed object.
 */
export async function getFirmwareFileContent(
  experimentId: string,
  fileId: string,
  run?: number,
): Promise<string> {
  const { data } = await client.get<string>(
    `/experiments/${experimentId}/firmware/files/${fileId}/content`,
    {
      responseType: "text",
      transformResponse: [(v) => v],
      // An earlier run's snapshot; left out, the current run's.
      ...(run !== undefined ? { params: { run } } : {}),
    },
  );
  return data;
}

/**
 * How this experiment's simulations were spread over hosts and workers.
 *
 * Served on demand rather than carried on the experiment document: it is an
 * aggregation over the simulations, and only the detail page asks for it.
 * An experiment that placed nothing answers with an empty distribution, not
 * a 404 — "nothing ran yet" is a valid answer.
 */
export async function getExperimentPlacement(id: string): Promise<PlacementDistributionDto> {
  const { data } = await client.get<PlacementDistributionDto>(`/experiments/${id}/placement`);
  return data;
}
