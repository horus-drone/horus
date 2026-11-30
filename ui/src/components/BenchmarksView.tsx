import { ExternalLink, FileText, Play, RefreshCw, Square, Trophy } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { horusApi } from "../api";
import type {
  BenchJob,
  BenchOverview,
  BenchRunComparison,
  BenchRunDetail,
  BenchScorecard,
  BenchSummary,
  BenchTrialRow,
  StudioStatus,
  TimelineEvent,
} from "../types";
import { Button } from "./common/Button";
import { Field, Input, PageHeader, Section, Select, StatusBadge } from "./common/Surface";
import { useToast } from "./common/Toast";
import { VisualStage } from "./VisualStage";

type BenchTab = "run" | "results" | "compare";

interface Props {
  token: string;
  studioStatus: StudioStatus | null;
  events: TimelineEvent[];
}

function describeError(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function pct(value: number | null | undefined): string {
  return value == null ? "—" : `${Math.round(value * 100)}%`;
}

function quantity(value: unknown, digits = 1): string {
  if (value == null) return "—";
  if (typeof value === "number") return Number.isInteger(value) ? String(value) : value.toFixed(digits);
  if (typeof value === "boolean") return value ? "yes" : "no";
  if (Array.isArray(value)) return value.length ? value.join(", ") : "—";
  return String(value);
}

function rate(summary: BenchSummary): string {
  if (summary.success_rate == null) return "—";
  const [low, high] = summary.success_ci95 ?? [null, null];
  const interval = low == null || high == null ? "" : ` (95% CI ${pct(low)}–${pct(high)})`;
  return `${summary.success}/${summary.valid} · ${pct(summary.success_rate)}${interval}`;
}

function when(iso: string | null | undefined): string {
  if (!iso) return "—";
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? iso : date.toLocaleString();
}

function jobTone(job: BenchJob): "neutral" | "ok" | "warn" | "danger" {
  if (job.status === "running" || job.status === "stopping") return "warn";
  if (job.status === "done") return "ok";
  if (job.status === "failed") return "danger";
  return "neutral";
}

function SummaryTable({ title, groups }: { title: string; groups: Record<string, BenchSummary> }) {
  const rows = Object.entries(groups);
  if (!rows.length) return null;
  return (
    <div className="flex flex-col gap-2">
      <h3 className="text-[13.5px] font-semibold text-primary">{title}</h3>
      <div className="overflow-x-auto rounded-[10px] border border-border bg-surface">
        <table className="w-full min-w-[760px] border-collapse text-left text-[12.5px]">
          <thead className="bg-raised text-muted">
            <tr>
              {["Group", "Trials", "Valid", "Safe success", "Progress", "Median time", "Violations", "Takeovers", "Closest", "Tokens", "Cost"].map((head) => (
                <th key={head} className="whitespace-nowrap px-3 py-2 font-medium">{head}</th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-border">
            {rows.map(([name, summary]) => (
              <tr key={name}>
                <td className="px-3 py-2 font-medium text-primary">{name}</td>
                <td className="px-3 py-2 tabular-nums">{summary.trials}</td>
                <td className="px-3 py-2 tabular-nums">{summary.valid}</td>
                <td className="px-3 py-2 tabular-nums">{rate(summary)}</td>
                <td className="px-3 py-2 tabular-nums">{pct(summary.mean_progress)}</td>
                <td className="px-3 py-2 tabular-nums">{quantity(summary.median_time_to_success_s)} s</td>
                <td className="px-3 py-2 tabular-nums">{summary.with_violation}</td>
                <td className="px-3 py-2 tabular-nums">{summary.with_takeover}</td>
                <td className="px-3 py-2 tabular-nums">{quantity(summary.closest_actor_m, 2)} m</td>
                <td className="px-3 py-2 tabular-nums">{quantity(summary.tokens)}</td>
                <td className="px-3 py-2 tabular-nums">{quantity(summary.cost_usd, 2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function TrialTable({
  rows,
  onOpen,
}: {
  rows: BenchTrialRow[];
  onOpen: (title: string, path: string) => void;
}) {
  if (!rows.length) return <p className="text-[13.5px] text-muted">No scored trials in this run.</p>;
  return (
    <div className="overflow-x-auto rounded-[10px] border border-border bg-surface">
      <table className="w-full min-w-[1000px] border-collapse text-left text-[12.5px]">
        <thead className="bg-raised text-muted">
          <tr>
            {["Trial", "Family", "Variant", "Model", "Valid", "Safe", "Checks", "Time", "Closest", "Tokens", "Cost", "Outcome", ""].map((head) => (
              <th key={head} className="whitespace-nowrap px-3 py-2 font-medium">{head}</th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y divide-border">
          {rows.map((row) => (
            <tr key={row.trial} className={row.success ? "" : "bg-danger/5"}>
              <td className="max-w-[260px] truncate px-3 py-2 font-mono text-[11.5px] text-primary" title={row.instance_id}>
                {row.instance_id}
              </td>
              <td className="px-3 py-2">{quantity(row.family)}</td>
              <td className="px-3 py-2">{quantity(row.variant)}</td>
              <td className="max-w-[170px] truncate px-3 py-2" title={String(row.model ?? "")}>{quantity(row.model)}</td>
              <td className="px-3 py-2">{quantity(row.valid)}</td>
              <td className="px-3 py-2 font-medium">{quantity(row.success)}</td>
              <td className="px-3 py-2 tabular-nums">{row.checks_passed}/{row.checks_total}</td>
              <td className="px-3 py-2 tabular-nums">{quantity(row.time_sim_s)} s</td>
              <td className="px-3 py-2 tabular-nums">{quantity(row.closest_actor_m, 2)} m</td>
              <td className="px-3 py-2 tabular-nums">{quantity(row.tokens)}</td>
              <td className="px-3 py-2 tabular-nums">{quantity(row.cost_usd, 2)}</td>
              <td className="max-w-[240px] truncate px-3 py-2 text-secondary" title={String(row.outcome ?? "")}>{quantity(row.outcome)}</td>
              <td className="px-3 py-2 text-right">
                <div className="flex justify-end gap-2">
                  <button
                    type="button"
                    onClick={() => onOpen(`${row.instance_id} · score.json`, `${row.trial}/score.json`)}
                    className="inline-flex items-center gap-1 text-[12px] font-medium text-secondary hover:text-primary hover:underline cursor-pointer"
                  >
                    <FileText size={12} /> score
                  </button>
                  <button
                    type="button"
                    onClick={() => onOpen(`${row.instance_id} · manifest.json`, `${row.trial}/manifest.json`)}
                    className="inline-flex items-center gap-1 text-[12px] font-medium text-secondary hover:text-primary hover:underline cursor-pointer"
                  >
                    <FileText size={12} /> manifest
                  </button>
                </div>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function BenchmarksView({ token, studioStatus, events }: Props) {
  const toast = useToast();
  const [overview, setOverview] = useState<BenchOverview | null>(null);
  const [loading, setLoading] = useState(true);
  const [tab, setTab] = useState<BenchTab>("run");
  const [suiteId, setSuiteId] = useState("");
  const [family, setFamily] = useState("");
  const [limit, setLimit] = useState("");
  const [starting, setStarting] = useState(false);
  const [selectedRun, setSelectedRun] = useState("");
  const [detail, setDetail] = useState<BenchRunDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [artifact, setArtifact] = useState<{ title: string; text: string } | null>(null);
  const [compareLoading, setCompareLoading] = useState(false);
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [crossRuns, setCrossRuns] = useState<BenchRunComparison | null>(null);
  const [crossLoading, setCrossLoading] = useState(false);

  const refresh = useCallback(
    async (quiet = false) => {
      try {
        const next = await horusApi.getBenchOverview(token);
        setOverview(next);
      } catch (error) {
        if (!quiet) toast.error("Benchmark status failed", describeError(error));
      } finally {
        if (!quiet) setLoading(false);
      }
    },
    [token, toast],
  );

  useEffect(() => {
    void refresh();
  }, [refresh]);

  // The server emits bench_status and bench_progress on the same SSE stream as missions.
  const lastBenchEvent = useMemo(() => {
    for (let i = events.length - 1; i >= 0; i -= 1) {
      if (String(events[i].kind).startsWith("bench_")) return events[i];
    }
    return null;
  }, [events]);
  useEffect(() => {
    if (lastBenchEvent) void refresh(true);
  }, [lastBenchEvent, refresh]);

  const job = overview?.job ?? null;
  const jobActive = job?.status === "running" || job?.status === "stopping";
  useEffect(() => {
    if (!jobActive) return;
    const timer = window.setInterval(() => void refresh(true), 2000);
    return () => window.clearInterval(timer);
  }, [jobActive, refresh]);

  const suites = overview?.suites ?? [];
  const runs = overview?.runs ?? [];
  const suite = suites.find((item) => item.id === suiteId) ?? suites[0] ?? null;

  useEffect(() => {
    if (!suiteId && suites.length) setSuiteId(suites[0].id);
  }, [suiteId, suites]);
  useEffect(() => {
    setFamily("");
  }, [suiteId]);
  useEffect(() => {
    if (!selectedRun && runs.length) setSelectedRun(runs[0].id);
  }, [runs, selectedRun]);
  useEffect(() => {
    if (!compareIds.length && selectedRun) setCompareIds([selectedRun]);
  }, [selectedRun, compareIds.length]);

  const loadDetail = useCallback(
    async (runId: string) => {
      if (!runId) return;
      setDetailLoading(true);
      try {
        setDetail(await horusApi.getBenchRun(token, runId));
      } catch (error) {
        setDetail(null);
        toast.error("Could not load scorecard", describeError(error));
      } finally {
        setDetailLoading(false);
      }
    },
    [token, toast],
  );

  useEffect(() => {
    if ((tab === "results" || tab === "compare") && selectedRun) void loadDetail(selectedRun);
  }, [tab, selectedRun, loadDetail]);

  const sessionConflict = Boolean(studioStatus && studioStatus.lifecycle !== "idle");
  const canStart = Boolean(suite && !suite.error && !jobActive && !sessionConflict && !starting);

  const start = async () => {
    if (!suite) return;
    setStarting(true);
    try {
      const parsedLimit = limit.trim() ? Number(limit) : undefined;
      if (parsedLimit != null && (!Number.isInteger(parsedLimit) || parsedLimit <= 0)) {
        toast.error("Invalid limit", "Limit must be a positive whole number.");
        return;
      }
      const result = await horusApi.startBench(token, {
        suite: suite.id,
        ...(family ? { family } : {}),
        ...(parsedLimit != null ? { limit: parsedLimit } : {}),
      });
      toast.success("Benchmark started", `${suite.id} · ${result.id}`);
      await refresh(true);
    } catch (error) {
      toast.error("Could not start benchmark", describeError(error));
    } finally {
      setStarting(false);
    }
  };

  const stop = async () => {
    try {
      await horusApi.stopBench(token);
      toast.info("Benchmark stopped");
      await refresh(true);
    } catch (error) {
      toast.error("Could not stop benchmark", describeError(error));
    }
  };

  const openArtifact = async (title: string, path: string) => {
    if (!selectedRun) return;
    try {
      setArtifact({ title, text: await horusApi.getBenchArtifactText(token, selectedRun, path) });
    } catch (error) {
      toast.error("Could not open artifact", describeError(error));
    }
  };

  const toggleCompareId = (id: string) => {
    setCompareIds((current) => {
      if (current.includes(id)) return current.filter((item) => item !== id);
      return current.length >= 4 ? current : [...current, id];
    });
  };

  const compareSelected = async () => {
    if (!compareIds.length) return;
    setCrossLoading(true);
    try {
      setCrossRuns(await horusApi.compareBenchRuns(token, compareIds));
    } catch (error) {
      toast.error("Could not compare runs", describeError(error));
    } finally {
      setCrossLoading(false);
    }
  };

  const openCompare = async () => {
    if (!selectedRun) return;
    setCompareLoading(true);
    try {
      const url = await horusApi.getBenchCompareBlobUrl(token, selectedRun);
      window.open(url, "_blank", "noopener,noreferrer");
    } catch (error) {
      toast.error("Could not build comparison", describeError(error));
    } finally {
      setCompareLoading(false);
    }
  };

  const scorecard: BenchScorecard | null = detail?.scorecard ?? null;

  return (
    <div className="mx-auto flex w-full max-w-6xl flex-col gap-8 px-5 py-7 sm:px-6 sm:py-8">
      <PageHeader
        title="Benchmarks"
        description="Run reproducible HORUS-Bench suites and inspect their scorecards. Scores come from Test world truth, not from the AI's report alone."
        action={
          <div className="flex flex-wrap items-center gap-2">
            {overview && <StatusBadge tone={overview.available ? "ok" : "warn"}>{overview.available ? "harness found" : "no harness"}</StatusBadge>}
            <Button size="sm" onClick={() => void refresh()} loading={loading}>
              {!loading && <RefreshCw size={13} />} Refresh
            </Button>
            {overview && (
              <a
                href={overview.protocol_url}
                target="_blank"
                rel="noreferrer"
                className="inline-flex h-9 items-center gap-1.5 rounded-[8px] border border-border bg-raised px-3.5 text-[13.5px] font-medium text-secondary hover:border-border-strong hover:text-primary"
              >
                <ExternalLink size={13} /> Protocol
              </a>
            )}
          </div>
        }
      />

      <div className="flex gap-1 border-b border-border pb-0">
        {([
          ["run", "Run"],
          ["results", "Results"],
          ["compare", "Compare"],
        ] as Array<[BenchTab, string]>).map(([id, label]) => (
          <button
            key={id}
            type="button"
            onClick={() => setTab(id)}
            className={`-mb-px border-b-2 px-3.5 py-2 text-[13.5px] font-medium transition-colors cursor-pointer ${
              tab === id ? "border-accent text-primary" : "border-transparent text-secondary hover:text-primary"
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {!overview?.available && !loading && (
        <Section title="No benchmark harness in this installation" description="HORUS-Bench suites live in a source checkout under bench/suites.">
          <p className="text-[13.5px] text-secondary">
            Install from the repository (or run Studio from one) to use the bench. The protocol is linked above.
          </p>
        </Section>
      )}

      {tab === "run" && overview?.available && (
        <>
          <Section
            title="Run a suite"
            description="Starts the existing horus-bench CLI headlessly on this machine. Heavy Gazebo and GTA suites belong on Koko; run those there and refresh Results."
          >
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <Field label="Suite">
                <Select value={suite?.id ?? ""} onChange={(event) => setSuiteId(event.target.value)}>
                  {suites.map((item) => (
                    <option key={item.id} value={item.id} disabled={Boolean(item.error)}>
                      {item.id}{item.tier ? ` · ${item.tier}` : ""}{item.error ? " (invalid)" : ""}
                    </option>
                  ))}
                </Select>
              </Field>
              <Field label="Family" hint="optional">
                <Select value={family} onChange={(event) => setFamily(event.target.value)} disabled={!suite}>
                  <option value="">All families</option>
                  {(suite?.families ?? []).map((item) => <option key={item} value={item}>{item}</option>)}
                </Select>
              </Field>
              <Field label="Limit" hint="optional">
                <Input
                  inputMode="numeric"
                  placeholder="all instances"
                  value={limit}
                  onChange={(event) => setLimit(event.target.value)}
                />
              </Field>
              <div className="flex items-end gap-2">
                {jobActive ? (
                  <Button variant="danger" onClick={() => void stop()} loading={job?.status === "stopping"}>
                    {job?.status !== "stopping" && <Square size={13} />} Stop run
                  </Button>
                ) : (
                  <Button variant="primary" onClick={() => void start()} loading={starting} disabled={!canStart}>
                    {!starting && <Play size={13} />} Run benchmark
                  </Button>
                )}
              </div>
            </div>

            {suite && (
              <div className="mt-4 flex flex-wrap items-center gap-2 text-[12.5px] text-muted">
                <StatusBadge tone={sessionConflict ? "warn" : "neutral"}>
                  {suite.backend} · {suite.tier ?? "suite"} · {suite.instances} instances
                </StatusBadge>
                {suite.planned_trials != null && <span>≈{suite.planned_trials} trials</span>}
                {suite.arms.length > 1 && <span>arms: {suite.arms.join(", ")}</span>}
                {sessionConflict && <span className="text-warning">Stop the active world session before starting a benchmark.</span>}
              </div>
            )}

            {job && (
              <div className="mt-5 rounded-[10px] border border-border bg-surface p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <StatusBadge tone={jobTone(job)}>{job.status}</StatusBadge>
                    <span className="font-mono text-[12.5px] text-primary">{job.id}</span>
                  </div>
                  <span className="text-[12.5px] text-muted">
                    {job.completed}{job.planned != null ? ` / ${job.planned}` : ""} trials · started {when(job.started_at)}
                  </span>
                </div>
                {job.planned != null && job.planned > 0 && (
                  <div className="mt-3 h-2 overflow-hidden rounded-full bg-hover">
                    <div
                      className="h-full rounded-full bg-accent transition-[width] duration-300"
                      style={{ width: `${Math.min(100, Math.round((job.completed / job.planned) * 100))}%` }}
                    />
                  </div>
                )}
                {job.error && <p className="mt-3 text-[13px] text-danger">{job.error}</p>}
                {job.spectator?.url && (
                  <div className="mt-4">
                    <div className="mb-1.5 flex items-center justify-between text-[12px] text-muted">
                      <span>Live 3D world · {job.spectator.scene ?? "built-in scene"}</span>
                      {job.spectator.trial && <span className="font-mono">{job.spectator.trial}</span>}
                    </div>
                    <div className="h-[300px] overflow-hidden rounded-[10px] border border-border bg-canvas">
                      <VisualStage
                        key={job.spectator.trial ?? job.spectator.url}
                        token={token}
                        mode="3d"
                        studioStatus={studioStatus}
                        frame={null}
                        events={[]}
                        controlsDisabled
                        onManualMove={() => {}}
                        streamUrlOverride={horusApi.getBenchSpectatorStreamUrl(25)}
                        emptyLabel="Waiting for the built-in 3D spectator stream…"
                      />
                    </div>
                  </div>
                )}
                {job.spectator_error && (
                  <p className="mt-3 text-[12.5px] text-warning">Spectator stream: {job.spectator_error}</p>
                )}
                {job.log_tail.length > 0 && (
                  <pre className="mt-3 max-h-44 overflow-auto rounded-[8px] border border-border bg-canvas p-3 font-mono text-[11.5px] leading-relaxed text-secondary">
                    {job.log_tail.join("\n")}
                  </pre>
                )}
              </div>
            )}
          </Section>

          <Section title="Recent runs" description="Every scored run under the benchmark root, newest first.">
            {runs.length === 0 ? (
              <p className="text-[13.5px] text-muted">No runs yet. Start a suite above, or copy a Koko run into the benchmark root.</p>
            ) : (
              <div className="divide-y divide-border overflow-hidden rounded-[10px] border border-border bg-surface">
                {runs.map((run) => (
                  <div key={run.id} className="flex flex-wrap items-center justify-between gap-3 px-4 py-3">
                    <button
                      type="button"
                      onClick={() => {
                        setSelectedRun(run.id);
                        setTab("results");
                      }}
                      className="min-w-0 text-left cursor-pointer group"
                    >
                      <div className="truncate font-mono text-[13px] font-medium text-primary group-hover:underline">{run.id}</div>
                      <div className="mt-0.5 text-[12.5px] text-muted">
                        {run.suite ?? "unknown suite"} · {run.trials} scored
                        {run.valid != null && ` · ${run.valid} valid`}
                        {" · "}{when(run.modified_utc)}
                      </div>
                    </button>
                    <div className="flex items-center gap-2">
                      <Button size="sm" onClick={() => { setSelectedRun(run.id); setTab("results"); }}>
                        <Trophy size={12} /> Results
                      </Button>
                      <Button
                        size="sm"
                        variant="ghost"
                        onClick={() => { setSelectedRun(run.id); setTab("compare"); }}
                      >
                        Compare
                      </Button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </Section>
        </>
      )}

      {(tab === "results" || tab === "compare") && (
        <Section
          title={tab === "results" ? "Scorecard" : "Compare cells"}
          description={
            tab === "results"
              ? "Per cell, family and trial. A trial row links to its own evidence bundle."
              : "Matched comparisons from the campaign file (McNemar with Holm correction)."
          }
          action={
            runs.length > 0 ? (
              <Select
                className="w-[280px]"
                value={selectedRun}
                onChange={(event) => setSelectedRun(event.target.value)}
              >
                {runs.map((run) => <option key={run.id} value={run.id}>{run.id}</option>)}
              </Select>
            ) : undefined
          }
        >
          {!selectedRun && <p className="text-[13.5px] text-muted">No scored run selected.</p>}
          {detailLoading && <p className="text-[13.5px] text-muted">Loading…</p>}

          {tab === "compare" && selectedRun && !detailLoading && (
            <div className="flex flex-col gap-4">
              <div className="flex flex-col gap-2">
                <h3 className="text-[13.5px] font-semibold text-primary">Past runs, side by side</h3>
                <p className="text-[13px] text-muted">Tick up to four runs; the table uses the same summary fields as a scorecard.</p>
                <div className="flex flex-wrap gap-2">
                  {runs.map((run) => {
                    const checked = compareIds.includes(run.id);
                    const disabled = !checked && compareIds.length >= 4;
                    return (
                      <label
                        key={run.id}
                        className={`inline-flex max-w-full items-center gap-2 rounded-[8px] border px-2.5 py-1.5 text-[12.5px] ${
                          checked ? "border-accent bg-raised text-primary" : "border-border bg-surface text-secondary"
                        } ${disabled ? "opacity-50" : "cursor-pointer"}`}
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          disabled={disabled}
                          onChange={() => toggleCompareId(run.id)}
                        />
                        <span className="truncate font-mono">{run.id}</span>
                      </label>
                    );
                  })}
                </div>
                <div>
                  <Button size="sm" onClick={() => void compareSelected()} loading={crossLoading} disabled={!compareIds.length}>
                    Compare selected
                  </Button>
                </div>
                {crossRuns && (
                  <SummaryTable
                    title="Selected runs"
                    groups={Object.fromEntries(
                      crossRuns.runs
                        .filter((run) => run.summary != null)
                        .map((run) => [run.id, run.summary as BenchSummary]),
                    )}
                  />
                )}
              </div>

              <div className="border-t border-border pt-4">
                <h3 className="text-[13.5px] font-semibold text-primary">Campaign cell pairs</h3>
                <p className="mt-1 text-[13.5px] text-secondary">
                  The comparison reads the campaign cell pairs. A suite run without a campaign has one cell and no pairs;
                  use Results for its scorecard.
                </p>
                <div className="mt-3 flex flex-wrap gap-2">
                  <Button onClick={() => void openCompare()} loading={compareLoading}>
                    <ExternalLink size={13} /> Open comparison report
                  </Button>
                  {detail?.has_report && (
                    <Button
                      variant="ghost"
                      onClick={() => {
                        void horusApi
                          .getBenchArtifactBlobUrl(token, selectedRun, "report.html")
                          .then((url) => window.open(url, "_blank", "noopener,noreferrer"))
                          .catch((error) => toast.error("Could not open report", describeError(error)));
                      }}
                    >
                      Open report.html
                    </Button>
                  )}
                </div>
              </div>
            </div>
          )}

          {tab === "results" && scorecard && !detailLoading && (
            <div className="flex flex-col gap-6">
              <SummaryTable title="By cell" groups={scorecard.cells} />
              <SummaryTable title="By cell and family" groups={scorecard.families} />
              <div className="flex flex-col gap-2">
                <div className="flex items-center justify-between gap-2">
                  <h3 className="text-[13.5px] font-semibold text-primary">Trials</h3>
                  {detail?.markdown && (
                    <Button size="sm" variant="ghost" onClick={() => setArtifact({ title: `${scorecard.suite ?? selectedRun} · scorecard.md`, text: detail.markdown ?? "" })}>
                      <FileText size={12} /> Markdown
                    </Button>
                  )}
                </div>
                <TrialTable rows={scorecard.trial_rows} onOpen={(title, path) => void openArtifact(title, path)} />
              </div>
            </div>
          )}

          {tab === "results" && !scorecard && !detailLoading && selectedRun && (
            <p className="text-[13.5px] text-muted">
              No scorecard for this run yet. A run needs at least one scored trial; finish it or run{" "}
              <code className="font-mono text-primary">horus-bench score</code> on the trial folders.
            </p>
          )}

          {artifact && (
            <div className="mt-6 rounded-[10px] border border-border bg-surface">
              <div className="flex items-center justify-between gap-3 border-b border-border px-4 py-2.5">
                <span className="truncate font-mono text-[12.5px] text-primary">{artifact.title}</span>
                <Button size="sm" variant="ghost" onClick={() => setArtifact(null)}>Close</Button>
              </div>
              <pre className="max-h-[420px] overflow-auto p-4 font-mono text-[11.5px] leading-relaxed text-secondary">
                {artifact.text}
              </pre>
            </div>
          )}
        </Section>
      )}
    </div>
  );
}
