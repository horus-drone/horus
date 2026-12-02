import { Check, ChevronDown, ChevronRight, Crosshair, Eye, EyeOff, Plus, RotateCcw, X } from "lucide-react";
import { useEffect, useState, type FormEvent } from "react";
import { horusApi } from "../api";
import type { OracleClass, OracleEntityState, OracleRayTraceStatus, OracleRayTraceUpdate } from "../types";

interface Props {
  token: string;
  running: boolean;
}

const CLASS_OPTIONS: Array<{ id: OracleClass; label: string }> = [
  { id: "person", label: "People" },
  { id: "vehicle", label: "Vehicles" },
  { id: "animal", label: "Animals" },
  { id: "object", label: "Objects" },
];

const DEFAULT_COLORS: Record<OracleEntityState, string> = {
  seen: "#28dc50",
  unseen: "#9aa0a6",
  cached: "#ffbf00",
  lost: "#ff3b30",
};

const STATE_LEGEND: Array<{ id: OracleEntityState; label: string; hint: string }> = [
  { id: "seen", label: "Seen", hint: "Ray reaches it now" },
  { id: "unseen", label: "Unseen", hint: "Never seen yet" },
  { id: "cached", label: "Cached", hint: "Seen before, not in view now" },
  { id: "lost", label: "Lost", hint: "Picked or tracked, view broke" },
];

export function OracleRayTraceCard({ token, running }: Props) {
  const [status, setStatus] = useState<OracleRayTraceStatus | null>(null);
  const [open, setOpen] = useState(true);
  const [busy, setBusy] = useState(false);
  const [manualId, setManualId] = useState("");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!token || !running) {
      setStatus(null);
      return;
    }
    let active = true;
    const poll = () => {
      horusApi
        .getOracleStatus(token)
        .then((res) => {
          if (active) setStatus(res);
        })
        .catch(() => {});
    };
    poll();
    const timer = window.setInterval(poll, 1500);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [token, running]);

  if (!running || !status?.available) return null;

  const classes = status.classes ?? ["person", "vehicle", "animal", "object"];
  const hidden = status.hidden ?? true;
  const picked = status.picked ?? [];
  const entities = status.entities ?? [];
  const colors = status.colors ?? DEFAULT_COLORS;

  const sendUpdate = async (patch: OracleRayTraceUpdate) => {
    setBusy(true);
    setError(null);
    try {
      const next = await horusApi.updateOracle(token, patch);
      setStatus(next);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const toggleClass = (cls: OracleClass) => {
    const next = classes.includes(cls) ? classes.filter((c) => c !== cls) : [...classes, cls];
    void sendUpdate({ classes: next });
  };

  const toggleEntity = (id: number) => {
    const next = picked.includes(id) ? picked.filter((x) => x !== id) : [...picked, id];
    void sendUpdate({ picked: next });
  };

  const addManualId = (e: FormEvent) => {
    e.preventDefault();
    const trimmed = manualId.trim();
    if (!trimmed) return;
    const parsed = Number.parseInt(trimmed, 10);
    if (!Number.isFinite(parsed) || String(parsed) !== trimmed) {
      setError("Enter a whole entity ID number.");
      return;
    }
    setManualId("");
    if (picked.includes(parsed)) return;
    void sendUpdate({ picked: [...picked, parsed] });
  };

  return (
    <div className="shrink-0 border-b border-border bg-canvas/85">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center justify-between gap-2 px-4 py-2 text-left transition-colors hover:bg-hover/60 cursor-pointer"
      >
        <div className="flex min-w-0 items-center gap-2">
          {open ? <ChevronDown size={14} className="shrink-0 text-muted" /> : <ChevronRight size={14} className="shrink-0 text-muted" />}
          <Crosshair size={13} className="shrink-0 text-accent" />
          <span className="text-[12.5px] font-semibold text-primary">Ray tracing</span>
          <span
            className={`h-1.5 w-1.5 shrink-0 rounded-full ${
              status.receiving ? "bg-emerald-500" : "bg-amber-400"
            }`}
            title={status.receiving ? "Receiving GTA game truth" : "Waiting for GTA frames"}
          />
        </div>
        <div className="flex shrink-0 items-center gap-1.5 font-mono text-[11px] text-muted">
          <span>{classes.length} types</span>
          <span>·</span>
          <span>{picked.length} picked</span>
          <span>·</span>
          <span>{entities.length} live</span>
        </div>
      </button>

      {open && (
        <div className="flex flex-col gap-2.5 border-t border-border/70 px-4 py-2.5">
          {/* Entity types */}
          <div className="flex flex-col gap-1.5">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-medium uppercase tracking-wide text-muted">Entity types</span>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => void sendUpdate({ hidden: !hidden })}
                  title="Show boxes for entities blocked behind walls or terrain"
                  className={`inline-flex items-center gap-1 rounded-[6px] border px-2 py-0.5 text-[11px] transition-colors cursor-pointer ${
                    hidden
                      ? "border-border-strong bg-surface text-primary"
                      : "border-border bg-transparent text-muted hover:text-primary"
                  }`}
                >
                  {hidden ? <Eye size={11} /> : <EyeOff size={11} />}
                  <span>Hidden boxes {hidden ? "On" : "Off"}</span>
                </button>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => void sendUpdate({ forget: true })}
                  title="Reset seen history so out-of-view entities return to unseen"
                  className="inline-flex items-center gap-1 rounded-[6px] border border-border px-2 py-0.5 text-[11px] text-secondary transition-colors hover:border-border-strong hover:text-primary cursor-pointer"
                >
                  <RotateCcw size={11} />
                  <span>Reset seen</span>
                </button>
              </div>
            </div>

            <div className="flex flex-wrap gap-1.5">
              {CLASS_OPTIONS.map((opt) => {
                const selected = classes.includes(opt.id);
                return (
                  <button
                    key={opt.id}
                    type="button"
                    disabled={busy}
                    onClick={() => toggleClass(opt.id)}
                    aria-pressed={selected}
                    className={`inline-flex items-center gap-1 rounded-[7px] border px-2.5 py-1 text-[12px] font-medium transition-colors cursor-pointer ${
                      selected
                        ? "border-accent/60 bg-accent/15 text-primary"
                        : "border-border bg-surface/60 text-muted hover:text-primary"
                    }`}
                  >
                    {selected && <Check size={11} className="text-accent" />}
                    <span>{opt.label}</span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Box colour legend */}
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-secondary">
            {STATE_LEGEND.map((item) => (
              <span key={item.id} title={item.hint} className="inline-flex items-center gap-1.5">
                <span
                  className="inline-block h-2.5 w-2.5 rounded-[3px]"
                  style={{ backgroundColor: colors[item.id] ?? DEFAULT_COLORS[item.id] }}
                />
                <span>{item.label}</span>
              </span>
            ))}
          </div>

          {/* Pick specific entities */}
          <div className="flex flex-col gap-1.5">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-medium uppercase tracking-wide text-muted">
                Pick entities to ray trace
              </span>
              {picked.length > 0 && (
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => void sendUpdate({ picked: [] })}
                  className="inline-flex items-center gap-1 text-[11px] text-muted transition-colors hover:text-primary cursor-pointer"
                >
                  <X size={11} /> Clear picked ({picked.length})
                </button>
              )}
            </div>

            <form onSubmit={addManualId} className="flex items-center gap-1.5">
              <input
                type="text"
                inputMode="numeric"
                value={manualId}
                onChange={(e) => setManualId(e.target.value)}
                placeholder="Pick entity ID…"
                className="h-7 min-w-0 flex-1 rounded-[7px] border border-border bg-surface px-2.5 font-mono text-[12px] text-primary placeholder:text-muted focus:border-border-strong focus:outline-none"
              />
              <button
                type="submit"
                disabled={busy || !manualId.trim()}
                className="inline-flex h-7 items-center gap-1 rounded-[7px] border border-border bg-surface px-2.5 text-[11.5px] font-medium text-primary transition-colors hover:bg-hover disabled:opacity-40 cursor-pointer"
              >
                <Plus size={12} /> Add
              </button>
            </form>

            {entities.length === 0 ? (
              <div className="rounded-[7px] border border-dashed border-border px-2.5 py-2 text-[11.5px] text-muted">
                {status.receiving
                  ? "No entities in camera view right now."
                  : "Waiting for the first GTA frame…"}
              </div>
            ) : (
              <div className="max-h-36 overflow-y-auto rounded-[8px] border border-border bg-surface/60 divide-y divide-border/60">
                {entities.map((ent) => {
                  const swatch = colors[ent.state] ?? DEFAULT_COLORS[ent.state];
                  return (
                    <button
                      key={ent.id}
                      type="button"
                      disabled={busy}
                      onClick={() => toggleEntity(ent.id)}
                      className={`flex w-full items-center justify-between gap-2 px-2.5 py-1.5 text-left text-[12px] transition-colors hover:bg-hover/70 cursor-pointer ${
                        ent.picked ? "bg-accent/10" : ""
                      }`}
                    >
                      <div className="flex min-w-0 items-center gap-2">
                        <span
                          className={`flex h-3.5 w-3.5 shrink-0 items-center justify-center rounded-[4px] border ${
                            ent.picked
                              ? "border-accent bg-accent text-on-accent"
                              : "border-border-strong bg-canvas"
                          }`}
                        >
                          {ent.picked && <Check size={10} strokeWidth={2.5} />}
                        </span>
                        <span
                          className="h-2.5 w-2.5 shrink-0 rounded-full"
                          style={{ backgroundColor: swatch }}
                          title={ent.state}
                        />
                        <span className="truncate font-medium text-primary">
                          {ent.class ?? "entity"}
                        </span>
                        <span className="font-mono text-[11px] text-muted">#{ent.id}</span>
                        {ent.tracked && (
                          <span className="rounded bg-accent/15 px-1.5 py-0.5 text-[10px] font-medium text-accent">
                            locked
                          </span>
                        )}
                      </div>
                      <div className="flex shrink-0 items-center gap-2 font-mono text-[11px]">
                        <span className="text-muted">
                          {ent.distance_m !== null ? `${ent.distance_m.toFixed(1)}m` : "out"}
                        </span>
                        <span
                          className="rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase"
                          style={{ color: swatch, backgroundColor: `${swatch}20` }}
                        >
                          {ent.state}
                        </span>
                      </div>
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          {error && <div className="text-[11.5px] text-danger">{error}</div>}
        </div>
      )}
    </div>
  );
}
