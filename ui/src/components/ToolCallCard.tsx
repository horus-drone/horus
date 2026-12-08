import {
  AlertTriangle,
  Camera,
  Check,
  Crosshair,
  Eye,
  Home,
  Loader2,
  Map as MapIcon,
  MapPin,
  Move,
  PlaneLanding,
  PlaneTakeoff,
  Radar,
  RotateCw,
  Route,
  Ruler,
  ScanEye,
  Pause,
  Search,
  Users,
  Video,
  Wrench,
  ZoomIn,
  type LucideIcon,
} from "lucide-react";
import { useEffect, useState } from "react";
import { horusApi } from "../api";
import {
  describeToolCall,
  formatArgs,
  parseResultFacts,
  type AiViewRef,
  type ToolCall,
  type ToolIconKey,
} from "../lib/toolViz";
import { MediaLightbox, type MediaLightboxItem } from "./common/MediaLightbox";

export const TOOL_ICONS: Record<ToolIconKey, LucideIcon> = {
  camera: Camera,
  zoom: ZoomIn,
  measure: Ruler,
  lock: Crosshair,
  target: Crosshair,
  scan: Radar,
  look: Video,
  rotate: RotateCw,
  takeoff: PlaneTakeoff,
  move: Move,
  land: PlaneLanding,
  hold: Pause,
  home: Home,
  map: MapIcon,
  route: Route,
  mark: MapPin,
  state: Radar,
  eye: Eye,
  search: Search,
  users: Users,
  wrench: Wrench,
};

const CATEGORY_ACCENTS: Record<string, string> = {
  camera: "bg-sky-500/15 text-sky-600 dark:text-sky-300",
  vision: "bg-violet-500/15 text-violet-600 dark:text-violet-300",
  flight: "bg-emerald-500/15 text-emerald-600 dark:text-emerald-300",
  read: "bg-slate-500/15 text-slate-600 dark:text-slate-300",
  system: "bg-amber-500/15 text-amber-600 dark:text-amber-300",
};

function shortTime(iso?: string): string {
  if (!iso) return "";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? "" : d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

// Session-long picture cache: chat cards remount as the stream grows, and the
// board only keeps the newest pictures, so a fetched URL is never revoked on
// unmount; the oldest entries are dropped (and revoked) past the cap.
const aiViewUrlCache = new Map<string, string>();
const aiViewUrlPending = new Map<string, Promise<string>>();
const AI_VIEW_URL_CACHE_MAX = 80;

export function loadAiViewUrl(token: string, viewId: string): Promise<string> {
  const cached = aiViewUrlCache.get(viewId);
  if (cached) return Promise.resolve(cached);
  const pending = aiViewUrlPending.get(viewId);
  if (pending) return pending;
  const promise = horusApi.getAiViewBlobUrl(token, viewId).then((url) => {
    aiViewUrlPending.delete(viewId);
    aiViewUrlCache.set(viewId, url);
    while (aiViewUrlCache.size > AI_VIEW_URL_CACHE_MAX) {
      const oldest = aiViewUrlCache.keys().next().value as string;
      URL.revokeObjectURL(aiViewUrlCache.get(oldest) ?? "");
      aiViewUrlCache.delete(oldest);
    }
    return url;
  });
  promise.catch(() => aiViewUrlPending.delete(viewId));
  aiViewUrlPending.set(viewId, promise);
  return promise;
}

export function useAiViewUrl(token: string, viewId: string | undefined): { url: string; failed: boolean } {
  const [url, setUrl] = useState("");
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    if (!token || !viewId) return;
    let active = true;
    loadAiViewUrl(token, viewId)
      .then((u) => {
        if (active) setUrl(u);
      })
      .catch(() => {
        if (active) setFailed(true);
      });
    return () => {
      active = false;
    };
  }, [token, viewId]);
  return { url, failed };
}

// The picture exactly as the tool returned it to the model: nothing is drawn
// on it here. Aim overlays live only on the camera stage effect.
function AiViewImage({
  url,
  failed,
  view,
  caption,
  onOpen,
}: {
  url: string;
  failed: boolean;
  view: AiViewRef;
  caption: string;
  onOpen: () => void;
}) {

  return (
    <figure className="min-w-0">
      <div className="relative overflow-hidden rounded-[8px] border border-border bg-canvas">
        {url ? (
          <button
            type="button"
            onClick={onOpen}
            title="Click to enlarge"
            className="block w-full cursor-zoom-in"
          >
            <img src={url} alt={`Camera frame from ${view.tool}`} className="block w-full" />
          </button>
        ) : (
          <div className="flex aspect-video w-full items-center justify-center gap-2 text-[12px] text-muted">
            {failed ? (
              <>
                <AlertTriangle size={14} /> Picture no longer kept
              </>
            ) : (
              <>
                <Loader2 size={14} className="animate-spin" /> Loading picture…
              </>
            )}
          </div>
        )}
      </div>
      <figcaption className="mt-1 font-mono text-[10.5px] text-muted">{caption}</figcaption>
    </figure>
  );
}

interface Props {
  token: string;
  call: ToolCall;
  className?: string;
  /** Open the mission-wide gallery at this picture (falls back to this card's pictures). */
  onOpenGallery?: (viewId: string) => void;
}

export function ToolCallCard({ token, call, className = "pl-0 pr-6", onOpenGallery }: Props) {
  const [open, setOpen] = useState(false);
  const [viewUrls, setViewUrls] = useState<Record<string, string>>({});
  const [failedViewIds, setFailedViewIds] = useState<Record<string, boolean>>({});
  const [lightboxIndex, setLightboxIndex] = useState<number | null>(null);
  const facts = parseResultFacts(call.resultSummary);
  const desc = describeToolCall(call.tool, call.args, facts);
  const Icon = TOOL_ICONS[desc.icon] ?? Wrench;
  const running = !call.done && call.resultSummary === undefined && call.views.length === 0;
  const argsLines = formatArgs(call.args);
  const resultText = (call.resultSummary || "").trim();
  const multiView = call.views.length > 1;
  const viewIdsKey = call.views.map((v) => v.viewId).join(",");

  useEffect(() => {
    if (!token || call.views.length === 0) return;
    let active = true;
    for (const view of call.views) {
      loadAiViewUrl(token, view.viewId)
        .then((url) => {
          if (active) setViewUrls((prev) => (prev[view.viewId] === url ? prev : { ...prev, [view.viewId]: url }));
        })
        .catch(() => {
          if (active) setFailedViewIds((prev) => ({ ...prev, [view.viewId]: true }));
        });
    }
    return () => {
      active = false;
    };
    // viewIdsKey stands in for the views list identity.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [token, viewIdsKey]);

  const captionFor = (view: AiViewRef): string =>
    [
      view.tool,
      view.frameId !== undefined ? `frame ${view.frameId}` : facts.frameId !== undefined ? `frame ${facts.frameId}` : undefined,
      view.bytes !== undefined ? `${(view.bytes / 1024).toFixed(0)} KB` : undefined,
      shortTime(view.time || call.time) || undefined,
    ]
      .filter(Boolean)
      .join(" · ");

  const loadedViews = call.views.filter((v) => viewUrls[v.viewId]);
  const lightboxItems: MediaLightboxItem[] = loadedViews.map((v) => ({
    url: viewUrls[v.viewId],
    label: captionFor(v),
  }));

  const openLightboxFor = (view: AiViewRef) => {
    const idx = loadedViews.findIndex((v) => v.viewId === view.viewId);
    if (idx >= 0) setLightboxIndex(idx);
  };

  return (
    <div className={className}>
      <div
        className={`overflow-hidden rounded-[12px] border bg-canvas ${
          call.isError ? "border-red-500/40" : running ? "border-accent/50" : "border-border"
        }`}
      >
        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          aria-expanded={open}
          className="flex w-full cursor-pointer items-center gap-2.5 px-3 py-2 text-left"
        >
          <span className={`flex h-7 w-7 shrink-0 items-center justify-center rounded-[8px] ${CATEGORY_ACCENTS[desc.category]}`}>
            {running ? <Loader2 size={15} className="animate-spin" /> : <Icon size={15} strokeWidth={1.9} />}
          </span>
          <span className="min-w-0 flex-1">
            <span className="flex flex-wrap items-baseline gap-x-1.5">
              <span className="text-[12.5px] font-semibold text-primary">{desc.verb}</span>
              {call.member && (
                <span className="text-[10.5px] font-medium uppercase tracking-wide text-crew">{call.member}</span>
              )}
              {call.latencyMs !== undefined && (
                <span className="font-mono text-[10.5px] text-muted">{Math.round(call.latencyMs)} ms</span>
              )}
              {shortTime(call.time) && <span className="font-mono text-[10.5px] text-muted">{shortTime(call.time)}</span>}
            </span>
            {desc.detail && <span className="block truncate font-mono text-[11px] text-muted">{desc.detail}</span>}
          </span>
          {call.isError ? (
            <AlertTriangle size={14} className="shrink-0 text-danger" />
          ) : running ? (
            <span className="h-2 w-2 shrink-0 animate-pulse rounded-full bg-accent" />
          ) : (
            <Check size={14} className="shrink-0 text-success" />
          )}
          <ScanEye size={13} className={`shrink-0 text-muted transition-transform ${open ? "rotate-90" : ""}`} />
        </button>

        {call.views.length > 0 && (
          <div className={`border-t border-border px-3 py-2.5 ${multiView ? "grid grid-cols-2 gap-2.5" : ""}`}>
            {call.views.map((view) => (
              <AiViewImage
                key={view.viewId}
                url={viewUrls[view.viewId] ?? ""}
                failed={Boolean(failedViewIds[view.viewId])}
                view={view}
                caption={captionFor(view)}
                onOpen={() => (onOpenGallery ? onOpenGallery(view.viewId) : openLightboxFor(view))}
              />
            ))}
          </div>
        )}
        <MediaLightbox
          items={lightboxItems}
          activeIndex={lightboxIndex}
          onIndexChange={setLightboxIndex}
          fallbackTitle={desc.verb}
        />

        {open && (
          <div className="border-t border-border px-3 py-2.5">
            {argsLines.length > 0 && (
              <div className="mb-2">
                <div className="mb-1 text-[10.5px] font-semibold uppercase tracking-wide text-muted">Arguments</div>
                <pre className="overflow-x-auto rounded-[6px] bg-surface p-2 font-mono text-[11px] leading-relaxed text-secondary">{argsLines.join("\n")}</pre>
              </div>
            )}
            {resultText ? (
              <div>
                <div className="mb-1 text-[10.5px] font-semibold uppercase tracking-wide text-muted">Result</div>
                <pre className="max-h-56 overflow-auto rounded-[6px] bg-surface p-2 font-mono text-[11px] leading-relaxed whitespace-pre-wrap break-words text-secondary">
                  {resultText}
                </pre>
              </div>
            ) : (
              running && <div className="text-[12px] text-muted">Running on the drone board…</div>
            )}
            {!argsLines.length && !resultText && !running && (
              <div className="font-mono text-[11px] text-muted">tool: {call.tool}</div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
