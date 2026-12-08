import type { TimelineEvent } from "../types";
// Explicit .ts here (not the usual extensionless style) so `node --test ui/tests/` can load this file.
import { crewMember, shortTool } from "../feed.ts";

// Pure tool-call visualisation logic shared by the mission chat cards and the
// camera stage effects. Everything here works off the TimelineEvent stream the
// UI already receives: tool_use / mcp_tool_start carry the arguments,
// tool_result / mcp_tool_result carry a short summary, and ai_view carries the
// id of a picture the tool returned to the model (fetched separately).

export type CoordSpace = "norm" | "0_1000" | "pixels";

export interface NormPoint {
  x: number;
  y: number;
}

export type NormBox = [number, number, number, number];

export interface ToolOverlay {
  points: Array<[number, number]>;
  bbox?: [number, number, number, number];
  coordSpace: CoordSpace;
  imageWidth?: number;
  imageHeight?: number;
}

export interface AiViewRef {
  viewId: string;
  tool: string;
  time?: string;
  bytes?: number;
  frameId?: number;
  mimeType?: string;
}

export interface ToolCall {
  /** Stable key: the first event id, so chat items keep their place. */
  key: number;
  firstEventId: number;
  eventIds: number[];
  tool: string;
  member: string;
  external: boolean;
  client?: string;
  args: Record<string, unknown>;
  resultSummary?: string;
  isError: boolean;
  done: boolean;
  latencyMs?: number;
  time?: string;
  toolUseId?: string;
  views: AiViewRef[];
}

export type ToolIconKey =
  | "camera"
  | "zoom"
  | "measure"
  | "lock"
  | "target"
  | "scan"
  | "look"
  | "rotate"
  | "takeoff"
  | "move"
  | "land"
  | "hold"
  | "home"
  | "map"
  | "route"
  | "mark"
  | "state"
  | "eye"
  | "search"
  | "users"
  | "wrench";

export type ToolCategory = "camera" | "vision" | "flight" | "read" | "system";

export interface ToolDescription {
  icon: ToolIconKey;
  category: ToolCategory;
  verb: string;
  detail: string;
}

export interface ResultFacts {
  status?: string;
  frameId?: number;
  trackId?: number;
  distanceM?: number;
  slantDistanceM?: number;
  horizontalDistanceM?: number;
  separationM?: number;
  width?: number;
  height?: number;
  actualZoom?: number;
  requestedZoom?: number;
  measuredPointNorm?: NormPoint;
  cropNorm?: NormBox;
  bboxNorm?: NormBox;
  returnedImageIsSeedFrame?: boolean;
  /** Per-point slant distances from a multi-point measure, by label (P1, P2, ...). */
  measurements?: Array<{ label: string; slantDistanceM: number }>;
  /** Bbox measure distance, when the result carries one. */
  bboxDistanceM?: number;
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function num(v: unknown): number | undefined {
  return typeof v === "number" && Number.isFinite(v) ? v : undefined;
}

function pair(v: unknown): [number, number] | undefined {
  if (!Array.isArray(v) || v.length < 2) return undefined;
  const a = num(v[0]);
  const b = num(v[1]);
  return a === undefined || b === undefined ? undefined : [a, b];
}

function quad(v: unknown): [number, number, number, number] | undefined {
  if (!Array.isArray(v) || v.length < 4) return undefined;
  const out = [num(v[0]), num(v[1]), num(v[2]), num(v[3])];
  return out.every((n) => n !== undefined)
    ? (out as [number, number, number, number])
    : undefined;
}

export function coordSpaceOf(args: Record<string, unknown>): CoordSpace {
  const cs = String(args.coord_space ?? args.coordSpace ?? "norm");
  return cs === "0_1000" || cs === "pixels" ? cs : "norm";
}

export function toNormPoint(
  raw: [number, number],
  space: CoordSpace,
  imageWidth?: number,
  imageHeight?: number,
): NormPoint | null {
  const [x, y] = raw;
  if (space === "0_1000") return { x: x / 1000, y: y / 1000 };
  if (space === "pixels") {
    if (!imageWidth || !imageHeight) return null;
    return { x: x / imageWidth, y: y / imageHeight };
  }
  return { x, y };
}

export function toNormBox(
  raw: [number, number, number, number],
  space: CoordSpace,
  imageWidth?: number,
  imageHeight?: number,
): NormBox | null {
  const a = toNormPoint([raw[0], raw[1]], space, imageWidth, imageHeight);
  const b = toNormPoint([raw[2], raw[3]], space, imageWidth, imageHeight);
  return a && b ? [a.x, a.y, b.x, b.y] : null;
}

/** The points/box a tool was aimed at, in the raw coordinates the model sent. */
export function parseOverlay(
  args: Record<string, unknown>,
  facts?: ResultFacts | null,
): ToolOverlay | null {
  const points: Array<[number, number]> = [];
  for (const key of ["point", "point_b", "target_point"]) {
    const p = pair(args[key]);
    if (p) points.push(p);
  }
  const multi = args.points;
  if (Array.isArray(multi)) {
    for (const item of multi) {
      const p = pair(item);
      if (p) points.push(p);
    }
  }
  const boxRaw = quad(args.bbox) ?? quad(args.box);
  if (points.length === 0 && !boxRaw) return null;
  return {
    points,
    bbox: boxRaw,
    coordSpace: coordSpaceOf(args),
    imageWidth: facts?.width,
    imageHeight: facts?.height,
  };
}

export function overlayPointsNorm(
  overlay: ToolOverlay,
  imageWidth?: number,
  imageHeight?: number,
): NormPoint[] {
  const w = imageWidth ?? overlay.imageWidth;
  const h = imageHeight ?? overlay.imageHeight;
  return overlay.points
    .map((p) => toNormPoint(p, overlay.coordSpace, w, h))
    .filter((p): p is NormPoint => p !== null);
}

export function overlayBoxNorm(
  overlay: ToolOverlay,
  imageWidth?: number,
  imageHeight?: number,
): NormBox | null {
  if (!overlay.bbox) return null;
  const w = imageWidth ?? overlay.imageWidth;
  const h = imageHeight ?? overlay.imageHeight;
  return toNormBox(overlay.bbox, overlay.coordSpace, w, h);
}

/** Where the inspected point sits inside a zoom_frame crop image. */
export function zoomCropPoint(facts: ResultFacts): NormPoint | null {
  const crop = facts.cropNorm;
  const m = facts.measuredPointNorm;
  if (!crop || !m) return null;
  const spanX = crop[2] - crop[0];
  const spanY = crop[3] - crop[1];
  if (!spanX || !spanY) return null;
  return { x: (m.x - crop[0]) / spanX, y: (m.y - crop[1]) / spanY };
}

const FACT_NUMBER_KEYS: Array<[keyof ResultFacts, string]> = [
  ["frameId", "frame_id"],
  ["trackId", "track_id"],
  ["distanceM", "distance_m"],
  ["slantDistanceM", "slant_distance_m"],
  ["horizontalDistanceM", "horizontal_distance_m"],
  ["separationM", "separation_m"],
  ["actualZoom", "actual_zoom"],
  ["requestedZoom", "requested_zoom"],
];

/**
 * Facts salvaged from a tool result summary. Summaries are truncated, so a
 * strict JSON parse often fails; regex extraction still finds the numbers.
 */
export function parseResultFacts(summary: unknown): ResultFacts {
  const facts: ResultFacts = {};
  if (typeof summary !== "string" || !summary.trim()) return facts;
  const text = summary;

  const statusMatch = text.match(/"status"\s*:\s*"([^"]+)"/);
  if (statusMatch) facts.status = statusMatch[1];

  for (const [field, key] of FACT_NUMBER_KEYS) {
    const m = text.match(new RegExp(`"${key}"\\s*:\\s*(-?\\d+(?:\\.\\d+)?)`));
    if (m) (facts as Record<string, unknown>)[field] = Number(m[1]);
  }
  if (facts.separationM === undefined) {
    const m = text.match(
      /"(?:separation_m|between_distance_m|distance_between_m|points_separation_m|distance_3d_m)"\s*:\s*(-?\d+(?:\.\d+)?)/,
    );
    if (m) facts.separationM = Number(m[1]);
  }
  // The span between two points is also named in the result message
  // ("span(A->B)=5.12m"); prefer it over any scalar distance field.
  const spanMatch = text.match(/\bspan\([^)]*\)\s*=\s*(\d+(?:\.\d+)?)m/);
  if (spanMatch) facts.separationM = Number(spanMatch[1]);

  const sizeMatch = text.match(/"image_size"\s*:\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]/);
  if (sizeMatch) {
    facts.width = Number(sizeMatch[1]);
    facts.height = Number(sizeMatch[2]);
  } else {
    const w = text.match(/"width"\s*:\s*(\d+)/);
    const h = text.match(/"height"\s*:\s*(\d+)/);
    if (w) facts.width = Number(w[1]);
    if (h) facts.height = Number(h[1]);
  }

  const pointMatch = text.match(
    /"measured_point_norm"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]/,
  );
  if (pointMatch) {
    facts.measuredPointNorm = { x: Number(pointMatch[1]), y: Number(pointMatch[2]) };
  }

  const cropMatch = text.match(
    /"crop_norm"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]/,
  );
  if (cropMatch) {
    facts.cropNorm = [Number(cropMatch[1]), Number(cropMatch[2]), Number(cropMatch[3]), Number(cropMatch[4])];
  }

  const seedMatch = text.match(/"returned_image_is_seed_frame"\s*:\s*(true|false)/);
  if (seedMatch) facts.returnedImageIsSeedFrame = seedMatch[1] === "true";

  const boxMatch = text.match(
    /"bbox_norm"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]/,
  );
  if (boxMatch) {
    facts.bboxNorm = [Number(boxMatch[1]), Number(boxMatch[2]), Number(boxMatch[3]), Number(boxMatch[4])];
  }

  // Per-point slant distances of a multi-point measure. Two spellings reach
  // the UI summary: the message parts ("P1=2.19m, P2=3.70m") and, in the
  // internal pilot's truncated JSON, measurements[] objects whose label
  // follows their slant distance. Merge both, message first.
  const byLabel = new Map<string, number>();
  for (const m of text.matchAll(/\b(P\d+|A|B)=(\d+(?:\.\d+)?)m\b/g)) {
    byLabel.set(m[1], Number(m[2]));
  }
  const labelRe = /"label":\s*"(P\d+|A|B)"/g;
  let labelMatch: RegExpExecArray | null;
  while ((labelMatch = labelRe.exec(text)) !== null) {
    if (byLabel.has(labelMatch[1])) continue;
    const window = text.slice(Math.max(0, labelMatch.index - 500), labelMatch.index);
    const objStart = window.lastIndexOf('"point_norm"');
    const segment = objStart >= 0 ? window.slice(objStart) : window;
    const slant = segment.match(/"slant_distance_m":\s*(null|-?\d+(?:\.\d+)?)/);
    if (slant && slant[1] !== "null") byLabel.set(labelMatch[1], Number(slant[1]));
  }
  if (byLabel.size > 0) {
    facts.measurements = [...byLabel.entries()]
      .map(([label, slantDistanceM]) => ({ label, slantDistanceM }))
      .sort((a, b) => a.label.localeCompare(b.label, undefined, { numeric: true }));
  }
  const bboxDistMatch = text.match(/\bbbox=(\d+(?:\.\d+)?)m\b/);
  if (bboxDistMatch) facts.bboxDistanceM = Number(bboxDistMatch[1]);

  return facts;
}

const fmt1 = (n: number) => (Number.isInteger(n) ? String(n) : n.toFixed(1));
const fmt2 = (n: number) => n.toFixed(2);

function pointDetail(args: Record<string, unknown>): string {
  const overlay = parseOverlay(args);
  if (!overlay) return "";
  const space = overlay.coordSpace;
  const fmtPoint = (p: [number, number]) =>
    space === "norm"
      ? `at ${Math.round(p[0] * 100)}%, ${Math.round(p[1] * 100)}%`
      : `at [${fmt1(p[0])}, ${fmt1(p[1])}]`;
  if (overlay.bbox) {
    const b = overlay.bbox;
    return space === "norm"
      ? `region ${Math.round(b[0] * 100)}%-${Math.round(b[2] * 100)}% x ${Math.round(b[1] * 100)}%-${Math.round(b[3] * 100)}%`
      : `region [${b.map(fmt1).join(", ")}]`;
  }
  if (overlay.points.length === 1) return fmtPoint(overlay.points[0]);
  if (overlay.points.length > 1) {
    return `${overlay.points.length} points (${fmtPoint(overlay.points[0])} to ${fmtPoint(overlay.points[1])})`;
  }
  return "";
}

function joinDetail(parts: Array<string | undefined>): string {
  return parts.filter((p): p is string => Boolean(p && p.trim())).join(" · ");
}

/** Human verb + detail + icon for one tool call, from its name and arguments. */
export function describeToolCall(
  toolRaw: string,
  args: Record<string, unknown> = {},
  facts?: ResultFacts | null,
): ToolDescription {
  const tool = shortTool(toolRaw);
  const desc = (icon: ToolIconKey, category: ToolCategory, verb: string, detail = ""): ToolDescription => ({
    icon,
    category,
    verb,
    detail,
  });

  switch (tool) {
    case "capture_snapshot":
      return desc("camera", "camera", "Took a screenshot", facts?.frameId ? `frame ${facts.frameId}` : "");
    case "get_frame":
      return desc("camera", "camera", "Grabbed a camera frame", facts?.frameId ? `frame ${facts.frameId}` : "");
    case "get_raw_frame":
      return desc("camera", "camera", "Grabbed a raw frame", facts?.frameId ? `frame ${facts.frameId}` : "");
    case "list_candidates":
      return desc("scan", "camera", "Scanned the view for objects", facts?.frameId ? `frame ${facts.frameId}` : "");
    case "get_depth_frame":
      return desc("scan", "camera", "Grabbed the depth view", "");
    case "zoom_frame": {
      const zoomRaw = num(args.zoom) ?? facts?.actualZoom ?? facts?.requestedZoom;
      const zoomText = zoomRaw ? `${fmt1(zoomRaw)}x` : "";
      const clamped = facts?.actualZoom !== undefined && facts?.requestedZoom !== undefined && facts.actualZoom < facts.requestedZoom;
      return desc(
        "zoom",
        "vision",
        "Zoomed in",
        joinDetail([zoomText, clamped ? `capped from ${fmt1(facts?.requestedZoom ?? 0)}x` : undefined, pointDetail(args)]),
      );
    }
    case "measure_distance": {
      if (facts?.measurements && facts.measurements.length > 1) {
        return desc(
          "measure",
          "vision",
          "Measured distance",
          joinDetail([`${facts.measurements.length} distances measured`, pointDetail(args)]),
        );
      }
      const dist = facts?.separationM ?? facts?.slantDistanceM ?? facts?.distanceM;
      return desc(
        "measure",
        "vision",
        "Measured distance",
        joinDetail([
          dist !== undefined ? `${fmt2(dist)} m` : undefined,
          facts?.horizontalDistanceM !== undefined ? `${fmt2(facts.horizontalDistanceM)} m on the ground` : undefined,
          pointDetail(args),
        ]),
      );
    }
    case "lock_target": {
      const locks = facts?.status === "success";
      const noLock = facts?.status === "no_lock";
      const description = typeof args.description === "string" ? args.description : "";
      return desc(
        "lock",
        "vision",
        noLock ? "Tried to lock, no clear target" : locks ? "Locked target" : "Locking target",
        joinDetail([
          description || undefined,
          facts?.trackId !== undefined ? `tracker #${facts.trackId}` : undefined,
          facts?.distanceM !== undefined ? `${fmt2(facts.distanceM)} m` : undefined,
          pointDetail(args),
        ]),
      );
    }
    case "locate_and_lock": {
      const description = typeof args.description === "string" ? args.description : "";
      return desc("search", "vision", "Searching for target", description || undefined);
    }
    case "approach_target":
      return desc(
        "target",
        "vision",
        "Flying to locked target",
        joinDetail([
          typeof args.description === "string" ? args.description : undefined,
          num(args.stop_distance_m) !== undefined ? `stop ${fmt1(num(args.stop_distance_m) as number)} m away` : undefined,
        ]),
      );
    case "follow_target":
      return desc("target", "vision", "Following target", typeof args.description === "string" ? args.description : "");
    case "orbit_target":
      return desc(
        "rotate",
        "vision",
        "Orbiting target",
        joinDetail([
          typeof args.description === "string" ? args.description : undefined,
          num(args.orbit_radius_m) !== undefined ? `radius ${fmt1(num(args.orbit_radius_m) as number)} m` : undefined,
          typeof args.direction === "string" ? args.direction : undefined,
        ]),
      );
    case "look_around": {
      const views = num(args.num_views);
      return desc("look", "camera", "Looking around", views ? `${fmt1(views)} views` : "");
    }
    case "yaw_and_scan":
      return desc("rotate", "camera", "Turning and scanning", num(args.delta_yaw_deg) !== undefined ? `${fmt1(num(args.delta_yaw_deg) as number)}° turn` : "");
    case "scan_candidates":
      return desc("scan", "vision", "Scanning candidates", "");
    case "point": {
      const description = typeof args.description === "string" ? args.description : "";
      return desc("lock", "vision", "Pointing at target", joinDetail([description || undefined, pointDetail(args)]));
    }
    case "set_vocabulary": {
      const terms = Array.isArray(args.terms) ? args.terms.filter((t) => typeof t === "string") : [];
      return desc("eye", "vision", "Watching for objects", terms.join(", ") || undefined);
    }
    case "set_mode":
      return desc("eye", "vision", "Set detection mode", typeof args.name === "string" ? args.name : "");
    case "clear_target_lock":
      return desc("lock", "vision", "Cleared target lock", "");
    case "take_off": {
      const alt = num(args.altitude_m);
      return desc("takeoff", "flight", "Taking off", alt !== undefined ? `to ${fmt1(alt)} m` : "");
    }
    case "goto": {
      const pose = isRecord(args.pose) ? args.pose : args;
      const n = num(pose.north_m);
      const e = num(pose.east_m);
      const u = num(pose.up_m) ?? num(pose.altitude_m);
      const where = [n, e, u].every((v) => v === undefined)
        ? ""
        : [n !== undefined ? `N ${fmt1(n)} m` : null, e !== undefined ? `E ${fmt1(e)} m` : null, u !== undefined ? `up ${fmt1(u)} m` : null]
            .filter(Boolean)
            .join(", ");
      return desc("move", "flight", "Flying to", where);
    }
    case "move": {
      const parts = [
        ["forward_m", "fwd"],
        ["right_m", "right"],
        ["up_m", "up"],
      ]
        .map(([key, label]) => {
          const v = num(args[key]);
          return v ? `${label} ${fmt1(v)} m` : null;
        })
        .filter(Boolean);
      return desc("move", "flight", "Moving", parts.join(", "));
    }
    case "turn": {
      const by = num(args.by_deg) ?? num(args.delta_yaw_deg);
      const heading = num(args.heading_deg);
      return desc(
        "rotate",
        "flight",
        "Turning",
        by !== undefined ? `${by > 0 ? "+" : ""}${fmt1(by)}°` : heading !== undefined ? `heading ${fmt1(heading)}°` : "",
      );
    }
    case "look": {
      const pitch = num(args.pitch_deg);
      const yaw = num(args.yaw_deg);
      const heading = num(args.heading_deg);
      return desc(
        "look",
        "camera",
        "Pointing camera",
        joinDetail([
          pitch !== undefined ? `pitch ${fmt1(pitch)}°` : undefined,
          yaw !== undefined ? `yaw ${fmt1(yaw)}°` : undefined,
          heading !== undefined ? `bearing ${fmt1(heading)}°` : undefined,
        ]),
      );
    }
    case "hover":
    case "stop_and_hover":
      return desc("hold", "flight", "Holding position", "");
    case "land":
      return desc("land", "flight", "Landing", "");
    case "rth":
      return desc("home", "flight", "Returning home", "");
    case "wait_for_task":
      return desc("state", "read", "Waiting for task", typeof args.task_id === "string" ? args.task_id : "");
    case "get_task_status":
      return desc("state", "read", "Checking task", typeof args.task_id === "string" ? args.task_id : "");
    case "cancel_task":
    case "cancel":
      return desc("hold", "flight", "Cancelling task", typeof args.task_id === "string" ? args.task_id : "");
    case "get_state":
    case "get_drone_state":
      return desc("state", "read", args.brief === true ? "Checking drone state (brief)" : "Checking drone state", "");
    case "get_map":
    case "get_live_map":
      return desc("map", "read", "Checking the map", "");
    case "get_map_index":
    case "get_map_tile":
    case "get_area_map":
      return desc("map", "read", "Reading map data", "");
    case "get_link_status":
      return desc("state", "read", "Checking link status", "");
    case "find_place":
      return desc("search", "read", "Finding a place", typeof args.query === "string" ? args.query : "");
    case "mark_place":
      return desc("mark", "read", "Marking a place", typeof args.name === "string" ? args.name : "");
    case "plan_route":
      return desc("route", "read", "Planning a route", "");
    case "watch_region":
      return desc("eye", "vision", "Watching a region", typeof args.name === "string" ? args.name : "");
    case "list_region_watches":
      return desc("eye", "read", "Listing region watches", "");
    case "remove_region_watch":
      return desc("eye", "read", "Removing a region watch", "");
    case "get_candidate_motion":
      return desc("state", "read", "Checking candidate motion", "");
    case "set_camera_owner":
      return desc("look", "camera", "Handing over the camera", typeof args.owner === "string" ? args.owner : "");
    case "set_environment_mode":
      return desc("eye", "system", "Setting environment mode", typeof args.mode === "string" ? args.mode : "");
    case "delegate":
      return desc("users", "system", "Delegating work", "");
    default:
      return desc("wrench", "system", tool ? tool.replace(/_/g, " ") : "Tool call", "");
  }
}

const PICTURE_TOOLS = new Set([
  "capture_snapshot",
  "get_frame",
  "get_raw_frame",
  "list_candidates",
  "get_depth_frame",
  "zoom_frame",
  "measure_distance",
  "lock_target",
  "locate_and_lock",
  "approach_target",
  "follow_target",
  "orbit_target",
  "look_around",
  "scan_candidates",
  "yaw_and_scan",
]);

export function isPictureTool(toolRaw: string): boolean {
  return PICTURE_TOOLS.has(shortTool(toolRaw));
}

/** Compact argument lines for the expandable detail area of a tool card. */
export function formatArgs(args: Record<string, unknown>): string[] {
  const lines: string[] = [];
  for (const [key, value] of Object.entries(args)) {
    if (value === undefined || value === null || value === "") continue;
    let rendered: string;
    if (Array.isArray(value)) {
      rendered = `[${value.map((v) => (Array.isArray(v) ? `[${v.join(", ")}]` : String(v))).join(", ")}]`;
    } else if (isRecord(value)) {
      rendered = Object.entries(value)
        .map(([k, v]) => `${k} ${typeof v === "number" ? fmt1(v) : String(v)}`)
        .join(", ");
    } else if (typeof value === "string") {
      rendered = value.length > 120 ? `${value.slice(0, 120)}...` : value;
    } else {
      rendered = String(value);
    }
    if (rendered.length > 160) rendered = `${rendered.slice(0, 160)}...`;
    lines.push(`${key}: ${rendered}`);
  }
  return lines;
}

function eventData(ev: TimelineEvent): Record<string, unknown> {
  return isRecord(ev.data) ? (ev.data as Record<string, unknown>) : {};
}

function toolNameOf(ev: TimelineEvent): string {
  if (ev.kind === "mcp_tool_start" || ev.kind === "mcp_tool_result") {
    return String(eventData(ev).tool || "");
  }
  return String(ev.tool || "");
}

function argsOf(ev: TimelineEvent): Record<string, unknown> {
  if (ev.kind === "mcp_tool_start") {
    const a = eventData(ev).args;
    return isRecord(a) ? a : {};
  }
  return isRecord(ev.args) ? ev.args : {};
}

function isStartKind(kind: string): boolean {
  return kind === "tool_use" || kind === "mcp_tool_start";
}

function isResultKind(kind: string): boolean {
  return kind === "tool_result" || kind === "mcp_tool_result";
}

export function isToolEventKind(kind: string): boolean {
  return isStartKind(kind) || isResultKind(kind) || kind === "ai_view";
}

/**
 * Pair start, result and picture events into tool calls. Pairing prefers the
 * tool_use_id both sides carry; results without one (several backends omit it)
 * attach to the newest still-open call, and a picture attaches to the newest
 * call for the same tool (or stands alone for external views).
 */
export function buildToolCalls(events: TimelineEvent[]): ToolCall[] {
  const calls: ToolCall[] = [];
  const byToolUseId = new Map<string, ToolCall>();

  const remember = (call: ToolCall) => {
    calls.push(call);
    if (call.toolUseId) byToolUseId.set(call.toolUseId, call);
  };

  const lastOpen = (toolShort?: string) => {
    for (let i = calls.length - 1; i >= 0; i--) {
      const c = calls[i];
      if (c.done && c.resultSummary !== undefined) continue;
      if (toolShort && shortTool(c.tool) !== toolShort) continue;
      return c;
    }
    return undefined;
  };

  const lastForTool = (toolShort: string, allowDone: boolean) => {
    for (let i = calls.length - 1; i >= 0; i--) {
      const c = calls[i];
      if (shortTool(c.tool) !== toolShort) continue;
      if (!allowDone && c.done && c.resultSummary !== undefined) continue;
      return c;
    }
    return undefined;
  };

  for (const ev of events) {
    if (!isToolEventKind(ev.kind)) continue;
    const external = ev.kind === "mcp_tool_start" || ev.kind === "mcp_tool_result";
    const data = eventData(ev);
    const toolUseId =
      typeof ev.tool_use_id === "string"
        ? ev.tool_use_id
        : typeof data.tool_use_id === "string"
          ? (data.tool_use_id as string)
          : undefined;

    if (isStartKind(ev.kind)) {
      const args = argsOf(ev);
      const call: ToolCall = {
        key: ev.id,
        firstEventId: ev.id,
        eventIds: [ev.id],
        tool: toolNameOf(ev) || shortTool(String(ev.tool || "")),
        member: external ? `External MCP (${String(data.client || "external-mcp")})` : crewMember(ev),
        external,
        client: external ? String(data.client || "external-mcp") : undefined,
        args,
        resultSummary: undefined,
        isError: false,
        done: false,
        time: ev.time,
        toolUseId,
        views: [],
      };
      remember(call);
      continue;
    }

    if (isResultKind(ev.kind)) {
      const toolShort = shortTool(toolNameOf(ev));
      let call = toolUseId ? byToolUseId.get(toolUseId) : undefined;
      if (!call && toolShort) call = lastOpen(toolShort);
      if (!call) call = lastOpen();
      if (!call) {
        call = {
          key: ev.id,
          firstEventId: ev.id,
          eventIds: [],
          tool: toolNameOf(ev) || "tool",
          member: external ? `External MCP (${String(data.client || "external-mcp")})` : crewMember(ev),
          external,
          client: external ? String(data.client || "external-mcp") : undefined,
          args: {},
          resultSummary: undefined,
          isError: false,
          done: false,
          time: ev.time,
          toolUseId,
          views: [],
        };
        remember(call);
      }
      call.eventIds.push(ev.id);
      call.done = true;
      call.resultSummary = external
        ? String(ev.summary || "")
        : typeof ev.summary === "string" && ev.summary
          ? ev.summary
          : typeof ev.text === "string"
            ? ev.text
            : "";
      call.isError = Boolean(external ? data.is_error : ev.is_error);
      if (external && typeof data.latency_ms === "number") call.latencyMs = data.latency_ms;
      continue;
    }

    // ai_view
    if (typeof ev.view_id !== "string" || !ev.view_id) continue;
    const toolShort = shortTool(String(ev.tool || ""));
    let call = toolUseId ? byToolUseId.get(toolUseId) : undefined;
    if (!call && toolShort) call = lastForTool(toolShort, true);
    const view: AiViewRef = {
      viewId: ev.view_id,
      tool: shortTool(String(ev.tool || "")) || "camera",
      time: typeof ev.time === "string" ? ev.time : undefined,
      bytes: typeof ev.bytes === "number" ? ev.bytes : undefined,
      frameId: typeof ev.frame_id === "number" ? ev.frame_id : undefined,
      mimeType: typeof ev.mime_type === "string" ? ev.mime_type : undefined,
    };
    if (!call) {
      call = {
        key: ev.id,
        firstEventId: ev.id,
        eventIds: [],
        tool: view.tool,
        member: crewMember(ev),
        external: false,
        args: {},
        resultSummary: undefined,
        isError: false,
        done: true,
        time: ev.time,
        views: [],
      };
      remember(call);
    }
    call.eventIds.push(ev.id);
    // The same frame can be recorded twice (the pilot backend's own copy and the
    // commander's mirror of an external call). Keep one picture per frame; panorama
    // tiles carry no frame id (or distinct ones), so they are never collapsed.
    const duplicate =
      view.frameId !== undefined &&
      call.views.some((v) => v.frameId === view.frameId && shortTool(v.tool) === shortTool(view.tool));
    if (!duplicate) call.views.push(view);
    call.done = true;
  }

  return calls;
}

export function formatViewTime(iso?: string): string {
  if (!iso) return "";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? "" : d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

/** Caption line for a returned picture: tool, frame, size and time. */
export function viewCaption(view: AiViewRef, fallbackTime?: string, fallbackFrameId?: number): string {
  return [
    view.tool,
    view.frameId !== undefined ? `frame ${view.frameId}` : fallbackFrameId !== undefined ? `frame ${fallbackFrameId}` : undefined,
    view.bytes !== undefined ? `${(view.bytes / 1024).toFixed(0)} KB` : undefined,
    formatViewTime(view.time || fallbackTime) || undefined,
  ]
    .filter(Boolean)
    .join(" · ");
}

export interface GalleryItem {
  url: string;
  label: string;
  viewId: string;
}

/**
 * Every loaded picture from the given calls, in mission order, for the gallery
 * viewer: clicking any chat picture browses all of them with its caption as title.
 */
export function buildMissionGallery(calls: ToolCall[], urls: Record<string, string>): GalleryItem[] {
  const items: GalleryItem[] = [];
  for (const call of calls) {
    const fallbackFrameId = parseResultFacts(call.resultSummary).frameId;
    for (const view of call.views) {
      const url = urls[view.viewId];
      if (!url) continue;
      items.push({ url, label: viewCaption(view, call.time, fallbackFrameId), viewId: view.viewId });
    }
  }
  return items;
}

// Camera stage effects -------------------------------------------------------

export type CameraEffectKind =
  | "shutter"
  | "zoom"
  | "measure"
  | "lock"
  | "scan"
  | "lookAround"
  | "target"
  | "flight"
  | "read";

export interface CameraEffectLabel {
  point: NormPoint;
  text: string;
}

export interface CameraEffect {
  /** Changes whenever a new effect should play. */
  key: string;
  kind: CameraEffectKind;
  tool: string;
  phase: "start" | "done";
  label: string;
  detail: string;
  icon: ToolIconKey;
  /** Aim points in live-view coordinates. */
  pointsNorm: NormPoint[];
  /** Aim point inside the returned picture itself (zoom crops). */
  viewPointsNorm: NormPoint[];
  boxNorm: NormBox | null;
  /** Short result badge, e.g. a measured distance for the midpoint label. */
  badge?: string;
  /** Per-point distance labels for independent-point measures (one pill per point). */
  pointLabels?: CameraEffectLabel[];
  /** Distance label for a bbox measure, shown at the box. */
  boxLabel?: string;
  /** Result tone for the chip's status dot: success, or a failed/no-lock attempt. */
  tone?: "ok" | "warn";
  /** The first picture the call returned, for picture-in-picture display. */
  viewId?: string;
  durationMs: number;
}

const EFFECT_DURATIONS: Record<CameraEffectKind, number> = {
  shutter: 1700,
  zoom: 3400,
  measure: 3400,
  lock: 2600,
  scan: 2400,
  lookAround: 2800,
  target: 2800,
  flight: 2600,
  read: 1600,
};

function effectKindFor(toolRaw: string): CameraEffectKind {
  const tool = shortTool(toolRaw);
  switch (tool) {
    case "capture_snapshot":
    case "get_frame":
    case "get_raw_frame":
    case "get_depth_frame":
      return "shutter";
    case "zoom_frame":
      return "zoom";
    case "measure_distance":
      return "measure";
    case "lock_target":
    case "point":
    case "clear_target_lock":
      return "lock";
    case "scan_candidates":
    case "list_candidates":
      return "scan";
    case "look_around":
    case "yaw_and_scan":
      return "lookAround";
    case "locate_and_lock":
    case "approach_target":
    case "follow_target":
    case "orbit_target":
      return "target";
    case "take_off":
    case "goto":
    case "move":
    case "turn":
    case "look":
    case "land":
    case "hold":
    case "rth":
    case "stop_and_hover":
    case "set_camera_owner":
      return "flight";
    default:
      return "read";
  }
}

/** The visual effect for the newest tool call, or null when nothing qualifies. */
export function latestCameraEffect(events: TimelineEvent[]): CameraEffect | null {
  const sliced = events.slice(-60);
  const calls = buildToolCalls(sliced);
  let callEffect: CameraEffect | null = null;
  let callEffectLastEventId = -1;
  for (let i = calls.length - 1; i >= 0; i--) {
    const call = calls[i];
    const tool = shortTool(call.tool);
    if (!tool) continue;
    const facts = parseResultFacts(call.resultSummary);
    const desc = describeToolCall(call.tool, call.args, facts);
    const kind = effectKindFor(call.tool);
    const hasResult = call.resultSummary !== undefined || call.views.length > 0;
    const phase: "start" | "done" = hasResult ? "done" : "start";
    const overlay = parseOverlay(call.args, facts);
    let pointsNorm: NormPoint[] = overlay ? overlayPointsNorm(overlay) : [];
    let viewPointsNorm: NormPoint[] = pointsNorm;
    let boxNorm = overlay ? overlayBoxNorm(overlay) : null;
    if (tool === "zoom_frame" && facts) {
      // pointsNorm stays in original-frame coordinates (the ring on the live
      // view); the crop point belongs to the returned zoomed picture. A bbox
      // zoom (the usual "zoom the lock box" confirmation) has no point: keep
      // the overlay box for the live view and anchor on the measured centre,
      // otherwise the effect would render nothing at all.
      const inCrop = zoomCropPoint(facts);
      if (inCrop) viewPointsNorm = [inCrop];
      if (pointsNorm.length === 0 && facts.measuredPointNorm) {
        pointsNorm = [facts.measuredPointNorm];
      }
    }
    const LOCK_FAMILY = new Set(["lock_target", "locate_and_lock", "approach_target", "follow_target", "orbit_target"]);
    if (LOCK_FAMILY.has(tool) || kind === "lock") {
      // No aim geometry on the live view for the lock family. The result box
      // and the seed point are in (returned-)image coordinates, and an accepted
      // lock aims the gimbal at the target (an approach then flies the drone),
      // so drawn on the moving live stream they float off the target as a
      // stray crosshair/box. The box centre stays available for the returned
      // picture (viewPointsNorm); the live stream already carries the drone
      // board's own per-frame lock marks, and the chip below says what locked.
      if (facts?.bboxNorm) {
        viewPointsNorm = [
          { x: (facts.bboxNorm[0] + facts.bboxNorm[2]) / 2, y: (facts.bboxNorm[1] + facts.bboxNorm[3]) / 2 },
        ];
      }
      pointsNorm = [];
      boxNorm = null;
    }
    // Independent-point measures (a points list, or a single point) label each
    // point with its own distance at the point; a point + point_b measure is a
    // span between the two and keeps the single midpoint badge (the span).
    const isBetweenMeasure =
      tool === "measure_distance" && pair(call.args.point) !== undefined && pair(call.args.point_b) !== undefined;
    let pointLabels: CameraEffectLabel[] | undefined;
    if (tool === "measure_distance" && !isBetweenMeasure && facts?.measurements?.length && pointsNorm.length > 0) {
      const byLabel = new Map(facts.measurements.map((m) => [m.label, m.slantDistanceM]));
      const labels = pointsNorm
        .map((point, i) => {
          const slant = byLabel.get(`P${i + 1}`);
          return slant !== undefined ? { point, text: `${slant.toFixed(2)} m` } : null;
        })
        .filter((l): l is CameraEffectLabel => l !== null);
      if (labels.length > 0) pointLabels = labels;
    }
    const measureBadge =
      tool === "measure_distance" && !pointLabels
        ? facts?.separationM !== undefined
          ? `${facts.separationM.toFixed(1)} m`
          : facts?.slantDistanceM !== undefined
            ? `${facts.slantDistanceM.toFixed(1)} m`
            : facts?.distanceM !== undefined
              ? `${facts.distanceM.toFixed(1)} m`
              : undefined
        : undefined;
    const tone: CameraEffect["tone"] =
      facts?.status === "no_lock" || facts?.status === "error" || call.isError
        ? "warn"
        : facts?.status === "success"
          ? "ok"
          : undefined;
    if (
      phase === "start" &&
      (kind === "read" || kind === "shutter" || kind === "zoom" || kind === "measure" || kind === "lock" || kind === "scan")
    ) {
      // Instant read/picture tools only show once their result (and picture) is
      // in, so the effect does not flash twice for one call.
      continue;
    }
    callEffect = {
      key: `${call.key}:${phase}:${call.views.length}`,
      kind,
      tool,
      phase,
      label: desc.verb,
      detail: desc.detail,
      icon: desc.icon,
      pointsNorm,
      viewPointsNorm,
      boxNorm,
      badge: measureBadge,
      pointLabels,
      boxLabel:
        tool === "measure_distance" && facts?.bboxDistanceM !== undefined && boxNorm
          ? `${facts.bboxDistanceM.toFixed(2)} m`
          : undefined,
      tone,
      viewId: call.views[0]?.viewId,
      durationMs: EFFECT_DURATIONS[kind],
    };
    callEffectLastEventId = Math.max(call.firstEventId, ...call.eventIds);
    break;
  }
  // A view captured during a 360 sweep is newer than the sweep's start effect:
  // play the shutter capture animation for the actual snapshot, keyed by the
  // captured-view event, until the sweep's own result lands after it.
  const viewEvent = [...sliced].reverse().find((ev) => ev.kind === "view_captured");
  if (viewEvent && viewEvent.id > callEffectLastEventId) {
    const data = eventData(viewEvent);
    const idx = num(data.view_index);
    const total = num(data.num_views);
    return {
      key: `view:${viewEvent.id}`,
      kind: "shutter",
      tool: typeof data.tool === "string" ? data.tool : "look_around",
      phase: "done",
      label: "Capturing view",
      detail: idx !== undefined && total !== undefined ? `${idx}/${total}` : "",
      icon: "camera",
      pointsNorm: [],
      viewPointsNorm: [],
      boxNorm: null,
      durationMs: EFFECT_DURATIONS.shutter,
    };
  }
  return callEffect;
}
