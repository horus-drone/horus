import { test } from "node:test";
import assert from "node:assert/strict";
import {
  buildMissionGallery,
  buildToolCalls,
  describeToolCall,
  latestCameraEffect,
  overlayBoxNorm,
  overlayPointsNorm,
  parseOverlay,
  parseResultFacts,
  toNormPoint,
  zoomCropPoint,
} from "../src/lib/toolViz.ts";
import type { TimelineEvent } from "../src/types.ts";

const ev = (partial: Partial<TimelineEvent> & { id: number; kind: string }): TimelineEvent =>
  partial as TimelineEvent;

test("pairs start, result and picture by tool_use_id", () => {
  const calls = buildToolCalls([
    ev({ id: 1, kind: "tool_use", tool: "mcp__horus__zoom_frame", tool_use_id: "t1", args: { point: [0.4, 0.3], zoom: 4, frame_id: 9 } }),
    ev({ id: 2, kind: "tool_result", tool_use_id: "t1", summary: '{"status":"success","actual_zoom":4}' }),
    ev({ id: 3, kind: "ai_view", tool: "zoom_frame", tool_use_id: "t1", view_id: "abc", frame_id: 9, bytes: 2048 }),
  ]);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].firstEventId, 1);
  assert.equal(calls[0].done, true);
  assert.equal(calls[0].views.length, 1);
  assert.equal(calls[0].views[0].frameId, 9);
  assert.deepEqual(calls[0].args.point, [0.4, 0.3]);
});

test("pairs a result without tool_use_id to the newest open call", () => {
  const calls = buildToolCalls([
    ev({ id: 1, kind: "tool_use", tool: "capture_snapshot", args: {} }),
    ev({ id: 2, kind: "tool_result", summary: '{"status":"success","frame_id":12}' }),
    ev({ id: 3, kind: "ai_view", tool: "capture_snapshot", view_id: "v1" }),
  ]);
  assert.equal(calls.length, 1);
  assert.match(calls[0].resultSummary ?? "", /frame_id/);
  assert.equal(calls[0].views[0].viewId, "v1");
});

test("attaches several pictures to one look_around call", () => {
  const calls = buildToolCalls([
    ev({ id: 1, kind: "tool_use", tool: "look_around", tool_use_id: "t9", args: { num_views: 4 } }),
    ev({ id: 2, kind: "tool_result", tool_use_id: "t9", summary: '{"status":"success"}' }),
    ev({ id: 3, kind: "ai_view", tool: "look_around", tool_use_id: "t9", view_id: "pano" }),
    ev({ id: 4, kind: "ai_view", tool: "look_around", tool_use_id: "t9", view_id: "tile1" }),
    ev({ id: 5, kind: "ai_view", tool: "look_around", tool_use_id: "t9", view_id: "tile2" }),
  ]);
  assert.equal(calls.length, 1);
  assert.deepEqual(calls[0].views.map((v) => v.viewId), ["pano", "tile1", "tile2"]);
});

test("the same frame recorded twice is kept once", () => {
  const calls = buildToolCalls([
    ev({ id: 1, kind: "tool_use", tool: "capture_snapshot", tool_use_id: "c1", args: {} }),
    ev({ id: 2, kind: "tool_result", tool_use_id: "c1", summary: '{"status":"success","frame_id":42}' }),
    ev({ id: 3, kind: "ai_view", tool: "capture_snapshot", tool_use_id: "c1", view_id: "backend-copy", frame_id: 42 }),
    ev({ id: 4, kind: "ai_view", tool: "capture_snapshot", view_id: "mirror-copy", frame_id: 42 }),
  ]);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].views.length, 1);
  assert.equal(calls[0].views[0].viewId, "backend-copy");
});

test("zoom effect keeps original-frame and in-crop points apart", () => {
  const effect = latestCameraEffect([
    ev({ id: 1, kind: "tool_use", tool: "zoom_frame", tool_use_id: "z", args: { point: [0.42, 0.35], zoom: 4, frame_id: 101 } }),
    ev({ id: 2, kind: "tool_result", tool_use_id: "z", summary: '{"status":"success","frame_id":101,"measured_point_norm":[0.42,0.35],"crop_norm":[0.22,0.15,0.62,0.55]}' }),
    ev({ id: 3, kind: "ai_view", tool: "zoom_frame", tool_use_id: "z", view_id: "zoompic" }),
  ]);
  assert.equal(effect?.kind, "zoom");
  assert.equal(effect?.viewId, "zoompic");
  assert.deepEqual(effect?.pointsNorm, [{ x: 0.42, y: 0.35 }]);
  const inCrop = effect?.viewPointsNorm[0];
  assert.ok(inCrop && Math.abs(inCrop.x - 0.5) < 1e-9 && Math.abs(inCrop.y - 0.5) < 1e-9);
});

test("measure effect carries a distance badge", () => {
  const effect = latestCameraEffect([
    ev({ id: 1, kind: "tool_use", tool: "measure_distance", tool_use_id: "m", args: { point: [0.3, 0.6], point_b: [0.62, 0.45], frame_id: 101 } }),
    ev({ id: 2, kind: "tool_result", tool_use_id: "m", summary: '{"status":"success","frame_id":101,"separation_m":3.2}' }),
    ev({ id: 3, kind: "ai_view", tool: "measure_distance", tool_use_id: "m", view_id: "mpic" }),
  ]);
  assert.equal(effect?.badge, "3.2 m");
});

test("multi-point measure labels every point with its own distance", () => {
  const effect = latestCameraEffect([
    ev({
      id: 1,
      kind: "tool_use",
      tool: "measure_distance",
      tool_use_id: "m5",
      args: {
        points: [
          [0.285, 0.9],
          [0.565, 0.715],
          [0.445, 0.525],
          [0.718, 0.485],
          [0.17, 0.26],
        ],
        frame_id: 3672,
      },
    }),
    ev({
      id: 2,
      kind: "tool_result",
      tool_use_id: "m5",
      summary:
        '{"status":"success","message":"Depth measurements: P1=2.19m, P2=3.70m, P3=3.85m, P4=4.60m, P5=9.20m.","frame_id":3672,"measurements":[{"point_norm":[0.285,0.9],"slant_distance_m":2.19,"label":"P1"},{"point_norm":[0.565,0.715],"slant_distance_m":3.70,"label":"P2"}]}',
    }),
    ev({ id: 3, kind: "ai_view", tool: "measure_distance", tool_use_id: "m5", view_id: "mp" }),
  ]);
  assert.equal(effect?.kind, "measure");
  assert.equal(effect?.badge, undefined);
  assert.deepEqual(
    effect?.pointLabels?.map((l) => l.text),
    ["2.19 m", "3.70 m", "3.85 m", "4.60 m", "9.20 m"],
  );
  assert.deepEqual(effect?.pointLabels?.[0].point, { x: 0.285, y: 0.9 });
  assert.equal(effect?.pointsNorm.length, 5);
});

test("external multi-point measure parses distances from the short summary message", () => {
  const effect = latestCameraEffect([
    ev({
      id: 1,
      kind: "mcp_tool_start",
      data: { tool: "measure_distance", client: "opencode", args: { points: [[0.3, 0.5], [0.7, 0.5]] } },
    }),
    ev({
      id: 2,
      kind: "mcp_tool_result",
      summary: "success: Depth measurements: P1=2.19m, P2=4.60m.",
      data: { tool: "measure_distance", client: "opencode", is_error: false },
    }),
  ]);
  assert.deepEqual(
    effect?.pointLabels?.map((l) => l.text),
    ["2.19 m", "4.60 m"],
  );
});

test("point to point measure keeps the span badge on the line, not per-point labels", () => {
  const effect = latestCameraEffect([
    ev({
      id: 1,
      kind: "mcp_tool_start",
      data: { tool: "measure_distance", client: "opencode", args: { point: [0.3, 0.5], point_b: [0.7, 0.5] } },
    }),
    ev({
      id: 2,
      kind: "mcp_tool_result",
      summary: "success: Depth measurements: A=2.19m, B=4.60m, span(A->B)=5.12m.",
      data: { tool: "measure_distance", client: "opencode", is_error: false },
    }),
  ]);
  assert.equal(effect?.badge, "5.1 m");
  assert.equal(effect?.pointLabels, undefined);
});

test("bbox measure labels the box with its distance", () => {
  const effect = latestCameraEffect([
    ev({ id: 1, kind: "tool_use", tool: "measure_distance", tool_use_id: "mb", args: { bbox: [0.2, 0.3, 0.5, 0.7] } }),
    ev({
      id: 2,
      kind: "tool_result",
      tool_use_id: "mb",
      summary: '{"status":"success","message":"Depth measurements: bbox=3.85m.","bbox_measurement":{"bbox_norm":[0.2,0.3,0.5,0.7],"slant_distance_m":3.85}}',
    }),
    ev({ id: 3, kind: "ai_view", tool: "measure_distance", tool_use_id: "mb", view_id: "mbp" }),
  ]);
  assert.equal(effect?.boxLabel, "3.85 m");
  assert.deepEqual(effect?.boxNorm, [0.2, 0.3, 0.5, 0.7]);
});

test("bbox zoom (zoom the lock box) keeps its box and centre anchor for the live view", () => {
  const effect = latestCameraEffect([
    ev({ id: 1, kind: "tool_use", tool: "zoom_frame", tool_use_id: "zb", args: { bbox: [0.4, 0.3, 0.6, 0.7], zoom: 4, frame_id: 9 } }),
    ev({
      id: 2,
      kind: "tool_result",
      tool_use_id: "zb",
      summary: '{"status":"success","frame_id":9,"measured_point_norm":[0.5,0.5],"crop_norm":[0.4,0.3,0.6,0.7]}',
    }),
    ev({ id: 3, kind: "ai_view", tool: "zoom_frame", tool_use_id: "zb", view_id: "zbp" }),
  ]);
  assert.equal(effect?.kind, "zoom");
  assert.deepEqual(effect?.boxNorm, [0.4, 0.3, 0.6, 0.7]);
  assert.deepEqual(effect?.pointsNorm, [{ x: 0.5, y: 0.5 }]);
  const inCrop = effect?.viewPointsNorm[0];
  assert.ok(inCrop && Math.abs(inCrop.x - 0.5) < 1e-9 && Math.abs(inCrop.y - 0.5) < 1e-9);
  assert.equal(effect?.viewId, "zbp");
});

test("look-around effect appears at call start, while the 360 capture runs", () => {
  const effect = latestCameraEffect([
    ev({ id: 1, kind: "tool_use", tool: "look_around", tool_use_id: "la", args: { num_views: 4, pitch_deg: -25 } }),
  ]);
  assert.equal(effect?.kind, "lookAround");
  assert.equal(effect?.phase, "start");
  assert.equal(effect?.label, "Looking around");
});

test("a captured view mid-sweep plays the shutter animation at that snapshot", () => {
  const start = [
    ev({ id: 1, kind: "tool_use", tool: "look_around", tool_use_id: "la", args: { num_views: 4, pitch_deg: -25 } }),
  ];
  const during = [
    ...start,
    ev({
      id: 2,
      kind: "view_captured",
      summary: "Captured view 2/4",
      data: { view_index: 2, num_views: 4, frame_id: 102, tool: "look_around" },
    }),
  ];
  const mid = latestCameraEffect(during);
  assert.equal(mid?.kind, "shutter");
  assert.equal(mid?.key, "view:2");
  assert.equal(mid?.label, "Capturing view");
  assert.equal(mid?.detail, "2/4");

  // Once the sweep result lands after the view event, its own effect wins.
  const done = [
    ...during,
    ev({ id: 3, kind: "tool_result", tool_use_id: "la", summary: '{"status":"success"}' }),
    ev({ id: 4, kind: "ai_view", tool: "look_around", tool_use_id: "la", view_id: "pano" }),
  ];
  const finished = latestCameraEffect(done);
  assert.equal(finished?.kind, "lookAround");
  assert.equal(finished?.phase, "done");
});

test("zoom with no aim point yields an empty-point effect instead of crashing", () => {
  const effect = latestCameraEffect([
    ev({ id: 1, kind: "tool_use", tool: "zoom_frame", tool_use_id: "z", args: { zoom: 4, frame_id: 5 } }),
    ev({ id: 2, kind: "tool_result", tool_use_id: "z", summary: '{"status":"success","frame_id":5}' }),
    ev({ id: 3, kind: "ai_view", tool: "zoom_frame", tool_use_id: "z", view_id: "zp" }),
  ]);
  assert.equal(effect?.kind, "zoom");
  assert.deepEqual(effect?.pointsNorm, []);
  assert.equal(effect?.viewId, "zp");
});

test("lock effect is chip-only on the live view, with the box centre kept for the returned picture", () => {
  const effect = latestCameraEffect([
    ev({ id: 1, kind: "tool_use", tool: "lock_target", tool_use_id: "l", args: { point: [0.1, 0.1], description: "red car", frame_id: 9 } }),
    ev({ id: 2, kind: "tool_result", tool_use_id: "l", summary: '{"status":"success","lock":{"track_id":7,"bbox_norm":[0.4,0.4,0.6,0.8]}}' }),
    ev({ id: 3, kind: "ai_view", tool: "lock_target", tool_use_id: "l", view_id: "lp" }),
  ]);
  assert.equal(effect?.kind, "lock");
  assert.equal(effect?.tone, "ok");
  // No live-view aim geometry: the result box is in returned-image coordinates
  // and the gimbal aims after an accepted lock, so it would float off target.
  assert.deepEqual(effect?.pointsNorm, []);
  assert.equal(effect?.boxNorm, null);
  const centre = effect?.viewPointsNorm[0];
  assert.ok(centre && Math.abs(centre.x - 0.5) < 1e-9 && Math.abs(centre.y - 0.6) < 1e-9);
});

test("approach effect carries no live-view box either, and a failed lock warns without geometry", () => {
  const approach = latestCameraEffect([
    ev({ id: 1, kind: "tool_use", tool: "approach_target", tool_use_id: "a", args: { track_id: 7, stop_distance_m: 3 } }),
    ev({ id: 2, kind: "tool_result", tool_use_id: "a", summary: '{"status":"success","lock":{"track_id":7,"bbox_norm":[0.45,0.35,0.47,0.41]}}' }),
    ev({ id: 3, kind: "ai_view", tool: "approach_target", tool_use_id: "a", view_id: "ap" }),
  ]);
  assert.equal(approach?.kind, "target");
  assert.deepEqual(approach?.pointsNorm, []);
  assert.equal(approach?.boxNorm, null);

  const failed = latestCameraEffect([
    ev({ id: 1, kind: "tool_use", tool: "lock_target", tool_use_id: "l", args: { point: [0.2, 0.2], description: "red car", frame_id: 9 } }),
    ev({ id: 2, kind: "tool_result", tool_use_id: "l", summary: '{"status":"no_lock","lock":{"track_id":null}}' }),
    ev({ id: 3, kind: "ai_view", tool: "lock_target", tool_use_id: "l", view_id: "lp" }),
  ]);
  assert.equal(failed?.kind, "lock");
  assert.equal(failed?.tone, "warn");
  assert.deepEqual(failed?.pointsNorm, []);
  assert.equal(failed?.boxNorm, null);
});

test("mission gallery lists every loaded picture in order with captions", () => {
  const calls = buildToolCalls([
    ev({ id: 1, kind: "tool_use", tool: "capture_snapshot", tool_use_id: "a", args: {} }),
    ev({ id: 2, kind: "tool_result", tool_use_id: "a", summary: '{"status":"success","frame_id":11}' }),
    ev({ id: 3, kind: "ai_view", tool: "capture_snapshot", tool_use_id: "a", view_id: "v1", frame_id: 11, bytes: 2048 }),
    ev({ id: 4, kind: "tool_use", tool: "look_around", tool_use_id: "b", args: {} }),
    ev({ id: 5, kind: "tool_result", tool_use_id: "b", summary: '{"status":"success"}' }),
    ev({ id: 6, kind: "ai_view", tool: "look_around", tool_use_id: "b", view_id: "v2" }),
    ev({ id: 7, kind: "ai_view", tool: "look_around", tool_use_id: "b", view_id: "v3" }),
  ]);
  const gallery = buildMissionGallery(calls, { v1: "blob:1", v3: "blob:3" });
  assert.deepEqual(gallery.map((g) => g.viewId), ["v1", "v3"]);
  assert.equal(gallery[0].url, "blob:1");
  assert.match(gallery[0].label, /capture_snapshot/);
  assert.match(gallery[0].label, /frame 11/);
  assert.match(gallery[1].label, /look_around/);
});

test("a picture with no matching call stands alone", () => {
  const calls = buildToolCalls([ev({ id: 7, kind: "ai_view", tool: "get_frame", view_id: "solo" })]);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].firstEventId, 7);
  assert.equal(calls[0].views[0].viewId, "solo");
});

test("external MCP calls keep client and latency", () => {
  const calls = buildToolCalls([
    ev({ id: 1, kind: "mcp_tool_start", data: { tool: "goto", client: "codex", args: { north_m: 5 } } }),
    ev({ id: 2, kind: "mcp_tool_result", summary: "goto ok", data: { tool: "goto", client: "codex", latency_ms: 42, is_error: false } }),
  ]);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].external, true);
  assert.equal(calls[0].latencyMs, 42);
  assert.equal(calls[0].member, "External MCP (codex)");
});

test("coordinate conversion for norm, 0_1000 and pixels", () => {
  assert.deepEqual(toNormPoint([0.25, 0.5], "norm"), { x: 0.25, y: 0.5 });
  assert.deepEqual(toNormPoint([250, 500], "0_1000"), { x: 0.25, y: 0.5 });
  assert.deepEqual(toNormPoint([160, 120], "pixels", 640, 480), { x: 0.25, y: 0.25 });
  assert.equal(toNormPoint([160, 120], "pixels"), null);
});

test("overlay parses point, second point and bbox", () => {
  const measure = parseOverlay({ point: [0.1, 0.2], point_b: [0.5, 0.6] });
  assert.deepEqual(overlayPointsNorm(measure!), [
    { x: 0.1, y: 0.2 },
    { x: 0.5, y: 0.6 },
  ]);
  const box = parseOverlay({ bbox: [100, 100, 300, 200], coord_space: "pixels" }, { width: 1000, height: 1000 });
  assert.deepEqual(overlayBoxNorm(box!, 1000, 1000), [0.1, 0.1, 0.3, 0.2]);
  assert.equal(parseOverlay({ zoom: 4 }), null);
});

test("result facts are salvaged from a truncated summary", () => {
  const truncated =
    'Zoomed 4.0x around [0.40, 0.30]. {"status": "success", "frame_id": 77, "distance_m": 12.345, "measured_point_norm": [0.4, 0.3], "crop_norm": [0.2, 0.1, 0.6, 0.5], "actual_zoom": 4.0, "requested_zoom": 8.0, "coord_guide": "a very long text that got cut off';
  const facts = parseResultFacts(truncated);
  assert.equal(facts.status, "success");
  assert.equal(facts.frameId, 77);
  assert.equal(facts.distanceM, 12.345);
  assert.deepEqual(facts.measuredPointNorm, { x: 0.4, y: 0.3 });
  assert.deepEqual(facts.cropNorm, [0.2, 0.1, 0.6, 0.5]);
  assert.equal(facts.actualZoom, 4);
  const cropPoint = zoomCropPoint(facts);
  assert.ok(cropPoint && Math.abs(cropPoint.x - 0.5) < 1e-9 && Math.abs(cropPoint.y - 0.5) < 1e-9);
});

test("describeToolCall words the main tools", () => {
  assert.equal(describeToolCall("capture_snapshot", {}, { frameId: 5 }).verb, "Took a screenshot");
  assert.match(describeToolCall("zoom_frame", { zoom: 4, point: [0.5, 0.5] }).detail, /4x/);
  assert.match(describeToolCall("goto", { north_m: 5, east_m: 2, up_m: 3 }).detail, /N 5 m/);
  assert.match(describeToolCall("take_off", { altitude_m: 3 }).detail, /3 m/);
  assert.match(describeToolCall("measure_distance", { point: [0.5, 0.5] }, { distanceM: 7.5 }).detail, /7\.50 m/);
  assert.equal(describeToolCall("lock_target", { description: "red car" }, { status: "no_lock" }).verb, "Tried to lock, no clear target");
});

test("camera effect kinds follow the newest call", () => {
  const shot = latestCameraEffect([
    ev({ id: 1, kind: "tool_use", tool: "capture_snapshot", tool_use_id: "a", args: {} }),
    ev({ id: 2, kind: "tool_result", tool_use_id: "a", summary: '{"status":"success","frame_id":3}' }),
    ev({ id: 3, kind: "ai_view", tool: "capture_snapshot", tool_use_id: "a", view_id: "v" }),
  ]);
  assert.equal(shot?.kind, "shutter");
  assert.equal(shot?.phase, "done");

  // Picture tools show their effect once the result lands, not at call start.
  assert.equal(
    latestCameraEffect([ev({ id: 1, kind: "tool_use", tool: "measure_distance", args: { point: [0.2, 0.4] } })]),
    null,
  );
  const measure = latestCameraEffect([
    ev({ id: 1, kind: "tool_use", tool: "measure_distance", tool_use_id: "m", args: { point: [0.2, 0.4], point_b: [0.6, 0.4] } }),
    ev({ id: 2, kind: "tool_result", tool_use_id: "m", summary: '{"status":"success"}' }),
    ev({ id: 3, kind: "ai_view", tool: "measure_distance", tool_use_id: "m", view_id: "mv" }),
  ]);
  assert.equal(measure?.kind, "measure");
  assert.equal(measure?.phase, "done");
  assert.equal(measure?.pointsNorm.length, 2);

  const flight = latestCameraEffect([ev({ id: 1, kind: "tool_use", tool: "goto", args: { north_m: 4, east_m: 0, up_m: 3 } })]);
  assert.equal(flight?.kind, "flight");

  assert.equal(latestCameraEffect([]), null);
});
