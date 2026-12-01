import { ApiError, horusApi } from "../api";
import type { SpectatorOrbit, SpectatorPose, SpectatorPreset } from "../types";

const updateIntervalMs = 40;

export function bindSpectatorControls(
  canvas: HTMLCanvasElement,
  token: string,
  bench: boolean,
  viewId: string,
  onPreset: (preset: SpectatorPreset) => void,
) {
  const lifetime = new AbortController();
  const { signal } = lifetime;
  const pointers = new Map<number, { x: number; y: number }>();
  let displayedPose: SpectatorPose | undefined;
  let preset: SpectatorPreset = "follow";
  let showTof = !bench;
  let freePose: SpectatorOrbit | undefined;
  let dirty = false;
  let sending = false;
  let lastSend = -Infinity;
  let timer: number | undefined;

  const schedule = (minimumDelay = 0) => {
    if (signal.aborted || !dirty || sending || timer !== undefined) return;
    const delay = Math.max(minimumDelay, updateIntervalMs - (performance.now() - lastSend));
    timer = window.setTimeout(() => void send(), delay);
  };

  const send = async () => {
    timer = undefined;
    dirty = false;
    sending = true;
    lastSend = performance.now();
    let retryDelay = 0;
    try {
      await horusApi.setSpectatorView(token, bench, viewId, { preset, show_tof: showTof, ...freePose }, signal);
    } catch (error) {
      if (!(error instanceof ApiError) || error.status >= 500) {
        dirty = true;
        retryDelay = 500;
      }
    } finally {
      sending = false;
      schedule(retryDelay);
    }
  };

  const updateOrbit = (azimuthDelta: number, elevationDelta: number, zoom: number) => {
    const base = freePose ?? displayedPose;
    if (!base) return;
    freePose = {
      azimuth_deg: ((base.azimuth_deg + azimuthDelta) % 360 + 360) % 360,
      elevation_deg: Math.max(5, Math.min(89, base.elevation_deg + elevationDelta)),
      distance_m: Math.max(1.5, Math.min(40, base.distance_m * zoom)),
    };
    if (preset !== "free") {
      preset = "free";
      onPreset(preset);
    }
    dirty = true;
    schedule();
  };

  canvas.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
    canvas.setPointerCapture(event.pointerId);
  }, { signal });

  canvas.addEventListener("pointermove", (event) => {
    const previous = pointers.get(event.pointerId);
    if (!previous) return;
    const next = { x: event.clientX, y: event.clientY };
    pointers.set(event.pointerId, next);
    if (pointers.size === 1) {
      const dx = next.x - previous.x;
      const dy = next.y - previous.y;
      if (dx || dy) updateOrbit(-dx * 0.35, dy * 0.35, 1);
    } else if (pointers.size === 2) {
      pointers.forEach((other, id) => {
        if (id === event.pointerId) return;
        const oldDistance = Math.hypot(previous.x - other.x, previous.y - other.y);
        const newDistance = Math.hypot(next.x - other.x, next.y - other.y);
        if (oldDistance > 0 && newDistance > 0) updateOrbit(0, 0, oldDistance / newDistance);
      });
    }
  }, { signal });

  for (const eventName of ["pointerup", "pointercancel", "lostpointercapture"] as const) {
    canvas.addEventListener(eventName, (event) => pointers.delete(event.pointerId), { signal });
  }

  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? canvas.clientHeight : 1;
    if (event.deltaY) updateOrbit(0, 0, Math.exp(event.deltaY * unit * 0.002));
  }, { passive: false, signal });

  return {
    observe(pose: SpectatorPose | undefined) {
      displayedPose = pose;
    },
    selectPreset(next: SpectatorPreset) {
      if (next === "free") {
        updateOrbit(0, 0, 1);
        return;
      }
      preset = next;
      freePose = undefined;
      onPreset(preset);
      dirty = true;
      schedule();
    },
    setShowTof(show: boolean) {
      showTof = show;
      dirty = true;
      schedule();
    },
    close() {
      lifetime.abort();
      window.clearTimeout(timer);
    },
  };
}
