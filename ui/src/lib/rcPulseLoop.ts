// Pulse loop for the RC-style controller: one request in flight, the command is read at
// send time, and an emergency (or a failed send) disarms the loop until the sticks recentre.
// Generic over the command type; plain closures, erasable TypeScript only.

export type EmergencyAction = "hold" | "land" | "rth";
export type LoopState = "idle" | "active" | "disarmed";

export interface PulseLoopOptions<C> {
  getCommand: () => C | null; // read at send time
  send: (cmd: C) => Promise<boolean>; // false = failed (App already toasted)
  reassertEmergency: (action: EmergencyAction) => void;
  intervalMs: number;
  now: () => number;
  setTimer: (fn: () => void, ms: number) => unknown;
  clearTimer: (handle: unknown) => void;
  onState?: (s: LoopState) => void;
}

export interface PulseLoop {
  update(centered: boolean): void; // call on every stick change
  emergency(action: EmergencyAction): void;
  stop(): void; // session stop / blur / unmount: halt, state "idle", no disarm
  state(): LoopState;
}

export function createPulseLoop<C>(opts: PulseLoopOptions<C>): PulseLoop {
  let state: LoopState = "idle";
  let inFlight = false;
  let lastSentAt: number | null = null; // null = never sent
  let timer: unknown = null;
  let hasTimer = false;
  let pendingEmergency: EmergencyAction | null = null;

  function setState(s: LoopState): void {
    if (s === state) return;
    state = s;
    opts.onState?.(s);
  }

  function cancelTimer(): void {
    if (hasTimer) {
      opts.clearTimer(timer);
      hasTimer = false;
      timer = null;
    }
  }

  function schedule(ms: number): void {
    cancelTimer();
    hasTimer = true;
    timer = opts.setTimer(tick, ms);
  }

  function remaining(): number {
    if (lastSentAt === null) return 0;
    return Math.max(0, opts.intervalMs - (opts.now() - lastSentAt));
  }

  function tick(): void {
    hasTimer = false;
    timer = null;
    if (state !== "active" || inFlight) return; // settle() reschedules
    const wait = remaining();
    if (wait > 0) {
      schedule(wait);
      return;
    }
    const cmd = opts.getCommand();
    if (cmd === null) {
      schedule(opts.intervalMs);
      return;
    }
    inFlight = true;
    lastSentAt = opts.now();
    let result: Promise<boolean>;
    try {
      result = opts.send(cmd);
    } catch {
      result = Promise.resolve(false);
    }
    result.then(
      (ok) => settle(ok),
      () => settle(false),
    );
  }

  function settle(ok: boolean): void {
    inFlight = false;
    // Re-assert first, so a throwing UI callback cannot drop it.
    if (pendingEmergency !== null) {
      const a = pendingEmergency;
      pendingEmergency = null;
      opts.reassertEmergency(a);
    }
    if (!ok && state === "active") {
      cancelTimer();
      setState("disarmed");
    }
    if (state === "active") schedule(remaining());
  }

  return {
    update(centered) {
      if (centered) {
        if (state === "active") cancelTimer();
        setState("idle");
        return;
      }
      if (state === "idle") {
        setState("active");
        tick();
      }
    },
    emergency(action) {
      cancelTimer();
      if (inFlight) pendingEmergency = action;
      // Sticks already at centre (idle) stay armed: the next touch must fly.
      if (state === "active") setState("disarmed");
    },
    stop() {
      cancelTimer();
      setState("idle");
    },
    state: () => state,
  };
}
