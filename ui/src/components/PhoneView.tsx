import { Camera, Gamepad2, Map as MapIcon, MessageSquare, Send } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { horusApi } from "../api";
import { buildMissionGallery, buildToolCalls, isToolEventKind, type ToolCall } from "../lib/toolViz";
import type { CameraFrame, DroneState, LiveMap, TimelineEvent } from "../types";
import { crewMember, eventHeading, eventText } from "../feed";
import { MediaLightbox } from "./common/MediaLightbox";
import { loadAiViewUrl, ToolCallCard } from "./ToolCallCard";
import { getAltitudeM } from "../telemetry";
import { TacticalMap } from "./TacticalMap";
import { Button } from "./common/Button";
import { Textarea } from "./common/Surface";
import { GimbalPad } from "./rc/GimbalPad";
import { RcController, type EmergencySignal } from "./rc/RcController";

interface Props {
  running: boolean;
  onManualMove: (action: string, params: Record<string, unknown>, opts?: { quiet?: boolean }) => Promise<boolean>;
  emergency: EmergencySignal;
  token: string;
  droneState: DroneState | null;
  liveMap: LiveMap | null;
  frame: CameraFrame | null;
  events: TimelineEvent[];
  onEmergency: (action: "hold" | "land" | "rth") => Promise<void> | void;
  onSendMission: (text: string) => Promise<void> | void;
  onFlyTo: (n: number, e: number) => void;
}

export function PhoneView({
  running,
  onManualMove,
  emergency,
  token,
  droneState,
  liveMap,
  frame,
  events,
  onEmergency,
  onSendMission,
  onFlyTo,
}: Props) {
  const [tab, setTab] = useState<"feed" | "map" | "camera" | "fly">("feed");
  const [liveCamera, setLiveCamera] = useState(false);
  const [text, setText] = useState("");
  const [aiUrl, setAiUrl] = useState("");
  const [aiBytes, setAiBytes] = useState<number | null>(null);
  const [pendingEmergency, setPendingEmergency] = useState<"hold" | "land" | "rth" | null>(null);
  const [sendingMission, setSendingMission] = useState(false);

  const aiViews = events.filter((e) => e.kind === "ai_view" && typeof e.view_id === "string");
  const latestAi = aiViews[aiViews.length - 1];
  const toolCalls = useMemo(() => buildToolCalls(events), [events]);
  const toolCallByFirstEvent = useMemo(() => {
    const map = new Map<number, ToolCall>();
    for (const call of toolCalls) map.set(call.firstEventId, call);
    return map;
  }, [toolCalls]);

  // Mission-wide picture gallery, same as the desktop chat.
  const galleryViewIdsKey = toolCalls.flatMap((c) => c.views.map((v) => v.viewId)).join(",");
  const [galleryUrls, setGalleryUrls] = useState<Record<string, string>>({});
  const [lightboxIndex, setLightboxIndex] = useState<number | null>(null);
  useEffect(() => {
    if (!token || !galleryViewIdsKey) return;
    let active = true;
    for (const viewId of galleryViewIdsKey.split(",")) {
      loadAiViewUrl(token, viewId)
        .then((url) => {
          if (active) setGalleryUrls((prev) => (prev[viewId] === url ? prev : { ...prev, [viewId]: url }));
        })
        .catch(() => {});
    }
    return () => {
      active = false;
    };
  }, [token, galleryViewIdsKey]);
  const galleryItems = useMemo(() => buildMissionGallery(toolCalls, galleryUrls), [toolCalls, galleryUrls]);
  const openGalleryAt = (viewId: string) => {
    const idx = galleryItems.findIndex((item) => item.viewId === viewId);
    if (idx >= 0) setLightboxIndex(idx);
  };

  useEffect(() => {
    if (!latestAi?.view_id || !token) return;
    let active = true;
    horusApi
      .getAiViewBlobUrl(token, String(latestAi.view_id))
      .then((url) => {
        if (active) setAiUrl(url);
        else URL.revokeObjectURL(url);
      })
      .catch(() => {});
    if (typeof latestAi.bytes === "number") setAiBytes(latestAi.bytes);
    return () => {
      active = false;
    };
  }, [latestAi?.view_id, token]);

  const mode = droneState?.vehicle?.mode || "--";
  const altM = getAltitudeM(droneState?.vehicle);
  const alt = altM !== null ? `${altM.toFixed(1)}m` : "--";
  const exec = droneState?.state || "idle";

  return (
    <div className="flex min-h-screen flex-col bg-canvas text-primary">
      <header className="sticky top-0 z-30 flex items-center justify-between border-b border-border bg-surface px-4 py-3 pt-[calc(0.75rem+env(safe-area-inset-top,0px))]">
        <strong className="text-[15px] font-semibold tracking-tight">HORUS</strong>
        <span className="font-mono text-[12.5px] text-secondary tabular-nums">
          {mode} · {exec} · {alt}
        </span>
      </header>

      <div className="grid grid-cols-3 gap-2 border-b border-border bg-canvas px-3 py-2.5">
        <Button
          variant="danger"
          loading={pendingEmergency === "hold"}
          onClick={() => {
            setPendingEmergency("hold");
            void Promise.resolve(onEmergency("hold")).finally(() => setPendingEmergency(null));
          }}
        >
          HOLD
        </Button>
        <Button
          variant="danger"
          loading={pendingEmergency === "land"}
          onClick={() => {
            setPendingEmergency("land");
            void Promise.resolve(onEmergency("land")).finally(() => setPendingEmergency(null));
          }}
        >
          LAND
        </Button>
        <Button
          variant="danger"
          loading={pendingEmergency === "rth"}
          onClick={() => {
            setPendingEmergency("rth");
            void Promise.resolve(onEmergency("rth")).finally(() => setPendingEmergency(null));
          }}
        >
          HOME
        </Button>
      </div>

      {droneState?.operator_lock && (
        <div className="border-b border-danger bg-surface px-4 py-2.5 text-[13px] font-medium text-danger">
          OPERATOR LOCK active: send next mission to resume AI
        </div>
      )}

      <main className="flex flex-1 flex-col pb-20">
        {tab === "feed" && (
          <div className="flex flex-1 flex-col">
            <div className="flex flex-col gap-2.5 border-b border-border bg-surface p-3.5">
              <Textarea
                rows={2}
                value={text}
                onChange={(e) => setText(e.target.value)}
                placeholder="Mission for the AI pilot…"
              />
              <Button
                variant="primary"
                disabled={!text.trim()}
                loading={sendingMission}
                onClick={() => {
                  const trimmed = text.trim();
                  if (trimmed) {
                    setSendingMission(true);
                    void Promise.resolve(onSendMission(trimmed)).finally(() => setSendingMission(false));
                    setText("");
                  }
                }}
              >
                {!sendingMission && <Send size={14} />} {sendingMission ? "Sending…" : "Send Mission"}
              </Button>
            </div>
            <div className="divide-y divide-border">
              {events
                .slice(-40)
                .reverse()
                .map((ev) => {
                  if (isToolEventKind(ev.kind)) {
                    const call = toolCallByFirstEvent.get(ev.id);
                    if (!call) return null;
                    return (
                      <div key={ev.id} className="px-4 py-2.5">
                        <ToolCallCard token={token} call={call} className="" onOpenGallery={openGalleryAt} />
                      </div>
                    );
                  }
                  return (
                    <div key={ev.id} className="px-4 py-3 text-[14px]">
                      <div
                        className={`mb-0.5 font-mono text-[11.5px] uppercase tracking-wide ${
                          ev.kind === "emergency" || ev.kind === "crew_error"
                            ? "text-danger"
                            : crewMember(ev)
                              ? "text-crew"
                              : "text-muted"
                        }`}
                      >
                        {eventHeading(ev)}
                      </div>
                      {eventText(ev)}
                    </div>
                  );
                })}
            </div>
          </div>
        )}

        {tab === "map" && (
          <TacticalMap
            token={token}
            droneState={droneState}
            liveMap={liveMap}
            onFlyTo={onFlyTo}
            onUseInMission={(sel) => {
              setText(`Inspect ${sel.label}`);
              setTab("feed");
            }}
          />
        )}

        {tab === "camera" && (
          <div className="flex flex-1 flex-col">
            <div className="flex items-center justify-between border-b border-border bg-surface px-4 py-2.5">
              <strong className="text-[14px]">{liveCamera ? "Live Camera" : "What the AI saw"}</strong>
              <Button size="sm" onClick={() => setLiveCamera((v) => !v)}>
                {liveCamera ? "Show AI View" : "Live"}
              </Button>
            </div>
            <div className="flex flex-1 items-center justify-center bg-canvas p-2">
              {liveCamera && frame?.image_base64 ? (
                <img
                  src={`data:${frame.mime_type || "image/jpeg"};base64,${frame.image_base64}`}
                  alt="Live camera"
                  className="max-h-full w-full object-contain"
                />
              ) : aiUrl ? (
                <img src={aiUrl} alt="What the AI saw" className="max-h-full w-full object-contain" />
              ) : (
                <span className="text-[14px] text-muted">No camera frame yet.</span>
              )}
            </div>
            {aiBytes !== null && !liveCamera && (
              <div className="border-t border-border bg-surface px-4 py-2 font-mono text-[12px] text-muted tabular-nums">
                Frame size: {(aiBytes / 1024).toFixed(1)} KB
              </div>
            )}
          </div>
        )}

        {tab === "fly" && (
          <div className="flex flex-1 flex-col gap-3 p-3">
            <RcController
              running={running}
              active={tab === "fly"}
              keyboard={false}
              getFrame={() => null}
              emergency={emergency}
              onCommand={(c) => onManualMove(c.action, c.params, { quiet: true })}
              onTakeOff={() => void onManualMove("take_off", { altitude_m: 2.0, ttl_s: 90 })}
              onEmergency={onEmergency}
            />
            <GimbalPad
              compact
              running={running}
              reportedPitchDeg={droneState?.camera_pitch_deg}
              reportedYawDeg={droneState?.camera_yaw_deg}
              onLook={(p, y) => void onManualMove("look", { pitch_deg: p, yaw_deg: y })}
            />
          </div>
        )}
      </main>

      <nav className="fixed inset-x-0 bottom-0 z-30 grid grid-cols-4 border-t border-border bg-surface pb-[env(safe-area-inset-bottom,0px)]">
        {[
          { id: "feed" as const, label: "Feed", icon: <MessageSquare size={17} /> },
          { id: "map" as const, label: "Map", icon: <MapIcon size={17} /> },
          { id: "camera" as const, label: "Camera", icon: <Camera size={17} /> },
          { id: "fly" as const, label: "Fly", icon: <Gamepad2 size={17} /> },
        ].map((item) => (
          <button
            key={item.id}
            type="button"
            onClick={() => setTab(item.id)}
            className={`flex flex-col items-center justify-center gap-1 py-2.5 text-[12px] font-medium cursor-pointer ${
              tab === item.id ? "text-primary" : "text-muted hover:text-secondary"
            }`}
          >
            {item.icon}
            <span>{item.label}</span>
          </button>
        ))}
      </nav>
      <MediaLightbox
        items={galleryItems}
        activeIndex={lightboxIndex}
        onIndexChange={setLightboxIndex}
        fallbackTitle="Camera pictures"
      />
    </div>
  );
}
