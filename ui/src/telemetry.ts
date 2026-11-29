import type { DroneState } from "./types";

type VehicleState = DroneState["vehicle"];

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

/** Return altitude above home in meters from `pose.up_m` (or legacy `altitude_m`). */
export function getAltitudeM(veh: VehicleState): number | null {
  if (isFiniteNumber(veh?.pose?.up_m)) return veh.pose.up_m;
  if (isFiniteNumber(veh?.altitude_m)) return veh.altitude_m;
  return null;
}

/** Return downward rangefinder distance in meters from `ground_distance.distance_m` (or legacy `ground_range_m`). */
export function getGroundRangeM(veh: VehicleState): number | null {
  if (isFiniteNumber(veh?.ground_distance?.distance_m)) return veh.ground_distance.distance_m;
  if (isFiniteNumber(veh?.ground_range_m)) return veh.ground_range_m;
  return null;
}

/** Return horizontal ground speed in m/s from `velocity.{north_m_s,east_m_s}` (or legacy `speed_m_s`). */
export function getHorizontalSpeedMS(veh: VehicleState): number | null {
  const north = veh?.velocity?.north_m_s;
  const east = veh?.velocity?.east_m_s;
  if (isFiniteNumber(north) && isFiniteNumber(east)) {
    return Math.hypot(north, east);
  }
  if (isFiniteNumber(veh?.speed_m_s)) return veh.speed_m_s;
  return null;
}

/** Return remaining battery percentage from `battery_remaining_pct` (or legacy `battery_pct`). */
export function getBatteryPct(veh: VehicleState): number | null {
  if (isFiniteNumber(veh?.battery_remaining_pct)) return veh.battery_remaining_pct;
  if (isFiniteNumber(veh?.battery_pct)) return veh.battery_pct;
  return null;
}
