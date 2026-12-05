import { rotateToBody } from "./rcSticks";

const offsets = { forward: 0, back: 180, left: -90, right: 90 };

export type ScreenDirection = keyof typeof offsets;

/** Convert a screen-relative horizontal move to the drone's body frame. */
export function cameraAlignedMove(
  direction: ScreenDirection,
  distanceM: number,
  cameraHeadingDeg: number,
  droneHeadingDeg: number,
) {
  const o = (offsets[direction] * Math.PI) / 180;
  return rotateToBody(distanceM * Math.cos(o), distanceM * Math.sin(o), cameraHeadingDeg, droneHeadingDeg);
}
