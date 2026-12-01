const offsets = { forward: 0, back: 180, left: -90, right: 90 };

export type ScreenDirection = keyof typeof offsets;

/** Convert a screen-relative horizontal move to the drone's body frame. */
export function cameraAlignedMove(
  direction: ScreenDirection,
  distanceM: number,
  cameraHeadingDeg: number,
  droneHeadingDeg: number,
) {
  const relativeRad = (cameraHeadingDeg + offsets[direction] - droneHeadingDeg) * Math.PI / 180;
  return {
    forward_m: distanceM * Math.cos(relativeRad),
    right_m: distanceM * Math.sin(relativeRad),
  };
}
