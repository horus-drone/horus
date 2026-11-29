"""ENU and pinhole geometry for rescoring Camera vision evidence."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import atan2, cos, degrees, hypot, isfinite, radians, sin, tan
from typing import Mapping, Sequence

Vec = tuple[float, float, float]
Box = tuple[float, float, float, float]
Bounds = tuple[float, float, float, float, float, float]
Quat = tuple[float, float, float, float]
Pose = tuple[float, float, float, float, float, float, float]


@dataclass(frozen=True, slots=True)
class Camera:
    hfov: float
    width: int
    height: int
    sensor_xyz: Vec = (0., 0., 0.)
    sensor_rpy: Vec = (0., 0., 0.)
    near: float = .05


def camera_from_meta(meta: Mapping) -> Camera:
    camera = meta['camera']
    return Camera(radians(camera['hfov_deg']), camera['width'], camera['height'],
                  tuple(camera.get('sensor_xyz', (0., 0., 0.))),
                  tuple(camera.get('sensor_rpy', (0., 0., 0.))), camera.get('near', .05))


def actor_bounds(meta: Mapping) -> dict[str, Bounds]:
    return {name: (*box['bounds_min'], *box['bounds_max']) for name, box in meta['actors'].items()}


def _quaternion(rpy: Sequence[float]) -> Quat:
    r, p, y = (x / 2 for x in rpy)
    cr, sr, cp, sp, cy, sy = cos(r), sin(r), cos(p), sin(p), cos(y), sin(y)
    return sr*cp*cy - cr*sp*sy, cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy, cr*cp*cy + sr*sp*sy


def _rotate(v: Sequence[float], q: Sequence[float], *, inverse: bool = False) -> Vec:
    x, y, z, w = q
    if inverse:
        x, y, z = -x, -y, -z
    vx, vy, vz = v
    tx, ty, tz = 2*(y*vz-z*vy), 2*(z*vx-x*vz), 2*(x*vy-y*vx)
    return vx + w*tx + y*tz - z*ty, vy + w*ty + z*tx - x*tz, vz + w*tz + x*ty - y*tx


def _offset(v: Sequence[float], origin: Sequence[float]) -> Vec:
    return v[0] + origin[0], v[1] + origin[1], v[2] + origin[2]


def _difference(v: Sequence[float], origin: Sequence[float]) -> Vec:
    return v[0] - origin[0], v[1] - origin[1], v[2] - origin[2]


def _bounds(points: Sequence[Vec]) -> Bounds:
    x, y, z = zip(*points)
    return min(x), min(y), min(z), max(x), max(y), max(z)


def _corners(bounds: Sequence[float]):
    return product(*zip(bounds[:3], bounds[3:]))


def point_in_actor_frame(point: Sequence[float], pose: Sequence[float]) -> Vec:
    """Transform an ENU position to local actor coordinates for comparing with its bounds."""
    actor = _pose(pose)
    if actor is None:
        raise ValueError('actor pose must be a finite 7-vector with non-zero quaternion')
    return _rotate(_difference(point, actor), actor[3:], inverse=True)


def _pose(value: Sequence[float] | None) -> Pose | None:
    if value is None or len(value) != 7 or not all(isfinite(v) for v in value):
        return None
    length = hypot(*value[3:])
    return (*value[:3], *(v / length for v in value[3:])) if length else None


def camera_pose(poses: Mapping[str, Sequence[float]]) -> Pose | None:
    pose = poses.get('pitch_link')
    if pose is None:
        pose = next((v for name, v in poses.items() if name.endswith('::gimbal::pitch_link')), None)
    return _pose(pose)


def project_box(camera_pose: Sequence[float], actor_pose: Sequence[float], bounds: Sequence[float],
                camera: Camera) -> Box | None:
    """Project an oriented model-local box from the camera link pose; clip to near plane and frame."""
    link = _pose(camera_pose)
    actor = _pose(actor_pose)
    if link is None or actor is None or len(bounds) != 6:
        return None
    sensor_q = _quaternion(camera.sensor_rpy)
    local = []
    for corner in _corners(bounds):
        world = _offset(_rotate(corner, actor[3:]), actor)
        in_link = _rotate(_difference(world, link), link[3:], inverse=True)
        local.append(_rotate(_difference(in_link, camera.sensor_xyz), sensor_q, inverse=True))
    projected = [v for v in local if v[0] >= camera.near]
    # The camera looks along +X, with +Y left and +Z up. Clip near-plane edges
    # rather than dropping corners behind the lens, which shrinks partial boxes.
    for i, start in enumerate(local):
        for bit in (1, 2, 4):
            j = i ^ bit
            if j <= i:
                continue
            end = local[j]
            if (start[0] < camera.near) == (end[0] < camera.near):
                continue
            t = (camera.near - start[0]) / (end[0] - start[0])
            projected.append((camera.near, *(start[k] + t*(end[k]-start[k]) for k in (1, 2))))
    if not projected:
        return None
    focal = camera.width / (2 * tan(camera.hfov / 2))
    px = [camera.width/2 - focal * y/x for x, y, _ in projected]
    py = [camera.height/2 - focal * z/x for x, _, z in projected]
    x1, y1, x2, y2 = max(0., min(px)), max(0., min(py)), min(camera.width, max(px)), min(camera.height, max(py))
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    def area(box):
        return max(0., box[2]-box[0]) * max(0., box[3]-box[1])

    intersection = area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    union = area(a) + area(b) - intersection
    return intersection / union if union else 0.


def match_track(box: Sequence[float] | None, projections: Mapping[str, Box | None] | None) -> str:
    """Return the unique projected match, 'ambiguous', or 'missing_evidence'.

    A None projection means a *known* invisible actor, while a None mapping means an incomplete join.
    """
    if box is None or len(box) != 4 or not all(isfinite(x) for x in box) or projections is None:
        return 'missing_evidence'
    ranked = sorted(((iou(box, expected), name) for name, expected in projections.items() if expected), reverse=True)
    if not ranked:
        return 'ambiguous'
    best, name = ranked[0]
    second = ranked[1][0] if len(ranked) > 1 else 0.
    return name if best >= .30 and best - second >= .10 else 'ambiguous'


def heading_deg(pose: Sequence[float]) -> float:
    """Convert body orientation (+X forward, ENU) to compass heading."""
    east, north, _ = _rotate((1., 0., 0.), pose[3:])
    return degrees(atan2(east, north)) % 360.
