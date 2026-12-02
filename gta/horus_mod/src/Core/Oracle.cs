using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;

namespace HorusGta
{
    /// <summary>What the oracle reports an entity as (README "Oracle").</summary>
    public enum OracleClass { Person, Vehicle, Animal, Object }

    /// <summary>[oracle] in HorusGta.ini (README "Oracle").</summary>
    public struct OracleSettings
    {
        /// <summary>Scan the drone camera's view and send one datagram per drone tick.</summary>
        public bool Enabled;
        /// <summary>UDP destination of the detection datagrams (IPv4 host and port).</summary>
        public string Host;
        public int Port;
        /// <summary>Entities farther than this from the camera are not reported (m).</summary>
        public double RangeM;
        /// <summary>At most this many detections per frame, nearest first.</summary>
        public int MaxObjects;
        /// <summary>Report an entity only when a ray from it reaches the camera unblocked.</summary>
        public bool Occlusion;
        /// <summary>Draw each detection's ray toward the drone camera into the game (DRAW_LINE), so the captured frame shows it.</summary>
        public bool DrawRays;
        public bool People, Vehicles, Animals, Objects;

        public string Target => Host + ":" + Port.ToString(CultureInfo.InvariantCulture);

        public bool Wants(OracleClass c) =>
            c == OracleClass.Person ? People : c == OracleClass.Vehicle ? Vehicles : c == OracleClass.Animal ? Animals : Objects;
    }

    /// <summary>Pixel box (x1, y1) top-left to (x2, y2) bottom-right in the captured frame.</summary>
    public struct PixelBox
    {
        public double X1, Y1, X2, Y2;
    }

    /// <summary>
    /// The drone camera as GTA renders it: pose (rotation order 2, local +X right, +Y forward, +Z up)
    /// and the vertical FOV given to SET_CAM_FOV; the horizontal one follows from the frame's aspect.
    /// </summary>
    public readonly struct OracleCamera
    {
        /// <summary>Points closer than this in front of the eye are clipped (m).</summary>
        public const double NearM = 0.05;
        public readonly Vec3 Eye, Right, Forward, Up;
        public readonly double TanHalfH, TanHalfV;
        public readonly int Width, Height;

        public OracleCamera(Vec3 eye, Vec3 right, Vec3 forward, Vec3 up, double vfovDeg, int width, int height)
        {
            Eye = eye; Right = right; Forward = forward; Up = up;
            Width = width; Height = height;
            TanHalfV = Math.Tan(vfovDeg * Math.PI / 360.0);
            TanHalfH = TanHalfV * width / height;
        }

        public static OracleCamera From(GtaCameraPose pose, int width, int height)
        {
            var q = BenchQuaternion.Camera(pose);
            return new OracleCamera(new Vec3(pose.X, pose.Y, pose.Z),
                Rotate(q, new Vec3(1, 0, 0)), Rotate(q, new Vec3(0, 1, 0)), Rotate(q, new Vec3(0, 0, 1)),
                pose.VfovDeg, width, height);
        }

        static Vec3 Rotate(BenchQuaternion q, Vec3 v)
        {
            var u = new Vec3(q.X, q.Y, q.Z);
            Vec3 t = Vec3.Cross(u, v) * 2;
            return v + t * q.W + Vec3.Cross(u, t);
        }

        /// <summary>World point to camera axes (right, forward, up).</summary>
        public Vec3 ToCamera(Vec3 world)
        {
            Vec3 d = world - Eye;
            return new Vec3(Vec3.Dot(d, Right), Vec3.Dot(d, Forward), Vec3.Dot(d, Up));
        }

        /// <summary>Camera-axes point (in front of the near plane) to frame pixels.</summary>
        public void Pixel(Vec3 c, out double px, out double py)
        {
            px = (0.5 + 0.5 * c.X / (c.Y * TanHalfH)) * Width;
            py = (0.5 - 0.5 * c.Z / (c.Y * TanHalfV)) * Height;
        }

        /// <summary>
        /// The pixel box of a world-space box given by its 8 corners (corner i has bit 0 = max x,
        /// bit 1 = max y, bit 2 = max z of the entity's model box), clipped to the near plane and to
        /// the frame. False when nothing of it lies in the render area.
        /// </summary>
        public bool TryBox(Vec3[] corners, out PixelBox box)
        {
            box = default;
            double x1 = double.PositiveInfinity, y1 = double.PositiveInfinity, x2 = double.NegativeInfinity, y2 = double.NegativeInfinity;
            var cam = new Vec3[8];
            for (int i = 0; i < 8; i++) cam[i] = ToCamera(corners[i]);
            bool any = false;
            for (int i = 0; i < 8; i++)
            {
                if (cam[i].Y >= NearM) { Add(cam[i], ref x1, ref y1, ref x2, ref y2); any = true; }
                // The 12 edges: each corner to the ones differing in one bit; points where an edge crosses the near plane.
                for (int bit = 1; bit < 8; bit <<= 1)
                {
                    int j = i | bit;
                    if (j == i) continue;
                    double a = cam[i].Y - NearM, b = cam[j].Y - NearM;
                    if ((a < 0) == (b < 0)) continue;
                    double t = a / (a - b);
                    Add(cam[i] + (cam[j] - cam[i]) * t, ref x1, ref y1, ref x2, ref y2);
                }
            }
            if (!any) return false;
            x1 = Math.Max(x1, 0); y1 = Math.Max(y1, 0);
            x2 = Math.Min(x2, Width); y2 = Math.Min(y2, Height);
            if (!(x2 > x1) || !(y2 > y1)) return false;
            box = new PixelBox { X1 = x1, Y1 = y1, X2 = x2, Y2 = y2 };
            return true;
        }

        void Add(Vec3 c, ref double x1, ref double y1, ref double x2, ref double y2)
        {
            Pixel(new Vec3(c.X, Math.Max(c.Y, NearM), c.Z), out double px, out double py);
            x1 = Math.Min(x1, px); y1 = Math.Min(y1, py);
            x2 = Math.Max(x2, px); y2 = Math.Max(y2, py);
        }

        /// <summary>
        /// Where the drawn rays end: just in front of the eye at the bottom centre of the frame (a
        /// line to the eye itself would project to a single point).
        /// </summary>
        public Vec3 RayAnchor(double aheadM = 0.5) => Eye + Forward * aheadM - Up * (aheadM * TanHalfV * 0.98);
    }

    /// <summary>An entity near the camera: its handle, class, model and model box in the world.</summary>
    public struct OracleEntity
    {
        public int Id;
        public OracleClass Class;
        public uint Model;
        /// <summary>Entity position and its local axes (right, forward, up) in the world.</summary>
        public Vec3 Position, Right, Forward, Up;
        /// <summary>GET_MODEL_DIMENSIONS: model box corners in the entity's axes.</summary>
        public Vec3 Min, Max;

        public Vec3 World(double x, double y, double z) => Position + Right * x + Forward * y + Up * z;

        public Vec3[] Corners()
        {
            var c = new Vec3[8];
            for (int i = 0; i < 8; i++)
                c[i] = World((i & 1) != 0 ? Max.X : Min.X, (i & 2) != 0 ? Max.Y : Min.Y, (i & 4) != 0 ? Max.Z : Min.Z);
            return c;
        }

        /// <summary>Where the visibility rays start: the box centre, then up and down its middle.</summary>
        public Vec3 Sample(int i)
        {
            double cx = (Min.X + Max.X) / 2, cy = (Min.Y + Max.Y) / 2, h = Max.Z - Min.Z;
            double z = i == 0 ? Min.Z + 0.5 * h : i == 1 ? Min.Z + 0.85 * h : Min.Z + 0.15 * h;
            return World(cx, cy, z);
        }
    }

    /// <summary>A world ray's first hit: the entity handle (0 = the map) and where.</summary>
    public struct OracleHit
    {
        public int Entity;
        public Vec3 Position;
    }

    /// <summary>One detection: what, where in the frame, how far, and the ray that reached the camera.</summary>
    public struct OracleDetection
    {
        public int Id;
        public OracleClass Class;
        public uint Model;
        public PixelBox Box;
        public double DistanceM;
        /// <summary>World point the ray toward the camera starts from.</summary>
        public Vec3 RayFrom;
    }

    /// <summary>
    /// Game-truth detection (README "Oracle"): an entity is detected when it is within range, its
    /// model box lands in the render area, and (with occlusion on) a ray from it reaches the
    /// camera without hitting anything else.
    /// </summary>
    public static class OracleScan
    {
        public const int Samples = 3;
        /// <summary>A hit this close before the ray's end counts as reaching it (m).</summary>
        const double EndToleranceM = 0.3;

        /// <summary>
        /// Detections among <paramref name="entities"/>, nearest first, at most
        /// <see cref="OracleSettings.MaxObjects"/>. <paramref name="ray"/> casts from the camera to a
        /// point (null = nothing hit); at most two candidates per reported object are ray-tested.
        /// </summary>
        public static List<OracleDetection> Run(OracleCamera camera, IList<OracleEntity> entities, OracleSettings settings,
            Func<Vec3, Vec3, OracleHit?> ray)
        {
            var near = new List<(double D, int I)>();
            double range2 = settings.RangeM * settings.RangeM;
            for (int i = 0; i < entities.Count; i++)
            {
                var e = entities[i];
                if (!settings.Wants(e.Class)) continue;
                Vec3 d = e.Sample(0) - camera.Eye;
                double d2 = Vec3.Dot(d, d);
                if (d2 <= range2) near.Add((d2, i));
            }
            near.Sort((a, b) => a.D.CompareTo(b.D));
            var found = new List<OracleDetection>();
            int tested = 0;
            foreach (var (d2, i) in near)
            {
                if (found.Count >= settings.MaxObjects || tested >= 2 * settings.MaxObjects) break;
                var e = entities[i];
                if (!camera.TryBox(e.Corners(), out PixelBox box)) continue;
                tested++;
                Vec3? from = settings.Occlusion ? Reaches(camera, e, ray) : e.Sample(0);
                if (!from.HasValue) continue;
                found.Add(new OracleDetection { Id = e.Id, Class = e.Class, Model = e.Model, Box = box, DistanceM = Math.Sqrt(d2), RayFrom = from.Value });
            }
            return found;
        }

        /// <summary>The first sample point whose ray reaches the camera, or null when all are blocked.</summary>
        static Vec3? Reaches(OracleCamera camera, OracleEntity e, Func<Vec3, Vec3, OracleHit?> ray)
        {
            for (int s = 0; s < Samples; s++)
            {
                Vec3 p = e.Sample(s);
                OracleHit? hit = ray(camera.Eye, p);
                if (!hit.HasValue || hit.Value.Entity == e.Id || (hit.Value.Position - camera.Eye).Length >= (p - camera.Eye).Length - EndToleranceM)
                    return p;
            }
            return null;
        }

        public static string ClassName(OracleClass c) =>
            c == OracleClass.Person ? "person" : c == OracleClass.Vehicle ? "vehicle" : c == OracleClass.Animal ? "animal" : "object";
    }

    /// <summary>
    /// The detection datagram (README "Oracle"): one UTF-8 JSON object per drone tick,
    /// {"v":1,"game_frame":..,"pose_seq":..,"width":..,"height":..,"objects":[{"id":..,"class":..,
    /// "model":..,"bbox":[x1,y1,x2,y2],"distance_m":..}]}; game_frame and pose_seq are the values
    /// the camera block gives the same frame, bbox is in pixels of a width x height frame. At most
    /// 256 objects of about 130 bytes each keep it well inside one UDP datagram.
    /// </summary>
    public static class OracleProtocol
    {
        public const int Version = 1;

        public static byte[] Encode(StringBuilder b, ulong gameFrame, ulong poseSeq, int width, int height, IList<OracleDetection> found)
        {
            b.Clear().Append("{\"v\":").Append(Version)
                .Append(",\"game_frame\":").Append(gameFrame.ToString(CultureInfo.InvariantCulture))
                .Append(",\"pose_seq\":").Append(poseSeq.ToString(CultureInfo.InvariantCulture))
                .Append(",\"width\":").Append(width.ToString(CultureInfo.InvariantCulture))
                .Append(",\"height\":").Append(height.ToString(CultureInfo.InvariantCulture))
                .Append(",\"objects\":[");
            for (int i = 0; i < found.Count; i++)
            {
                var d = found[i];
                if (i > 0) b.Append(',');
                b.Append("{\"id\":").Append(d.Id.ToString(CultureInfo.InvariantCulture))
                    .Append(",\"class\":\"").Append(OracleScan.ClassName(d.Class))
                    .Append("\",\"model\":").Append(d.Model.ToString(CultureInfo.InvariantCulture))
                    .Append(",\"bbox\":[").Append(Px(d.Box.X1)).Append(',').Append(Px(d.Box.Y1)).Append(',')
                    .Append(Px(d.Box.X2)).Append(',').Append(Px(d.Box.Y2))
                    .Append("],\"distance_m\":").Append(Math.Round(d.DistanceM, 2).ToString("0.##", CultureInfo.InvariantCulture))
                    .Append('}');
            }
            return Encoding.UTF8.GetBytes(b.Append("]}").ToString());
        }

        static string Px(double v) => Math.Round(v, 1).ToString("0.#", CultureInfo.InvariantCulture);
    }
}
