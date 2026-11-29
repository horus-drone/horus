using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;

namespace HorusGta
{
    internal readonly struct BenchQuaternion
    {
        public readonly double X, Y, Z, W;
        public BenchQuaternion(double x, double y, double z, double w) { X = x; Y = y; Z = z; W = w; }

        public static BenchQuaternion operator *(BenchQuaternion a, BenchQuaternion b) => new BenchQuaternion(
            a.W * b.X + a.X * b.W + a.Y * b.Z - a.Z * b.Y,
            a.W * b.Y - a.X * b.Z + a.Y * b.W + a.Z * b.X,
            a.W * b.Z + a.X * b.Y - a.Y * b.X + a.Z * b.W,
            a.W * b.W - a.X * b.X - a.Y * b.Y - a.Z * b.Z);

        public BenchQuaternion Normalized()
        {
            double length2 = X * X + Y * Y + Z * Z + W * W;
            if (!(length2 > 0) || double.IsInfinity(length2)) throw new InvalidOperationException("invalid GTA quaternion");
            double s = 1 / Math.Sqrt(length2);
            return new BenchQuaternion(X * s, Y * s, Z * s, W * s);
        }

        public static BenchQuaternion Camera(GtaCameraPose pose)
        {
            // SET_CAM_ROT order 2 is YXZ: the roll (Y) acts first, then pitch (X), then heading (Z).
            const double HalfRad = Math.PI / 360;
            double pitch = pose.RotX * HalfRad, roll = pose.RotY * HalfRad, heading = pose.RotZ * HalfRad;
            return new BenchQuaternion(0, 0, Math.Sin(heading), Math.Cos(heading))
                * new BenchQuaternion(Math.Sin(pitch), 0, 0, Math.Cos(pitch))
                * new BenchQuaternion(0, Math.Sin(roll), 0, Math.Cos(roll));
        }
    }

    internal readonly struct BenchFrame
    {
        readonly Vec3 origin;
        readonly double sin, cos;
        readonly BenchQuaternion worldToEnu;
        static readonly BenchQuaternion ForwardToGta = new BenchQuaternion(0, 0, Math.Sqrt(0.5), Math.Sqrt(0.5));

        public BenchFrame(Origin o, double groundZ)
        {
            origin = new Vec3(o.X, o.Y, groundZ);
            double h = o.HeadingDeg * Math.PI / 180;
            sin = Math.Sin(h); cos = Math.Cos(h);
            worldToEnu = new BenchQuaternion(0, 0, -Math.Sin(h / 2), Math.Cos(h / 2));
        }

        // Inverse of PoseMapping.NedToGta, with ENU rather than NED ordering and signs.
        public Vec3 Position(Vec3 world)
        {
            Vec3 p = world - origin;
            return new Vec3(cos * p.X + sin * p.Y, cos * p.Y - sin * p.X, p.Z);
        }

        // GTA local axes are (right, forward, up); the pose consumer expects (forward, left, up).
        public BenchQuaternion Orientation(BenchQuaternion gta) => (worldToEnu * gta * ForwardToGta).Normalized();

        public static (Vec3 Min, Vec3 Max) Bounds(Vec3 min, Vec3 max) =>
            (new Vec3(min.Y, -max.X, min.Z), new Vec3(max.Y, -min.X, max.Z));
    }

    internal sealed class BenchCadence
    {
        double lastPose = double.NegativeInfinity;
        double lastWall = double.NegativeInfinity;

        // Drop missed samples rather than duplicating the last pose to catch up after a stall.
        public bool PoseDue(double sim) => Due(sim, 0.1, ref lastPose);
        public bool WallDue(double now) => Due(now, 1.0, ref lastWall);

        static bool Due(double t, double interval, ref double last)
        {
            if (t - last < interval - 1e-9) return false;
            last = t;
            return true;
        }
    }

    internal sealed class BenchContactHistory
    {
        readonly List<Entry> recent = new List<Entry>();
        readonly struct Entry
        {
            public readonly double Sim;
            public readonly Contact Hit;
            public readonly bool Hard;
            public Entry(double sim, Contact hit, bool hard) { Sim = sim; Hit = hit; Hard = hard; }
        }

        public bool ShouldWrite(double sim, Contact hit, double speedIn)
        {
            // Keep separate ground/map and hard/soft ground contacts. A hard landing or a wall hit
            // must not be hidden by a nearby preceding resting contact.
            bool ground = hit.Entity == 0 && hit.Normal.Z >= BenchTruth.GroundNormalZ;
            bool hard = ground && speedIn > 1.0;
            int expired = 0;
            while (expired < recent.Count && sim - recent[expired].Sim > 1) expired++;
            if (expired != 0) recent.RemoveRange(0, expired);
            foreach (var prior in recent)
            {
                if (prior.Hit.Entity != hit.Entity || prior.Hard != hard) continue;
                if (hit.Entity == 0 && ground != (prior.Hit.Normal.Z >= BenchTruth.GroundNormalZ)) continue;
                var d = hit.Position - prior.Hit.Position;
                if (Vec3.Dot(d, d) <= 1) return false;
            }
            recent.Add(new Entry(sim, hit, hard));
            return true;
        }
    }

    internal static class BenchTruth
    {
        public const double GroundNormalZ = 0.7;
        public const string DroneName = "horus_iris", CameraName = "pitch_link";

        // Entity types are GET_ENTITY_TYPE's ped=1/vehicle=2/object=3; map has no entity handle.
        public static string Collision(bool map, int type, string model, double normalZ) => map
            ? (normalZ >= GroundNormalZ ? "ground" : "map")
            : (type == 1 ? "ped:" : type == 2 ? "vehicle:" : "object:") + model;

        static string Wall(DateTime utc) => utc.ToUniversalTime().ToString("O", CultureInfo.InvariantCulture);
        public static string Clock(double sim, DateTime utc) => $"{{\"wall_utc\":\"{Wall(utc)}\",\"sim_s\":{MiniJson.Number(sim)}}}";
        public static string Alive(DateTime utc) => $"{{\"wall_utc\":\"{Wall(utc)}\"}}";
        public static string Contact(double sim, DateTime utc, string collision, Vec3 position, double speedIn) =>
            $"{{\"sim_s\":{MiniJson.Number(sim)},\"wall_utc\":\"{Wall(utc)}\",\"other_collision\":{MiniJson.Quote(collision)}," +
            $"\"position\":[{Triple(position)}],\"speed_in_mps\":{MiniJson.Number(speedIn)}}}";

        public static StringBuilder BeginPoses(StringBuilder b, double sim) => b.Clear()
            .Append("{\"sim_s\":").Append(MiniJson.Number(sim)).Append(",\"poses\":{");

        public static void AppendPose(StringBuilder b, string name, BenchFrame frame, Vec3 world, BenchQuaternion gta)
        {
            if (b[b.Length - 1] != '{') b.Append(',');
            Vec3 p = frame.Position(world);
            BenchQuaternion q = frame.Orientation(gta);
            b.Append(MiniJson.Quote(name)).Append(":[");
            AppendTriple(b, p);
            b.Append(',').Append(MiniJson.Number(q.X)).Append(',').Append(MiniJson.Number(q.Y)).Append(',')
                .Append(MiniJson.Number(q.Z)).Append(',').Append(MiniJson.Number(q.W)).Append(']');
        }

        public static string FinishPoses(StringBuilder b) => b.Append("}}").ToString();
        public static string Actor(BenchActor actor, Vec3 min, Vec3 max) =>
            $"\"bounds_min\":[{Triple(min)}],\"bounds_max\":[{Triple(max)}],\"kind\":{MiniJson.Quote(actor.Kind)},\"model\":{MiniJson.Quote(actor.Model)}";

        static string Triple(Vec3 v) => $"{MiniJson.Number(v.X)},{MiniJson.Number(v.Y)},{MiniJson.Number(v.Z)}";
        static void AppendTriple(StringBuilder b, Vec3 v) => b.Append(MiniJson.Number(v.X)).Append(',')
            .Append(MiniJson.Number(v.Y)).Append(',').Append(MiniJson.Number(v.Z));
    }
}
