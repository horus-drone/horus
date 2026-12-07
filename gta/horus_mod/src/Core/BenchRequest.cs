using System;
using System.Collections.Generic;
using System.Text.RegularExpressions;

namespace HorusGta
{
    internal readonly struct BenchOffset
    {
        public readonly double North, East;
        public BenchOffset(double north, double east) { North = north; East = east; }
    }

    internal readonly struct BenchComponent
    {
        public readonly int Id, Drawable, Texture;
        public BenchComponent(int id, int drawable, int texture) { Id = id; Drawable = drawable; Texture = texture; }
    }

    internal sealed class BenchActor
    {
        public readonly string Name, Kind, Model, Behavior;
        public readonly BenchOffset Offset;
        public readonly double HeadingDeg;
        public readonly BenchComponent[] Components;
        public readonly (int Primary, int Secondary)? Color;
        public readonly BenchOffset[] Route;
        public bool Moves => Behavior == "route" || Behavior == "wander";

        public BenchActor(string name, string kind, string model, string behavior, BenchOffset offset, double headingDeg,
            BenchComponent[] components, (int, int)? color, BenchOffset[] route)
        {
            Name = name; Kind = kind; Model = model; Behavior = behavior; Offset = offset; HeadingDeg = headingDeg;
            Components = components; Color = color; Route = route;
        }
    }

    /// <summary>Validated content of scripts\HorusGtaBench.request.json. Independent of the game.</summary>
    internal sealed class BenchRequest
    {
        public const int MaxActors = 32, MaxWaypoints = 64;
        static readonly Regex TrialId = new Regex(@"\A[A-Za-z0-9_.-]+\z", RegexOptions.CultureInvariant);
        static readonly Regex DeviceName = new Regex(@"\A(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|\z)", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);
        static readonly Regex ModelName = new Regex(@"\A[A-Za-z0-9_]+\z", RegexOptions.CultureInvariant);
        public readonly string Trial;
        public readonly Origin Origin;
        public readonly bool Controlled;
        public readonly float ClearRadiusM;
        public readonly BenchActor[] Actors;
        public readonly Scene? Scene;

        BenchRequest(string trial, Origin origin, bool controlled, float clearRadiusM, BenchActor[] actors, Scene? scene)
        {
            Trial = trial; Origin = origin; Controlled = controlled; ClearRadiusM = clearRadiusM; Actors = actors; Scene = scene;
        }

        public static bool TryParse(string text, out BenchRequest request, out string trial, out string error)
        {
            request = null; trial = null; error = null;
            try
            {
                var root = Obj(MiniJson.Parse(text), "request");
                if (root.TryGetValue("trial", out object id)) trial = id as string;
                if (trial == null || !TrialId.IsMatch(trial)) throw new FormatException("trial must match [A-Za-z0-9_.-]+");
                if (trial.Length > 240 || trial.EndsWith(".", StringComparison.Ordinal) || DeviceName.IsMatch(trial))
                    throw new FormatException("trial is not a safe Windows directory name");
                Keys(root, "request", "trial", "origin", "ambient", "clear_radius_m", "actors", "scene");
                var o = Obj(Need(root, "origin", "request"), "origin");
                Keys(o, "origin", "x", "y", "heading_deg", "z");
                object z = Need(o, "z", "origin");
                var origin = new Origin
                {
                    X = Number(Need(o, "x", "origin"), "origin.x"),
                    Y = Number(Need(o, "y", "origin"), "origin.y"),
                    Z = z == null ? (double?)null : Number(z, "origin.z"),
                    HeadingDeg = Heading(Need(o, "heading_deg", "origin"), "origin.heading_deg"),
                };
                string ambient = Choice(Need(root, "ambient", "request"), "ambient", "controlled", "live");
                double radius = Number(Need(root, "clear_radius_m", "request"), "clear_radius_m");
                if (radius < 0 || radius > 500) throw new FormatException("clear_radius_m must be in 0..500");
                var a = Array(Need(root, "actors", "request"), "actors");
                if (a.Count > MaxActors) throw new FormatException($"actors permits at most {MaxActors} entries");
                var actors = new BenchActor[a.Count];
                var names = new HashSet<string>(StringComparer.Ordinal) { "horus_iris", "pitch_link" };
                for (int i = 0; i < actors.Length; i++)
                {
                    actors[i] = ParseActor(a[i], i, origin);
                    if (!names.Add(actors[i].Name)) throw new FormatException($"actors[{i}].name is duplicate or reserved: {actors[i].Name}");
                }
                Scene? scene = null;
                if (root.TryGetValue("scene", out object sceneValue) && sceneValue != null)
                    scene = ParseScene(sceneValue);
                request = new BenchRequest(trial, origin, ambient == "controlled", (float)radius, actors, scene);
                return true;
            }
            catch (FormatException ex) { error = ex.Message; return false; }
        }

        static Scene ParseScene(object value)
        {
            var s = Obj(value, "scene");
            Keys(s, "scene", "weather", "hour", "freeze_time");
            string weather = null;
            if (s.TryGetValue("weather", out object w) && w != null)
            {
                string upper = Text(w, "scene.weather").ToUpperInvariant();
                if (System.Array.IndexOf(ModConfig.WeatherTypes, upper) < 0)
                    throw new FormatException($"scene.weather must be one of {string.Join(", ", ModConfig.WeatherTypes)}");
                weather = upper;
            }
            int? hour = null;
            if (s.TryGetValue("hour", out object h) && h != null)
                hour = Integer(h, 23, "scene.hour");
            bool freezeTime = false;
            if (s.TryGetValue("freeze_time", out object f) && f != null)
            {
                if (!(f is bool b)) throw new FormatException("scene.freeze_time must be a boolean");
                freezeTime = b;
            }
            return new Scene { Weather = weather, Hour = hour, FreezeTime = freezeTime };
        }

        static BenchActor ParseActor(object value, int index, Origin origin)
        {
            string p = $"actors[{index}]";
            var a = Obj(value, p);
            Keys(a, p, "name", "kind", "model", "n", "e", "heading_deg", "behavior", "route", "components", "color");
            string name = Text(Need(a, "name", p), p + ".name");
            string kind = Choice(Need(a, "kind", p), p + ".kind", "ped", "vehicle", "prop");
            string model = Text(Need(a, "model", p), p + ".model");
            if (!ModelName.IsMatch(model)) throw new FormatException(p + ".model must be a GTA model name");
            string behavior = Choice(Need(a, "behavior", p), p + ".behavior", "static", "idle", "route", "wander");
            if (kind == "prop" && (behavior == "route" || behavior == "wander"))
                throw new FormatException(p + ".behavior: props cannot move");
            var offset = Offset(Need(a, "n", p), Need(a, "e", p), origin, p);
            double heading = Heading(Need(a, "heading_deg", p), p + ".heading_deg");

            var route = System.Array.Empty<BenchOffset>();
            if (a.TryGetValue("route", out object routeValue))
            {
                if (behavior != "route") throw new FormatException(p + ".route requires route behavior");
                var points = Array(routeValue, p + ".route");
                if (points.Count == 0 || points.Count > MaxWaypoints)
                    throw new FormatException($"{p}.route requires 1..{MaxWaypoints} waypoints");
                route = new BenchOffset[points.Count];
                for (int i = 0; i < route.Length; i++)
                {
                    string path = $"{p}.route[{i}]";
                    var pair = Tuple(points[i], 2, path);
                    route[i] = Offset(pair[0], pair[1], origin, path);
                }
            }
            else if (behavior == "route") throw new FormatException(p + ".route is required for route behavior");

            var components = System.Array.Empty<BenchComponent>();
            if (a.TryGetValue("components", out object outfit))
            {
                if (kind != "ped") throw new FormatException(p + ".components is only allowed for peds");
                var rows = Array(outfit, p + ".components");
                if (rows.Count > 12) throw new FormatException(p + ".components permits at most 12 component slots");
                components = new BenchComponent[rows.Count];
                int used = 0;
                for (int i = 0; i < components.Length; i++)
                {
                    string path = $"{p}.components[{i}]";
                    var row = Tuple(rows[i], 3, path);
                    int id = Integer(row[0], 11, path + " component id");
                    if ((used & (1 << id)) != 0) throw new FormatException($"{path}: duplicate component slot {id}");
                    used |= 1 << id;
                    components[i] = new BenchComponent(id, Integer(row[1], int.MaxValue, path + " drawable"),
                        Integer(row[2], int.MaxValue, path + " texture"));
                }
            }
            (int, int)? color = null;
            if (a.TryGetValue("color", out object paint))
            {
                if (kind != "vehicle") throw new FormatException(p + ".color is only allowed for vehicles");
                var pair = Tuple(paint, 2, p + ".color");
                color = (Integer(pair[0], 255, p + ".color primary"), Integer(pair[1], 255, p + ".color secondary"));
            }
            return new BenchActor(name, kind, model, behavior, offset, heading, components, color, route);
        }

        static Dictionary<string, object> Obj(object value, string path) => value as Dictionary<string, object>
            ?? throw new FormatException(path + " must be an object");

        static List<object> Array(object value, string path) => value as List<object>
            ?? throw new FormatException(path + " must be an array");

        static List<object> Tuple(object value, int count, string path)
        {
            var items = Array(value, path);
            if (items.Count != count) throw new FormatException($"{path} must contain {count} values");
            return items;
        }

        static void Keys(Dictionary<string, object> obj, string path, params string[] keys)
        {
            foreach (string key in obj.Keys)
                if (System.Array.IndexOf(keys, key) < 0) throw new FormatException($"{path}: unknown key {key}");
        }

        static object Need(Dictionary<string, object> obj, string key, string path) => obj.TryGetValue(key, out object v)
            ? v : throw new FormatException($"{path}.{key} is required");

        static string Text(object value, string path)
        {
            if (!(value is string s) || string.IsNullOrWhiteSpace(s)) throw new FormatException(path + " must be a non-empty string");
            foreach (char c in s)
                if (char.IsControl(c)) throw new FormatException(path + " must not contain control characters");
            return s;
        }

        static string Choice(object value, string path, params string[] choices) => value is string s && System.Array.IndexOf(choices, s) >= 0
            ? s : throw new FormatException($"{path} must be one of {string.Join(", ", choices)}");

        static bool NativeFinite(double number) => Math.Abs(number) <= float.MaxValue;

        static double Number(object value, string path) => value is double d && NativeFinite(d)
            ? d : throw new FormatException(path + " must be a finite number representable by GTA");

        static double Heading(object value, string path) => PoseMapping.WrapDeg(Number(value, path));

        static int Integer(object value, int max, string path) => value is double d && d >= 0 && d <= max && Math.Floor(d) == d
            ? (int)d : throw new FormatException($"{path} must be an integer in 0..{max}");

        static BenchOffset Offset(object north, object east, Origin origin, string path)
        {
            double n = Number(north, path + ".n"), e = Number(east, path + ".e");
            PoseMapping.NedToGta(n, e, origin, out double x, out double y);
            if (!NativeFinite(x) || !NativeFinite(y)) throw new FormatException(path + " has out-of-range GTA coordinates");
            return new BenchOffset(n, e);
        }
    }
}
