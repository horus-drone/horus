using System;
using System.IO;
using System.Text;

namespace HorusGta
{
    internal sealed class BenchFiles : IDisposable
    {
        static readonly Encoding Utf8 = new UTF8Encoding(false);
        public readonly StreamWriter Clock, Poses, Contacts, Alive;

        public BenchFiles(string directory)
        {
            Directory.CreateDirectory(directory);
            try
            {
                Clock = Open(directory, "clock");
                Poses = Open(directory, "groundtruth");
                Contacts = Open(directory, "contacts");
                Alive = Open(directory, "recorder_alive");
            }
            catch { Dispose(); throw; }
        }

        static StreamWriter Open(string directory, string name) => new StreamWriter(
            new FileStream(Path.Combine(directory, name + ".jsonl"), FileMode.Create, FileAccess.Write, FileShare.Read), Utf8)
            { AutoFlush = true, NewLine = "\n" };

        public static void WriteJson(string path, string json) => SurveyTile.WriteAtomic(path, Utf8.GetBytes(json + "\n"));

        public void Dispose()
        {
            try { Clock?.Dispose(); }
            finally
            {
                try { Poses?.Dispose(); }
                finally
                {
                    try { Contacts?.Dispose(); }
                    finally { Alive?.Dispose(); }
                }
            }
        }
    }
}
