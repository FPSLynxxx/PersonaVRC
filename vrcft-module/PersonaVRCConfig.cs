using System.Text.Json;

namespace PersonaVRC.VRCFT;

public sealed class PersonaVRCConfig
{
    public int ListenPort { get; set; } = 9095;
    public int HoldMs { get; set; } = 50;
    public int DecayMs { get; set; } = 150;
    public bool InvertEyeX { get; set; } = false;
    public bool InvertEyeY { get; set; } = false;
    public int StatsLogIntervalSeconds { get; set; } = 10;

    private static readonly JsonSerializerOptions SerializerOptions = new()
    {
        WriteIndented = true,
        PropertyNameCaseInsensitive = true
    };

    public static PersonaVRCConfig LoadOrCreate(string assemblyDirectory)
    {
        var path = Path.Combine(assemblyDirectory, "PersonaVRCConfig.json");
        try
        {
            if (File.Exists(path))
            {
                var json = File.ReadAllText(path);
                var parsed = JsonSerializer.Deserialize<PersonaVRCConfig>(json, SerializerOptions);
                if (parsed is not null)
                {
                    return parsed;
                }
            }
        }
        catch
        {
            // Fall back to defaults on corrupt config
        }

        var defaults = new PersonaVRCConfig();
        try
        {
            File.WriteAllText(path, JsonSerializer.Serialize(defaults, SerializerOptions));
        }
        catch
        {
            // Ignore write errors in read-only directories
        }
        return defaults;
    }
}
