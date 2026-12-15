using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace Sts2Ai.SimWorker.Brains;

/// <summary>Scores the nearby first plays from the three-step search in one CPU batch.</summary>
internal sealed class CombatScoreNet : IDisposable
{
    public const int FeatureCount = 32;
    private readonly InferenceSession _session;
    public string Name { get; }

    public CombatScoreNet(string path)
    {
        Name = Path.GetFileNameWithoutExtension(path);
        using var options = new SessionOptions { IntraOpNumThreads = 1, InterOpNumThreads = 1 };
        _session = new InferenceSession(path, options);
    }

    public float[] Score(float[][] features)
    {
        var input = new DenseTensor<float>([features.Length, FeatureCount]);
        for (int i = 0; i < features.Length; i++)
            features[i].AsSpan().CopyTo(input.Buffer.Span.Slice(i * FeatureCount, FeatureCount));
        using var results = _session.Run([NamedOnnxValue.CreateFromTensor("features", input)]);
        var scores = results[0].AsEnumerable<float>().ToArray();
        if (scores.Length != features.Length || scores.Any(score => !float.IsFinite(score)))
            throw new InvalidDataException("Combat scorer must return one finite score per candidate.");
        return scores;
    }

    public void Dispose() => _session.Dispose();
}
