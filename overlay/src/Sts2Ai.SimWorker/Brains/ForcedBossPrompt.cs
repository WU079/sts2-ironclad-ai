namespace Sts2Ai.SimWorker.Brains;

internal sealed record ForcedBossPrompt(string ObsHash, int Round, IReadOnlyList<int> Picks);
