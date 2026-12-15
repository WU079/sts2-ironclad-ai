using Sts2Ai.Brain;
using Sts2Ai.Protocol;

namespace Sts2Ai.SimWorker.Brains;

internal sealed record ForcedMapChoice(string ObsHash, MacroAction Action);

/// <summary>Replays one legal map choice at a recorded observation.</summary>
internal sealed class MapBranchPolicy(IMacroPolicy policy, ForcedMapChoice branch) : IMacroPolicy
{
    private bool _played;

    public MacroAnswer Choose(MacroDecision decision)
    {
        var answer = policy.Choose(decision);
        if (_played || decision.Surface != Surfaces.Map || DecisionRequest.HashOf(decision.Observation) != branch.ObsHash)
            return answer;
        if (branch.Action.Verb != MacroAction.Map || !decision.Legal.Contains(branch.Action))
            throw new InvalidDataException($"Map branch action {branch.Action} is illegal at {branch.ObsHash}");
        _played = true;
        return answer with { Action = branch.Action, Scored = [] };
    }

    public IReadOnlyList<MacroAction> Plan(MacroDecision decision, MacroAction action) => policy.Plan(decision, action);

    public void Played(ulong state) => policy.Played(state);
}
