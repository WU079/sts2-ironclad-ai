using Sts2Ai.Brain;
using Sts2Ai.Harness;
using Sts2Ai.Protocol;

namespace Sts2Ai.SimWorker.Brains;

internal sealed record ForcedInsatiablePlay(string ObsHash, string Action, string? CompareTo = null);

/// <summary>Runs a local boss intervention while retaining the same policy before and after the fight.</summary>
internal static class InsatiableCombat
{
    public static bool Matches(CombatObservation obs) => obs.Act == 1 && obs.Encounter == "THE_INSATIABLE_BOSS";

    public static CombatRoute With(CombatRoute normal, CombatRoute? alternate, ForcedInsatiablePlay? branch, InsatiableRanker? ranker)
    {
        bool branched = false;
        return normal with { Decide = (decision, seed, clone, history) =>
        {
            var obs = decision.Observation;
            if (!Matches(obs)) return normal.Decide(decision, seed, clone, history);
            if (!branched && branch is { } forced && obs.Prompt is null && ProtocolJson.Hash(obs).ToString("x16") == forced.ObsHash)
            {
                var action = CombatAction.Parse(forced.Action);
                if (!decision.Legal.Contains(action))
                    throw new InvalidDataException($"Insatiable branch action {action} is illegal at {forced.ObsHash}");
                branched = true;
                if (forced.CompareTo is not { } compare) return new(action, [], []);
                var other = CombatAction.Parse(compare);
                if (action.Kind != CombatActionKind.PlayCard || other.Kind != CombatActionKind.PlayCard || !decision.Legal.Contains(other))
                    throw new InvalidDataException($"Invalid Insatiable comparison at {forced.ObsHash}");
                return new(action, [], [
                    new(action.ToString(), 0, 0, 0, Features: InsatiableRanker.Features(obs, action)),
                    new(other.ToString(), 0, 0, 0, Features: InsatiableRanker.Features(obs, other))]);
            }
            var result = (alternate ?? normal).Decide(decision, seed, clone, history);
            if (ranker is null) return result;
            var picked = ranker.Choose(decision, result.First);
            return picked == result.First ? result : new(picked, [], []);
        } };
    }
}
