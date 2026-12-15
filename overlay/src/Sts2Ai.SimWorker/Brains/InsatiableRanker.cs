using MegaCrit.Sts2.Core.Entities.Cards;
using Sts2Ai.Brain;
using Sts2Ai.Protocol;
using static Sts2Ai.SimWorker.Brains.TacticalCombat;

namespace Sts2Ai.SimWorker.Brains;

/// <summary>Scores expanded card candidates using differences learned from matched rollouts.</summary>
internal sealed record InsatiableRanker(IReadOnlyList<double> Weights, IReadOnlyList<string> Cards, double Margin)
{
    private static readonly string[] SpecialCards =
        ["FRANTIC_ESCAPE", "COLOSSUS", "PILLAGE", "STONE_ARMOR", "DEMON_FORM", "UNMOVABLE"];
    private const int FeatureCount = 13 + 6;

    public static InsatiableRanker Read(string path)
    {
        var model = ProtocolJson.Deserialize<InsatiableRanker>(File.ReadAllText(path));
        if (model.Weights.Count != FeatureCount || model.Weights.Any(w => !double.IsFinite(w)) ||
            !double.IsFinite(model.Margin) || model.Margin < 0 || model.Cards.Count == 0)
            throw new InvalidDataException("Invalid Insatiable ranker");
        return model;
    }

    public static float[] Features(CombatObservation obs, CombatAction action)
    {
        var card = obs.Hand.First(c => c.Uid == action.Card);
        var damage = Math.Max(0, Number(card, "Damage")) * Math.Max(1, Number(card, "HitCount"));
        var block = Math.Max(0, Number(card, "Block"));
        var threat = Math.Max(0, obs.Enemies.Where(e => e.Hp > 0).Sum(Incoming) - obs.Player.Block);
        var cost = card.XCost == true ? obs.Player.Energy : Math.Max(0, card.Cost.GetValueOrDefault());
        var urgent = Math.Min(1, threat / (double)Math.Max(1, obs.Player.Hp));
        float[] baseFeatures = [(float)(damage / 20), (float)(block / 20), (float)(Math.Min(block, threat) / 20),
            (float)(cost / 3.0), (float)(Number(card, "Cards") / 3), (float)(Number(card, "HpLoss") / 10),
            (float)(Number(card, "StrengthPower") / 3), (float)(Number(card, "DexterityPower") / 3),
            (float)(Number(card, "VulnerablePower") / 4), (float)(Number(card, "WeakPower") / 4),
            (float)(block / 20 * urgent), ModelOf(card)?.Type == CardType.Power ? 1f : 0f,
            ModelOf(card)?.Type == CardType.Power ? Math.Max(0, 1f - obs.Round / 8f) : 0f];
        return [.. baseFeatures, .. SpecialCards.Select(id => card.Id == id ? 1f : 0f)];
    }

    public CombatAction Choose(CombatDecision decision, CombatAction fallback)
    {
        if (fallback.Kind != CombatActionKind.PlayCard) return fallback;
        var obs = decision.Observation;
        double Score(CombatAction action) => Features(obs, action).Zip(Weights, (x, w) => x * w).Sum();
        var best = fallback;
        var bestScore = Score(fallback) + Margin;
        foreach (var action in decision.Legal)
        {
            if (action == fallback || action.Kind != CombatActionKind.PlayCard ||
                !Cards.Contains(obs.Hand.First(c => c.Uid == action.Card).Id)) continue;
            var score = Score(action);
            if (score <= bestScore) continue;
            best = action;
            bestScore = score;
        }
        return best;
    }
}
