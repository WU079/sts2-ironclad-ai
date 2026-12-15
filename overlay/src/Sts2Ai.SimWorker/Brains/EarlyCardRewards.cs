using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Models;
using Sts2Ai.Brain;
using Sts2Ai.Protocol;

namespace Sts2Ai.SimWorker.Brains;

/// <summary>A first-act Ironclad card-reward policy for controlled headless runs.</summary>
internal sealed class EarlyCardRewards(IMacroPolicy fallback) : IMacroPolicy
{
    private static readonly Lazy<HashSet<string>> AreaAttacks = new(() => ModelDb.AllCards
        .Where(card => card.Type == CardType.Attack && card.TargetType == TargetType.AllEnemies)
        .Select(card => card.Id.Entry)
        .ToHashSet(StringComparer.Ordinal));

    public MacroAnswer Choose(MacroDecision decision)
    {
        var original = fallback.Choose(decision);
        var observation = decision.Observation;
        var run = observation.Run;
        if (run.Act != 0 || run.Character != "IRONCLAD") return original;

        if (observation.Screen is RewardsScreen rewards && original.Action == MacroAction.RewardsDone)
        {
            var best = rewards.Rewards
                .Where(reward => reward.Kind == "card" && reward.Cards is { Count: > 0 })
                .Select(reward => (Action: MacroAction.Of(MacroAction.Reward, reward.Index),
                    Score: reward.Cards!.Max(card => Score(card, run.Deck))))
                .Where(reward => reward.Score > 0 && decision.Legal.Contains(reward.Action))
                .OrderByDescending(reward => reward.Score)
                .FirstOrDefault();
            if (best.Score > 0) return new(best.Action);
        }

        if (observation.Screen is CardRewardScreen rewardScreen)
        {
            var best = decision.Legal.Where(a => a.Verb == MacroAction.Card)
                .Select(action => (Action: action, Score: Score(rewardScreen.Cards[action.Index], run.Deck)))
                .OrderByDescending(option => option.Score)
                .FirstOrDefault();
            if (best.Score > 0) return new(best.Action);
        }

        return original;
    }

    public IReadOnlyList<MacroAction> Plan(MacroDecision decision, MacroAction action) => fallback.Plan(decision, action);

    private static decimal Score(CardView card, IReadOnlyList<CardView> deck)
    {
        var damage = Number(card, "Damage");
        var block = Number(card, "Block");
        if (damage <= 0 && block <= 0) return 0;

        var energy = card.XCost == true ? 2 : Math.Max(0, card.Cost.GetValueOrDefault());
        if (card.XCost == true) damage *= energy;
        var area = AreaAttacks.Value.Contains(card.Id);
        bool fillsAreaGap = area && !deck.Any(held => AreaAttacks.Value.Contains(held.Id));
        bool fillsDamageGap = damage >= 7 && deck.Count(held => held.Id != "BASH" && Number(held, "Damage") >= 7) < 2;
        bool fillsBlockGap = block >= 7 && !deck.Any(held => Number(held, "Block") >= 7);
        int copies = deck.Count(held => held.Id == card.Id);

        return damage * (area ? 1.4m : 1m) + block * 0.85m - 6m * Math.Max(1, energy)
            + (fillsAreaGap ? 2m : 0m) + (fillsDamageGap ? 1.5m : 0m) + (fillsBlockGap ? 2m : 0m)
            - 2m * copies - 0.5m * Math.Max(0, deck.Count - 14);
    }

    private static decimal Number(CardView card, string name) => card.Vars?.GetValueOrDefault(name) ?? 0;
}
