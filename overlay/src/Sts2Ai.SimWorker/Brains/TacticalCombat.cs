using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Models;
using Sts2Ai.Brain;
using Sts2Ai.Protocol;

namespace Sts2Ai.SimWorker.Brains;

/// <summary>Ranks legal plays using the current hand, visible enemy intents and simple damage estimates.</summary>
internal sealed class TacticalCombat(bool expandedPotions = false, bool lookahead = false, BossPotionBranch? potionBranch = null,
    CombatScoreNet? scorer = null, bool combatSamples = false, double scorerBand = 8, double scorerMargin = 0,
    ForcedBossPrompt? promptBranch = null, string? bossPromptScore = null, int secondBossDepth = ShortCombatLookahead.DefaultDepth) : ICombatPolicy
{
    private static readonly Lazy<Dictionary<string, CardModel>> Cards = new(() => ModelDb.AllCards
        .ToDictionary(card => card.Id.Entry, StringComparer.Ordinal));
    private static readonly Lazy<Dictionary<string, PotionModel>> Potions = new(() => ModelDb.AllPotions
        .ToDictionary(potion => potion.Id.Entry, StringComparer.Ordinal));
    private bool _promptBranchPlayed;

    public CombatAction Choose(CombatDecision decision) => Choose(decision, 0, out _);

    public CombatDecisionResult Decide(CombatDecision decision, ulong seed)
    {
        if (decision.Observation is { Prompt: { } prompt } observation)
        {
            if (!_promptBranchPlayed && promptBranch is { } branch && observation.Act == 1 && observation.Room == "Boss"
                && observation.Round == branch.Round && ProtocolJson.Hash(prompt).ToString("x16") == branch.ObsHash)
            {
                if (!prompt.Accepts(branch.Picks))
                    throw new InvalidDataException($"Illegal picks for boss prompt {branch.ObsHash}");
                _promptBranchPlayed = true;
                return new(CombatAction.Pick(branch.Picks), [], []);
            }
            var fallback = FirstPicks.Of(prompt);
            if (bossPromptScore is not null && RankedBossPrompt(observation, prompt) is { } proposed && proposed.Action != fallback)
                return new(bossPromptScore == "play" ? proposed.Action : fallback, [],
                    [new Candidate(proposed.Action.ToString(), (float)proposed.Score, 0, 0)]);
            return new(fallback, [], []);
        }
        var action = Choose(decision, seed, out var candidates);
        return new(action, [], candidates);
    }

    public IReadOnlyList<Candidate> Capture(CombatDecision decision)
    {
        if (decision.Observation.Prompt is not null) return [];
        Choose(decision, 0, out var candidates, capture: true);
        return candidates;
    }

    private static (CombatAction Action, double Score)? RankedBossPrompt(CombatObservation obs, CardChoice prompt)
    {
        if (obs.Act != 1 || obs.Room != "Boss" || prompt.Max != 1 || prompt.Options.Count < 2) return null;
        var context = prompt.Context;
        var recover = context is { Source: "HEADBUTT", Purpose: "discard_pile" };
        var generated = context.Purpose == "choose_a_card_screen"
            && context.Source is "ATTACK_POTION" or "SKILL_POTION" or "POWER_POTION" or "COLORLESS_POTION";
        if (!recover && !generated) return null;

        var enemies = obs.Enemies.Where(enemy => enemy.Hp > 0).ToArray();
        if (enemies.Length == 0) return null;
        var exposed = Math.Max(0, enemies.Sum(Incoming) - (recover ? 0 : obs.Player.Block));
        var horizon = recover ? obs with { Player = obs.Player with { Energy = obs.Player.MaxEnergy } } : obs;
        int best = -1;
        double bestScore = double.NegativeInfinity;
        for (int i = 0; i < prompt.Options.Count; i++)
        {
            var card = prompt.Options[i];
            if (card.Cost is < 0 && card.XCost != true) continue;
            var valued = generated && card.XCost != true ? card with { Cost = 0 } : card with { Cost = card.Lasting ?? card.Cost };
            double score = enemies.Max(target => ScoreCard(horizon, valued, enemies, target, exposed));
            if (score <= bestScore) continue;
            best = i;
            bestScore = score;
        }
        return best >= 0 && (recover || bestScore > 0) ? (CombatAction.Pick([best]), bestScore) : null;
    }

    private CombatAction Choose(CombatDecision decision, ulong seed, out IReadOnlyList<Candidate> candidates, bool capture = false)
    {
        candidates = [];
        var obs = decision.Observation;
        var legal = decision.Legal;
        if (potionBranch?.NextTurn(obs, legal) is { } forced) return forced;
        if (potionBranch?.Holding(obs) == true) legal = potionBranch.WithoutHeld(legal);
        var enemies = obs.Enemies.Where(enemy => enemy.Hp > 0).ToArray();
        var incoming = enemies.Sum(Incoming);
        var exposed = Math.Max(0, incoming - obs.Player.Block);
        var potionTurn = expandedPotions && decision.Legal.Any(action => action.Kind == CombatActionKind.UsePotion)
            ? PotionTurn.For(obs, decision.Legal, exposed) : null;
        double Score(CombatAction action)
        {
            var target = action.Target is uint targetId ? enemies.FirstOrDefault(enemy => enemy.Uid == targetId) : null;
            return action.Kind switch
            {
                CombatActionKind.PlayCard => ScoreCard(obs, action, enemies, target, exposed),
                CombatActionKind.UsePotion => ScorePotion(obs, action, enemies, target, exposed, potionTurn),
                _ => 0,
            };
        }
        (CombatAction Action, double Score) Best(IReadOnlyList<CombatAction> actions)
        {
            var pick = (Action: CombatAction.EndTurn, Score: 0.0);
            foreach (var action in actions)
            {
                var score = Score(action);
                if (score > pick.Score) pick = (action, score);
            }
            return pick;
        }

        var (best, bestScore) = Best(legal);
        if (potionBranch?.CanStart(obs) == true && bestScore < 900)
        {
            var candidate = legal.Where(action => action.Kind == CombatActionKind.UsePotion)
                .Select(action => (Action: action, Score: Score(action))).OrderByDescending(x => x.Score).FirstOrDefault();
            if (candidate.Score >= 3)
            {
                if (potionBranch.Start(obs, candidate.Action)) return candidate.Action;
                legal = potionBranch.WithoutHeld(legal);
                (best, bestScore) = Best(legal);
            }
        }
        if (lookahead && (obs.Room is "Elite" or "Boss") && best.Kind == CombatActionKind.PlayCard && bestScore < 900)
            return ShortCombatLookahead.Choose(obs, enemies, legal, best, out candidates, scorer,
                combatSamples ? new Random(unchecked((int)(seed ^ (seed >> 32)))) : null, capture, scorerBand, scorerMargin,
                obs.Act == 1 && obs.Room == "Boss" ? secondBossDepth : ShortCombatLookahead.DefaultDepth);
        return legal.Contains(best) ? best : legal[0];
    }

    private static double ScoreCard(CombatObservation obs, CombatAction action, CreatureView[] enemies, CreatureView? target, int exposed) =>
        ScoreCard(obs, obs.Hand.First(c => c.Uid == action.Card), enemies, target, exposed);

    private static double ScoreCard(CombatObservation obs, CardView card, CreatureView[] enemies, CreatureView? target, int exposed)
    {
        Cards.Value.TryGetValue(card.Id, out var model);
        var energy = card.XCost == true ? obs.Player.Energy : Math.Max(0, card.Cost.GetValueOrDefault());
        var hits = Math.Max(1, Number(card, "HitCount")) * (1 + card.Replay.GetValueOrDefault());
        if (card.Id == "WHIRLWIND") hits = energy;
        var baseDamage = Number(card, "Damage");
        if (model?.Type == CardType.Attack && card.Calc is decimal calculated) baseDamage = (double)calculated;
        var strength = Power(obs.Player.Powers, "STRENGTH_POWER");
        var damage = baseDamage > 0 ? Math.Max(0, baseDamage + strength) : 0;
        if (Power(obs.Player.Powers, "WEAK_POWER") > 0) damage *= 0.75;

        var targets = model?.TargetType == TargetType.AllEnemies ? enemies : target is not null ? [target]
            : enemies.Length == 1 && model?.Type == CardType.Attack ? enemies : [];
        var attack = ScoreAttack(targets, enemies.Length, damage, hits, applyVulnerable: true);
        if (attack.FinishesCombat) return 1000 - energy;

        var block = Number(card, "Block");
        if (block > 0) block = Math.Max(0, block + Power(obs.Player.Powers, "DEXTERITY_POWER"));
        if (Power(obs.Player.Powers, "FRAIL_POWER") > 0) block *= 0.75;
        if (card.XCost == true) block *= energy;
        var threat = Math.Max(0, exposed - attack.Prevented);
        var defense = 1.25 * Math.Min(threat, Math.Floor(block));
        var followUp = obs.Player.Energy > energy ? 1.0 : 0.35;
        var utility = 1.8 * Number(card, "Cards") * followUp + 2 * Number(card, "StrengthPower")
            + 1.6 * Number(card, "DexterityPower") + (model?.Type == CardType.Power ? 2.5 : 0);
        if (target is not null && Power(target.Powers, "VULNERABLE_POWER") == 0)
            utility += Math.Min(3, Number(card, "VulnerablePower")) * 1.8 * followUp;
        utility += Math.Min(3, Number(card, "WeakPower")) * Math.Min(threat, 12) * 0.2;
        var cost = energy == 0 ? 0.65 : 0.55 + 0.45 * energy;
        return (attack.Score + defense + utility - 1.6 * Number(card, "HpLoss")) / cost;
    }

    private static double ScorePotion(CombatObservation obs, CombatAction action, CreatureView[] enemies, CreatureView? target,
        int exposed, PotionTurn? turn)
    {
        var id = obs.Potions[action.PotionSlot!.Value];
        if (id is null || !Potions.Value.TryGetValue(id, out var potion)) return -1;
        var targets = potion.TargetType == TargetType.AllEnemies ? enemies : target is not null ? [target] : [];
        var damage = potion.DynamicVars.TryGetValue("Damage", out var d) ? (double)d.BaseValue : 0;
        var attack = ScoreAttack(targets, enemies.Length, damage, 1, applyVulnerable: false);
        if (attack.FinishesCombat && exposed > 0) return 100;
        var block = potion.DynamicVars.TryGetValue("Block", out var b) ? (double)b.BaseValue : 0;
        if (turn is not null)
            return ScoreExpandedPotion(obs, potion, targets, exposed, turn, attack.Score, attack.Prevented, block);
        var defense = 1.25 * Math.Min(exposed, block);
        var scaling = obs.Round <= 2 && obs.Room is "Elite" or "Boss" && id is "STRENGTH_POTION" or "DEXTERITY_POTION" ? 15 : 0;
        var reserve = exposed >= obs.Player.Hp ? 0 : obs.Room is "Elite" or "Boss" ? 8 : 12;
        return attack.Score + defense + scaling - reserve;
    }

    private static double ScoreExpandedPotion(CombatObservation obs, PotionModel potion, CreatureView[] targets, int exposed,
        PotionTurn turn, double attack, int prevented, double block)
    {
        var id = potion.Id.Entry;
        double Var(string name) => potion.DynamicVars.TryGetValue(name, out var value) ? (double)value.BaseValue : 0;
        bool boss = obs.Room == "Boss";
        bool hard = boss || obs.Room == "Elite";
        var urgent = turn.Uncovered >= obs.Player.Hp;
        var reserve = urgent ? 0 : boss ? 3.5 : hard ? 6.0 : 11.0;
        if (obs.Potions.All(slot => slot is not null)) reserve = Math.Max(0, reserve - 1.5);

        var uncovered = Math.Max(0, turn.Uncovered - prevented);
        var defense = 1.4 * Math.Min(uncovered, block);
        var healing = Math.Min(obs.Player.MaxHp - obs.Player.Hp, obs.Player.MaxHp * Var("HealPercent") / 100);
        var energy = Var("Energy");
        var draw = Math.Min(Var("Cards"), Math.Min(turn.FreeHandSlots, obs.Draw.Count + obs.Discard.Count));
        var utility = 4.5 * Math.Min(energy, turn.EnergyShortfall)
            + Math.Min(draw, 4) * Math.Min(1, (obs.Player.Energy + energy) / 2) * 2.9;

        var debuffable = targets.Where(enemy => Power(enemy.Powers, "ARTIFACT_POWER") <= 0).ToArray();
        var weak = Var("WeakPower");
        if (weak > 0)
        {
            var incoming = debuffable.Where(enemy => Power(enemy.Powers, "WEAK_POWER") <= 0).Sum(Incoming);
            utility += 1.5 * Math.Min(exposed, incoming * 0.25) + (hard && weak > 1 && debuffable.Length > 0 ? 3 : 0);
        }
        var vulnerable = Var("VulnerablePower");
        if (vulnerable > 0 && debuffable.Any(enemy => Power(enemy.Powers, "VULNERABLE_POWER") <= 0))
            utility += 0.65 * turn.AttackDamage + (hard && vulnerable > 1 ? 4 : 0);

        var earlyHardFight = hard && obs.Round <= 3;
        utility += id switch
        {
            "STRENGTH_POTION" or "DEXTERITY_POTION" or "FYSH_OIL" => earlyHardFight ? 15 : hard ? 6 : 4,
            "FLEX_POTION" => 1.5 * Var("StrengthPower") * turn.AttackHits,
            "SPEED_POTION" => Math.Min(uncovered, Var("DexterityPower") * turn.BlockPlays) * 1.4,
            "HEART_OF_IRON" or "LIQUID_BRONZE" or "MAZALETHS_GIFT" => earlyHardFight ? 15 : hard ? 6 : 3,
            "GHOST_IN_A_JAR" => Math.Max(0, uncovered - obs.Enemies.Sum(enemy => enemy.Intents?.Sum(intent => intent.Hits ?? 0) ?? 0)) * 1.35,
            "LUCKY_TONIC" => Math.Min(uncovered, obs.Enemies.SelectMany(enemy => enemy.Intents ?? [])
                .Select(intent => intent.Damage.GetValueOrDefault()).DefaultIfEmpty(0).Max()) * 1.35,
            "ATTACK_POTION" or "SKILL_POTION" or "COLORLESS_POTION" => turn.FreeHandSlots > 0 ? hard ? 8 : 5 : 0,
            "POWER_POTION" => earlyHardFight && turn.FreeHandSlots > 0 ? 12 : 0,
            "DUPLICATOR" => obs.Player.Energy > 0 ? Math.Max(turn.AttackDamage, turn.BlockPlays > 0 ? uncovered : 0) * 0.8 : 0,
            "POISON_POTION" when debuffable.Length > 0 => hard ? Var("PoisonPower") * 2.4 : Var("PoisonPower") * 1.2,
            _ => 0,
        };
        return attack + defense + healing * 1.25 + utility - reserve;
    }

    private sealed record PotionTurn(double Uncovered, double AttackDamage, double AttackHits, int BlockPlays, int EnergyShortfall,
        int FreeHandSlots)
    {
        public static PotionTurn For(CombatObservation obs, IReadOnlyList<CombatAction> actions, int exposed)
        {
            var legalCards = actions.Where(a => a.Kind == CombatActionKind.PlayCard).Select(a => a.Card).ToHashSet();
            var energy = obs.Player.Energy;
            var playable = obs.Hand.Where(card => legalCards.Contains(card.Uid)).ToArray();
            int Cost(CardView card) => card.XCost == true ? energy : Math.Max(0, card.Cost.GetValueOrDefault());
            double Hits(CardView card) => card.Id == "WHIRLWIND" ? energy : Math.Max(1, Number(card, "HitCount"));
            double Damage(CardView card) => Number(card, "Damage") * Hits(card);
            double Block(CardView card) => Number(card, "Block") is > 0 and var block
                ? Math.Max(0, block + Power(obs.Player.Powers, "DEXTERITY_POWER")) : 0;
            var frail = Power(obs.Player.Powers, "FRAIL_POWER") > 0 ? 0.75 : 1;
            var block = BestWithinEnergy(playable, energy, Cost, c => Math.Floor(Block(c) * frail));
            var damage = BestWithinEnergy(playable, energy, Cost, Damage);
            var hits = BestWithinEnergy(playable, energy, Cost, c => Damage(c) > 0 ? Hits(c) : 0);
            var blocks = (int)BestWithinEnergy(playable, energy, Cost, c => Block(c) > 0 ? 1 : 0);
            var demand = obs.Hand.Where(c => Cards.Value.TryGetValue(c.Id, out var model)
                && model.Type is CardType.Attack or CardType.Skill or CardType.Power).Sum(Cost);
            return new(Math.Max(0, exposed - block), damage, hits, blocks, Math.Max(0, demand - energy), Math.Max(0, 10 - obs.Hand.Count));
        }

        private static double BestWithinEnergy(CardView[] cards, int energy, Func<CardView, int> cost, Func<CardView, double> score)
        {
            var best = new double[energy + 1];
            foreach (var card in cards)
            {
                var paid = cost(card);
                var value = score(card);
                for (int available = energy; available >= paid; available--)
                    best[available] = Math.Max(best[available], best[available - paid] + value);
            }
            return best[energy];
        }
    }

    private static (double Score, int Prevented, bool FinishesCombat) ScoreAttack(
        IReadOnlyList<CreatureView> targets, int enemyCount, double damage, double hits, bool applyVulnerable)
    {
        if (damage <= 0 || hits <= 0) return (0, 0, false);
        double score = 0;
        int kills = 0;
        int prevented = 0;
        foreach (var enemy in targets)
        {
            var perHit = applyVulnerable && Power(enemy.Powers, "VULNERABLE_POWER") > 0 ? 1.5 * damage : damage;
            if (Power(enemy.Powers, "INTANGIBLE_POWER") > 0) perHit = Math.Min(perHit, 1);
            var dealt = Math.Floor(perHit) * hits;
            var unblocked = Math.Max(0, dealt - enemy.Block);
            score += 0.75 * Math.Min(enemy.Hp, unblocked) + 0.3 * Math.Min(enemy.Block, dealt);
            if (unblocked < enemy.Hp) continue;
            kills++;
            var stopped = Incoming(enemy);
            prevented += stopped;
            score += 7 + stopped;
        }
        return (score, prevented, enemyCount > 0 && kills == enemyCount);
    }

    internal static CardModel? ModelOf(CardView card) => Cards.Value.GetValueOrDefault(card.Id);

    internal static int Incoming(CreatureView enemy) => enemy.Intents?.Sum(intent =>
        intent.Damage.GetValueOrDefault() * Math.Max(1, intent.Hits.GetValueOrDefault())) ?? 0;

    internal static double Number(CardView card, string name) => (double)(card.Vars?.GetValueOrDefault(name) ?? 0);

    internal static int Power(IReadOnlyList<PowerView> powers, string id) => powers.FirstOrDefault(power => power.Id == id)?.Amount ?? 0;
}
