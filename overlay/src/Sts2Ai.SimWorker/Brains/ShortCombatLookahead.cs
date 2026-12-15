using MegaCrit.Sts2.Core.Entities.Cards;
using Sts2Ai.Protocol;
using static Sts2Ai.SimWorker.Brains.TacticalCombat;

namespace Sts2Ai.SimWorker.Brains;

/// <summary>Compares short sequences of known hand effects. The game supplies the actual next decision.</summary>
internal static class ShortCombatLookahead
{
    internal const int DefaultDepth = 3;
    private static readonly HashSet<string> Supported = new(StringComparer.Ordinal)
    {
        "STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "BASH", "BREAKTHROUGH", "ANGER", "SHRUG_IT_OFF", "POMMEL_STRIKE",
        "HEADBUTT", "MOLTEN_FIST", "THUNDERCLAP", "IRON_WAVE", "TREMBLE", "RAMPAGE", "UNRELENTING",
        "BLOOD_WALL", "HEMOKINESIS", "HOWL_FROM_BEYOND", "BLUDGEON", "WHIRLWIND", "TAUNT", "IMPERVIOUS",
        "TWIN_STRIKE", "THRASH", "BODY_SLAM", "FEED",
    };

    public static CombatAction Choose(CombatObservation obs, CreatureView[] enemies, IReadOnlyList<CombatAction> legal,
        CombatAction greedy, out IReadOnlyList<Candidate> candidates, CombatScoreNet? scorer = null, Random? explore = null,
        bool capture = false, double band = 8, double margin = 0, int depth = DefaultDepth)
    {
        candidates = [];
        if (obs.Hand.Count > 16 || enemies.Length == 0) return greedy;
        var cards = obs.Hand.Select((card, index) => (card, index)).Where(x => x.card.Uid is not null)
            .ToDictionary(x => x.card.Uid!.Value);
        var moves = new List<Move>();
        foreach (var action in legal)
        {
            if (action.Card is not uint uid || !cards.TryGetValue(uid, out var match)) continue;
            var (card, index) = match;
            if (!Supported.Contains(card.Id) || card.Enchant != null || card.Affliction != null || card.Replay > 0) continue;
            var target = action.Target is uint id ? Array.FindIndex(enemies, enemy => enemy.Uid == id) : -1;
            if (action.Target != null && target < 0) continue;
            var area = ModelOf(card)?.TargetType == TargetType.AllEnemies;
            moves.Add(new(action, 1 << index, card.Cost.GetValueOrDefault(), target, area, card.XCost == true,
                card.Id == "BODY_SLAM", Number(card, "Damage"), Math.Max(1, Number(card, "HitCount")), Number(card, "Block"),
                (int)Number(card, "HpLoss"), Number(card, "VulnerablePower"), Number(card, "WeakPower"), Number(card, "Cards")));
        }
        var old = moves.FindIndex(move => move.Action == greedy);
        if (old < 0 || moves.Count is < 2 or > 16) return greedy;

        var foes = enemies.Select(e => new Foe(e.Hp, e.Block, Power(e.Powers, "VULNERABLE_POWER") > 0,
            false, Power(e.Powers, "ARTIFACT_POWER"))).ToArray();
        var state = new Preview(obs.Player.Energy, obs.Player.Block, 0, 0, 0, foes);
        var attackScale = Power(obs.Player.Powers, "WEAK_POWER") > 0 ? 0.75 : 1;
        var blockScale = Power(obs.Player.Powers, "FRAIL_POWER") > 0 ? 0.75 : 1;
        var strength = Power(obs.Player.Powers, "STRENGTH_POWER");
        var dexterity = Power(obs.Player.Powers, "DEXTERITY_POWER");
        var beganWeak = enemies.Select(e => Power(e.Powers, "WEAK_POWER") > 0).ToArray();
        var intangible = enemies.Select(e => Power(e.Powers, "INTANGIBLE_POWER") > 0).ToArray();
        var incoming = enemies.Select(Incoming).ToArray();
        var healthWeight = obs.Player.Hp * 2 < obs.Player.MaxHp ? 1.55 : 1.2;

        double Value(Preview s)
        {
            double damage = 0;
            double threat = 0;
            int kills = 0;
            for (int i = 0; i < enemies.Length; i++)
            {
                var foe = s.Enemies[i];
                damage += 0.75 * (enemies[i].Hp - foe.Hp) + 0.30 * (enemies[i].Block - foe.Block);
                if (foe.Hp <= 0) kills++;
                else threat += foe.NewWeak && !beganWeak[i] ? Math.Floor(0.75 * incoming[i]) : incoming[i];
            }
            if (kills == enemies.Length) return 1000 - s.HpLoss;
            var hpLost = s.HpLoss + Math.Max(0, threat - s.Block);
            var death = hpLost >= obs.Player.Hp ? 160 : 0;
            return damage + 7 * kills + s.Utility - healthWeight * hpLost - death;
        }

        Preview Apply(Preview s, Move move)
        {
            var block = move.Block > 0 ? Math.Floor(Math.Max(0, move.Block + dexterity) * blockScale) : 0;
            int energy = s.Energy - (move.XCost ? s.Energy : move.Cost);
            var foesAfter = s.Enemies;
            if (move.Area || move.Target >= 0)
            {
                foesAfter = (Foe[])s.Enemies.Clone();
                for (int i = 0; i < foesAfter.Length; i++)
                {
                    if ((!move.Area && move.Target != i) || foesAfter[i].Hp <= 0) continue;
                    var foe = foesAfter[i];
                    var baseDamage = move.BlockDamage ? s.Block : move.Damage;
                    var perHit = baseDamage > 0 ? Math.Max(0, baseDamage + strength) * attackScale : 0;
                    if (foe.Vulnerable) perHit *= 1.5;
                    if (intangible[i]) perHit = Math.Min(perHit, 1);
                    var damage = Math.Floor(perHit) * (move.XCost ? s.Energy : move.Hits);
                    var artifact = foe.Artifact;
                    var newVulnerable = move.Vulnerable > 0 && artifact == 0;
                    if (move.Vulnerable > 0 && artifact > 0) artifact--;
                    var newWeak = move.Weak > 0 && artifact == 0;
                    if (move.Weak > 0 && artifact > 0) artifact--;
                    foesAfter[i] = new(Math.Max(0, foe.Hp - Math.Max(0, damage - foe.Block)), Math.Max(0, foe.Block - damage),
                        foe.Vulnerable || newVulnerable, foe.NewWeak || newWeak, Math.Max(0, artifact));
                }
            }
            return new(energy, s.Block + block, s.HpLoss + move.HpLoss, s.Utility + move.Draw * (energy > 0 ? 1.8 : 0.6),
                s.Used | move.Bit, foesAfter);
        }

        bool CanPlay(Preview s, Move move) => (s.Used & move.Bit) == 0 && (move.XCost ? s.Energy > 0 : move.Cost <= s.Energy)
            && s.HpLoss + move.HpLoss < obs.Player.Hp && (move.Target < 0 || s.Enemies[move.Target].Hp > 0);

        double Search(Preview s, int remaining)
        {
            var value = Value(s);
            if (remaining == 0 || value >= 900) return value;
            foreach (var move in moves)
                if (CanPlay(s, move)) value = Math.Max(value, Search(Apply(s, move), remaining - 1));
            return value;
        }

        if (!CanPlay(state, moves[old])) return greedy;
        if (scorer is not null || explore is not null || capture)
        {
            var options = new List<(CombatAction Action, float Rule, float[] Features)>();
            foreach (var move in moves)
            {
                if (!CanPlay(state, move)) continue;
                var after = Apply(state, move);
                var tieBreak = move.Action == greedy ? 0.5 : 0;
                var score = Search(after, depth - 1) + tieBreak;
                // The scorer was trained on the three-step feature, even when the rule looks further.
                var featureScore = depth == DefaultDepth ? score : Search(after, DefaultDepth - 1) + tieBreak;
                var target = move.Target >= 0 ? enemies[move.Target] : null;
                float[] features = [
                    obs.Player.Hp / (float)Math.Max(1, obs.Player.MaxHp), obs.Player.MaxHp / 100f, obs.Player.Energy / 10f,
                    obs.Round / 15f, obs.Act / 3f, obs.Room == "Boss" ? 1 : 0, obs.Hand.Count / 16f, enemies.Length / 6f,
                    incoming.Sum() / 70f, obs.Player.Block / 60f, (float)(enemies.Sum(e => (long)e.Hp) / 200.0),
                    enemies.Sum(e => e.Block) / 70f, (float)strength / 15, (float)dexterity / 15,
                    (float)attackScale, (float)blockScale, obs.Potions.Count(p => p is not null) / 5f,
                    move.Cost / 6f, (float)move.Damage / 50, (float)move.Hits / 6, (float)move.Block / 50,
                    move.HpLoss / 15f, (float)move.Vulnerable / 8, (float)move.Weak / 8, (float)move.Draw / 8,
                    move.Area ? 1 : 0, move.XCost ? 1 : 0, move.BlockDamage ? 1 : 0,
                    (float)Math.Clamp(Value(after) / 60, -3, 3), (float)Math.Clamp(featureScore / 60, -3, 3),
                    (target?.Hp ?? 0) / 170f, after.Energy / 10f,
                ];
                options.Add((move.Action, (float)score, features));
            }
            var ruleBest = options.OrderByDescending(o => o.Rule).ThenByDescending(o => o.Action == greedy).First();
            if (options.Count < 2 || ruleBest.Rule >= 900) return ruleBest.Action;
            // The scorer only overrides the rule's pick when it prefers one by more than the confidence margin.
            CombatAction Gated((CombatAction Action, float Rule, float[] Features)[] picks, float[] learned)
            {
                var values = new double[picks.Length];
                int best = 0, rule = 0;
                for (int i = 0; i < picks.Length; i++)
                {
                    values[i] = picks[i].Rule + 18 * learned[i];
                    if (values[i] > values[best]) best = i;
                    if (picks[i].Rule > picks[rule].Rule) rule = i;
                }
                return best != rule && values[best] - values[rule] > margin ? picks[best].Action : picks[rule].Action;
            }
            if (explore is not null || capture)
            {
                var nearby = options.Where(o => o.Rule >= ruleBest.Rule - band).ToArray();
                if (nearby.Length < 2) return ruleBest.Action;
                candidates = nearby.Select(o => new Candidate(o.Action.ToString(), o.Rule, 0, 0, Features: o.Features)).ToArray();
                // Self-play capture (--combat-samples with --combat-scorer): the scorer plays while its choices are logged.
                if (scorer is not null) return Gated(nearby, scorer.Score(nearby.Select(o => o.Features).ToArray()));
                return explore is not null && explore.NextDouble() < 0.20 ? nearby[explore.Next(nearby.Length)].Action : ruleBest.Action;
            }
            // Stay inside the action range explored during training.
            var scored = options.Where(o => o.Rule >= ruleBest.Rule - band).OrderByDescending(o => o.Rule)
                .ThenByDescending(o => o.Action == greedy).ToArray();
            if (scored.Length < 2) return ruleBest.Action;
            var learned = scorer!.Score(scored.Select(o => o.Features).ToArray());
            return Gated(scored, learned);
        }
        var best = greedy;
        var bestValue = Search(Apply(state, moves[old]), depth - 1) + 0.5;
        foreach (var move in moves)
        {
            if (move.Action == greedy || !CanPlay(state, move)) continue;
            var value = Search(Apply(state, move), depth - 1);
            if (value <= bestValue) continue;
            best = move.Action;
            bestValue = value;
        }
        return best;
    }

    private sealed record Move(CombatAction Action, int Bit, int Cost, int Target, bool Area, bool XCost, bool BlockDamage,
        double Damage, double Hits, double Block, int HpLoss, double Vulnerable, double Weak, double Draw);
    private readonly record struct Foe(double Hp, double Block, bool Vulnerable, bool NewWeak, int Artifact);
    private sealed record Preview(int Energy, double Block, int HpLoss, double Utility, int Used, Foe[] Enemies);
}
