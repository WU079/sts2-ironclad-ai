using Sts2Ai.Brain;
using Sts2Ai.Protocol;

namespace Sts2Ai.SimWorker.Brains;

/// <summary>
/// V (--value FILE), which l0 values its options by and which prices the combat net's endings, and what the search values
/// its leaves with: --combat-net FILE's net, priced by V, a fight's end by its score with f (--f-net FILE,
/// <see cref="CombatNet.FightValue"/>); none for a placeholder policy, which does not search. --boss-combat-net FILE's
/// net takes --combat-net's place in a boss fight (pimc only).
/// </summary>
internal sealed record LeafChoice(CombatNet? Net, string? NetPath, IRunValue? Value, string? ValuePath,
    CombatNet? BossNet = null, string? BossNetPath = null)
{
    public static LeafChoice Read(string? netPath, string? valuePath, string? savesPath = null, string? bossNetPath = null)
    {
        IRunValue? value = valuePath == null ? null : RunNet.Read(valuePath);
        if (netPath != null && value == null) throw new CliException("--combat-net needs --value: V prices the combat's endings");
        if ((savesPath != null) != (netPath != null))
            throw new CliException("--combat-net and --f-net go together: a fight's end is its score, HP + max HP + f of the potions it keeps");
        if (bossNetPath != null && netPath == null) throw new CliException("--boss-combat-net needs --combat-net: it takes its place in boss fights");
        var saves = savesPath == null ? null : SavesNet.Read(savesPath);
        var net = netPath == null ? null : CombatNet.Load(ProtocolJson.ReadFile<CombatNetFile>(netPath), value!, saves);
        var boss = bossNetPath == null ? null : CombatNet.Load(ProtocolJson.ReadFile<CombatNetFile>(bossNetPath), value!, saves);
        return new(net, netPath, value, valuePath, boss, bossNetPath);
    }

    /// <summary>What follows the search in the brain's name: the net's, f's after a "+", and a boss fight's net after it.</summary>
    public string Suffix
    {
        get
        {
            if (Net == null) return "";
            var boss = BossNet is { } b ? $" boss {b.Name}" : "";
            var saves = Net.SavesName is { } f ? $" + {f}" : "";
            return $" {Net.Name}{boss}{saves}";
        }
    }

    public ICombatLeaf Leaf => Net ?? throw new InvalidOperationException("no combat net: pimc and plan need --combat-net");
}
