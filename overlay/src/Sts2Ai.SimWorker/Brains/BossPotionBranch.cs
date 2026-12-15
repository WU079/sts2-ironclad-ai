using Sts2Ai.Protocol;

namespace Sts2Ai.SimWorker.Brains;

/// <summary>One matched timing intervention in the second-act boss fight.</summary>
internal sealed class BossPotionBranch(bool useNow)
{
    private static bool IsSecondBoss(CombatObservation obs) => obs.Act == 1 && obs.Room == "Boss";
    private bool _started;
    private int _round;
    private string? _potionId;
    private CombatAction? _held;

    public bool CanStart(CombatObservation obs) => !_started && IsSecondBoss(obs) && obs.Round <= 4;

    public bool Start(CombatObservation obs, CombatAction potion)
    {
        _started = true;
        if (useNow) return true;
        _round = obs.Round;
        _potionId = obs.Potions[potion.PotionSlot!.Value];
        _held = potion;
        return false;
    }

    public bool Holding(CombatObservation obs) => _held != null && IsSecondBoss(obs) && obs.Round == _round;

    public IReadOnlyList<CombatAction> WithoutHeld(IReadOnlyList<CombatAction> legal) =>
        [.. legal.Where(action => action.Kind != CombatActionKind.UsePotion || action.PotionSlot != _held?.PotionSlot)];

    public CombatAction? NextTurn(CombatObservation obs, IReadOnlyList<CombatAction> legal)
    {
        if (_held is not { } action || !IsSecondBoss(obs) || obs.Round <= _round) return null;
        var slot = action.PotionSlot!.Value;
        if (obs.Round > _round + 1 || slot >= obs.Potions.Count || obs.Potions[slot] != _potionId)
        {
            _held = null;
            return null;
        }
        if (!legal.Contains(action)) return null;
        _held = null;
        return action;
    }
}
