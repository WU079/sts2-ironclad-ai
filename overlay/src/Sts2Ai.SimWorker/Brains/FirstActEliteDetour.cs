using Sts2Ai.Brain;
using Sts2Ai.Protocol;

namespace Sts2Ai.SimWorker.Brains;

/// <summary>Once in act one, prefer a route with a four-room path free of elites over a forced elite.</summary>
internal sealed class FirstActEliteDetour(IMacroPolicy policy, bool lowHpNoPotions, bool earlierCampfire) : IMacroPolicy
{
    private const int Rooms = 4;
    private const int LowHpPercent = 65;
    private bool _diverted;

    public MacroAnswer Choose(MacroDecision decision)
    {
        var original = policy.Choose(decision);
        if (_diverted || decision.Surface != Surfaces.Map || original.Action.Verb != MacroAction.Map ||
            decision.Observation.Run.Act != 0 || original.Scored.Count < 2)
            return original;

        var run = decision.Observation.Run;
        if (lowHpNoPotions && (100L * run.Hp > LowHpPercent * (long)run.MaxHp || run.Potions.Any(p => p is not null)))
            return original;

        var points = run.Map.Points.ToDictionary(p => new Coord(p.Col, p.Row));
        bool CanAvoidElite(Coord position, int left) => points.TryGetValue(position, out var room) && room.Type != "Elite" &&
            (left == 1 || room.Next.Count == 0 || room.Next.Any(next => CanAvoidElite(next, left - 1)));

        if (!points.ContainsKey(original.Action.Coord) || CanAvoidElite(original.Action.Coord, Rooms))
            return original;

        var distances = new Dictionary<(Coord, int), int>();
        int CampDistance(Coord position, int safeRooms)
        {
            if (distances.TryGetValue((position, safeRooms), out int known)) return known;
            var room = points[position];
            int distance = int.MaxValue;
            if (safeRooms == 0 || CanAvoidElite(position, safeRooms))
            {
                if (room.Type == "RestSite") distance = 1;
                else
                {
                    int next = room.Next.Select(p => CampDistance(p, Math.Max(0, safeRooms - 1)))
                        .DefaultIfEmpty(int.MaxValue).Min();
                    if (next != int.MaxValue) distance = next + 1;
                }
            }
            return distances[(position, safeRooms)] = distance;
        }

        int originalDistance = earlierCampfire ? CampDistance(original.Action.Coord, 0) : int.MaxValue;
        foreach (var candidate in original.Scored)
        {
            var action = MacroAction.Parse(candidate.Action);
            if (action.Verb != MacroAction.Map || !decision.Legal.Contains(action) || !CanAvoidElite(action.Coord, Rooms))
                continue;
            if (earlierCampfire && CampDistance(action.Coord, Rooms) >= originalDistance)
                continue;
            _diverted = true;
            return original with { Action = action, Scored = [] };
        }

        return original;
    }

    public IReadOnlyList<MacroAction> Plan(MacroDecision decision, MacroAction action) => policy.Plan(decision, action);

    public void Played(ulong state) => policy.Played(state);
}
