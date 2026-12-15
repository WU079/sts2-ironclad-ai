using System.CommandLine;
using MegaCrit.Sts2.Core.Models;
using Sts2Ai.Brain;
using Sts2Ai.Brain.Macro;
using Sts2Ai.Harness;
using Sts2Ai.Protocol;

namespace Sts2Ai.SimWorker.Commands;

/// <summary>A mistake in what the command line asks for: the sim reports it in one line and exits with code 2.</summary>
internal sealed class CliException(string message) : Exception(message);

/// <summary>Shorthands for declaring options.</summary>
internal static class Opt
{
    /// <summary>An option with a default.</summary>
    public static Option<T> Of<T>(string name, T fallback, string description) =>
        new(name) { DefaultValueFactory = _ => fallback, Description = description };

    /// <summary>An option without a default: null when not given.</summary>
    public static Option<T> Maybe<T>(string name, string description) => new(name) { Description = description };

    /// <summary>An option that must be given.</summary>
    public static Option<T> Required<T>(string name, string description) => new(name) { Required = true, Description = description };

    /// <summary>A command with these options, in this order.</summary>
    public static Command Command(string name, string description, params IEnumerable<Option>[] options)
    {
        var command = new Command(name, description);
        foreach (var option in options.SelectMany(o => o)) command.Options.Add(option);
        return command;
    }

    /// <summary>The encounter of this id, any case, and its act.</summary>
    public static (EncounterModel Encounter, int Act) Encounter(string id)
    {
        var encounter = ModelDb.AllEncounters.FirstOrDefault(e => e.Id.Entry.Equals(id, StringComparison.OrdinalIgnoreCase))
            ?? throw new CliException($"no encounter {id} (see list)");
        return (encounter, Enumerable.Range(0, ModelDb.ActsByIndex.Count).FirstOrDefault(i => ModelDb.ActsByIndex[i].Any(a => a.AllEncounters.Contains(encounter))));
    }
}

/// <summary>The player's loadout, for every command that plays: omitted parts keep the character's starting values.</summary>
internal sealed class LoadoutArgs
{
    private readonly Option<string> _character = Opt.Of("--character", "SILENT", "the character");
    private readonly Option<string?> _deck = Opt.Maybe<string?>("--deck", "the deck, such as A*5,B+,C+2@SHARP:2 (ID*N repeats an entry, + upgrades it, @ENCHANT:AMOUNT enchants it)");
    private readonly Option<string?> _relics = Opt.Maybe<string?>("--relics", "the relics, such as A,B");
    private readonly Option<string?> _potions = Opt.Maybe<string?>("--potions", "the potions, such as A,B");
    private readonly Option<int?> _hp = Opt.Maybe<int?>("--hp", "the HP to start with");
    private readonly Option<int?> _maxHp = Opt.Maybe<int?>("--max-hp", "the max HP to start with");

    public IEnumerable<Option> Options => [_character, _deck, _relics, _potions, _hp, _maxHp];

    public string Character(ParseResult r) => r.GetValue(_character)!;

    public Loadout Loadout(ParseResult r) =>
        Simulation.Loadout.Parse(r.GetValue(_deck), r.GetValue(_relics), r.GetValue(_potions), r.GetValue(_hp), r.GetValue(_maxHp));
}

/// <summary>The combats a command plays: one act's room kinds, or one encounter, with the player's loadout.</summary>
internal sealed class PoolArgs
{
    private readonly Option<int> _act = Opt.Of("--act", 0, "the act, from 0");
    private readonly Option<string> _rooms = Opt.Of("--rooms", "weak,regular", "the act's room kinds, from weak, regular, elite, boss");
    private readonly Option<string?> _encounter = Opt.Maybe<string?>("--encounter", "one encounter instead (see list)");
    private readonly LoadoutArgs _loadout = new();

    public IEnumerable<Option> Options => [_act, _rooms, _encounter, .. _loadout.Options];

    /// <summary>The pool, from the game's model database: the game must be booted.</summary>
    public CombatPool Read(ParseResult r)
    {
        string character = _loadout.Character(r);
        var loadout = _loadout.Loadout(r);
        if (r.GetValue(_encounter) is { } id)
        {
            var (encounter, encounterAct) = Opt.Encounter(id);
            return new(encounterAct, encounter.Id.Entry, [encounter], character, loadout);
        }
        int act = r.GetValue(_act);
        if (act < 0 || act >= ModelDb.ActsByIndex.Count) throw new CliException($"no act {act} (0 to {ModelDb.ActsByIndex.Count - 1})");
        var rooms = r.GetValue(_rooms)!;
        var pool = ModelDb.ActsByIndex[act]
            .SelectMany(a => rooms.Split(',').SelectMany(room => room switch
            {
                "weak" => a.AllWeakEncounters,
                "regular" => a.AllRegularEncounters,
                "elite" => a.AllEliteEncounters,
                "boss" => a.AllBossEncounters,
                _ => throw new CliException($"unknown room kind {room} (weak, regular, elite, boss)"),
            }))
            .Distinct().ToList();
        if (pool.Count == 0) throw new CliException("empty encounter pool");
        return new(act, rooms, pool, character, loadout);
    }
}

/// <summary>A command's encounter pool and the player's loadout to fight it with.</summary>
internal sealed record CombatPool(int Act, string Rooms, List<EncounterModel> Encounters, string Character, Loadout Loadout)
{
    /// <summary>The i-th combat: the pool's encounters in turn.</summary>
    public CombatSetup Setup(int i, string seed) => Setup(Encounters[i % Encounters.Count], seed);

    public CombatSetup Setup(EncounterModel encounter, string seed) => new(Character, encounter, Act, seed, Loadout: Loadout);
}

/// <summary>pimc's and plan's budget.</summary>
internal sealed class BudgetArgs
{
    /// <summary>The planner's effort when --effort is not given: beam 8x300, easy 4, loss plans 3.</summary>
    public const string DefaultEffort = "low";

    /// <summary>The budget options' names in a champion file: they belong to the file's combat brain.</summary>
    public static readonly IReadOnlySet<string> Keys = new HashSet<string>
        { "worlds", "nodes", "effort", "beam", "easy-beam", "replan", "loss-plans", "elite-effort", "boss-effort" };

    private readonly Option<int> _worlds = Opt.Of("--worlds", 8, "pimc's determinized worlds per decision");
    private readonly Option<int?> _nodes = Opt.Maybe<int?>("--nodes", "search nodes per world (default 300; plan: per state and turn, default by --effort)");
    private readonly Option<string?> _effort = Opt.Maybe<string?>("--effort", $"plan's budget preset: {string.Join(", ", Budget.Efforts)} (default {DefaultEffort})")
        .AcceptOnlyFromAmong([.. Budget.Efforts]);
    private readonly Option<int?> _beam = Opt.Maybe<int?>("--beam", "plan's states kept from one turn to the next (default by --effort)");
    private readonly Option<int?> _easyBeam = Opt.Maybe<int?>("--easy-beam", "plan's states kept when its greedy dive already wins; 0: --beam (default by --effort)");
    private readonly Option<int?> _replan = Opt.Maybe<int?>("--replan", "plan's turns of an unproved losing plan played before planning again, 0: to its end (default by --effort)");
    private readonly Option<int?> _lossPlans = Opt.Maybe<int?>("--loss-plans",
        "plan's unproved losing plans in a row in one combat, the last played to its end; 0: no limit (default by --effort)");
    private readonly Option<string?> _eliteEffort = Opt.Maybe<string?>("--elite-effort",
        $"plan's budget preset in an elite fight: {string.Join(", ", Budget.Efforts)} (default: the other options' budget)").AcceptOnlyFromAmong([.. Budget.Efforts]);
    private readonly Option<string?> _bossEffort = Opt.Maybe<string?>("--boss-effort",
        $"plan's budget preset in a boss fight: {string.Join(", ", Budget.Efforts)} (default: the other options' budget)").AcceptOnlyFromAmong([.. Budget.Efforts]);

    public IEnumerable<Option> Options => [_worlds, _nodes, _effort, _beam, _easyBeam, _replan, _lossPlans, _eliteEffort, _bossEffort];

    /// <summary>The budget of the combat brain <paramref name="brain"/> (pimc, plan, or a placeholder).</summary>
    /// <param name="planElsewhere">Whether plan's options belong to another brain of the command (brain's SL hosts).</param>
    public Budget Read(ParseResult r, string brain, bool planElsewhere = false)
    {
        var budget = new Budget(r.GetValue(_worlds), r.GetValue(_nodes) ?? 300);
        bool planOptions = r.GetValue(_effort) != null || r.GetValue(_beam) != null || r.GetValue(_easyBeam) != null || r.GetValue(_replan) != null
            || r.GetValue(_lossPlans) != null || r.GetValue(_eliteEffort) != null || r.GetValue(_bossEffort) != null;
        if (brain != "plan")
            return planElsewhere || !planOptions ? budget
                : throw new CliException("--effort, --beam, --easy-beam, --replan, --loss-plans, --elite-effort and --boss-effort are plan's; they need --policy plan");
        var effort = Budget.Effort(r.GetValue(_effort) ?? DefaultEffort);
        budget = budget with
        {
            NodesPerWorld = r.GetValue(_nodes) ?? effort.NodesPerWorld,
            Beam = r.GetValue(_beam) ?? effort.Beam,
            EasyBeam = r.GetValue(_easyBeam) ?? effort.EasyBeam,
            Replan = r.GetValue(_replan) ?? effort.Replan,
            LossPlans = r.GetValue(_lossPlans) ?? effort.LossPlans,
            Solve = effort.Solve,
            Stop = effort.Stop,
        };
        if (budget.Beam < 1 || budget.EasyBeam < 0) throw new CliException("--beam is at least 1, --easy-beam at least 0");
        if (budget.Replan < 0 || budget.LossPlans < 0) throw new CliException("--replan and --loss-plans are at least 0");
        // A room's preset is kept only where it differs from the budget of every other fight.
        Budget? Room(Option<string?> option) =>
            r.GetValue(option) is { } level && Budget.Effort(level) with { Worlds = budget.Worlds } is var room && room != budget ? room : null;
        return budget with { Elite = Room(_eliteEffort), Boss = Room(_bossEffort) };
    }
}

/// <summary>What the search values its leaves with.</summary>
internal sealed class LeafArgs
{
    private readonly Option<string?> _net = Opt.Maybe<string?>("--combat-net",
        "the combat net file, which values the search's leaves; pimc and plan need it");
    private readonly Option<string?> _value = Opt.Maybe<string?>("--value",
        "V, a net file: l0 values its options by it, and it prices the combat net's endings; --macro l0 and --combat-net need it");
    private readonly Option<string?> _saves = Opt.Maybe<string?>("--f-net",
        "f, a net file: a fight's end is its score, HP + max HP + f of each potion kept, for the combat search; --combat-net needs it");
    private readonly Option<string?> _bossNet = Opt.Maybe<string?>("--boss-combat-net",
        "a combat net file that takes --combat-net's place in a boss fight (pimc only), priced by --value and f like it");

    public IEnumerable<Option> Options => [_net, _value, _saves, _bossNet];

    public LeafChoice Read(ParseResult r) => LeafChoice.Read(r.GetValue(_net), r.GetValue(_value), r.GetValue(_saves), r.GetValue(_bossNet));
}

/// <summary>--champion FILE for the commands that play a champion: the champion file's options, under the ones given.</summary>
internal sealed class ChampionFileOption : Option<string?>
{
    public ChampionFileOption() : base("--champion") =>
        Description = "plays the champion this champion file names; options given override the file's";

    /// <summary>
    /// The parse again with the file's options after the ones given: each that the command has and was not given (brain
    /// has no --env: each host names its own). The file's budget is its combat brain's, so a --policy given that is not
    /// the file's keeps its own budget (plan's effort). The same parse if the command has no --champion FILE or was not
    /// given one. A character's own nets (<see cref="ChampionFile.Characters"/>) go over the file's options: those of
    /// <paramref name="character"/>, else of the command's --character (run's).
    /// </summary>
    public static ParseResult Merge(Command root, IReadOnlyList<string> args, ParseResult parsed, ParserConfiguration config, string? character = null)
    {
        var command = parsed.CommandResult.Command;
        if (command.Options.OfType<ChampionFileOption>().FirstOrDefault() is not { } option || parsed.GetValue(option) is not { } path)
            return parsed;
        var file = ProtocolJson.Deserialize<ChampionFile>(File.ReadAllText(path));
        // The run's character: given, else the file's, else the option's default.
        character ??= command.Options.FirstOrDefault(o => o.Name == "--character") is Option<string> c
            ? parsed.GetResult(c) is { Implicit: false } ? parsed.GetValue(c) : file.Options.GetValueOrDefault("character") ?? parsed.GetValue(c)
            : null;
        var options = file.OptionsOf(character);
        bool otherBrain = command.Options.FirstOrDefault(o => o.Name == "--policy") is Option<string> policy && parsed.GetResult(policy) is { Implicit: false }
            && parsed.GetValue(policy) != options.GetValueOrDefault("policy");
        var merged = args.ToList();
        foreach (var (key, value) in options)
        {
            if (command.Options.FirstOrDefault(o => o.Name == "--" + key) is not { } known || parsed.GetResult(known) is { Implicit: false }) continue;
            if (otherBrain && BudgetArgs.Keys.Contains(key)) continue;
            merged.AddRange(["--" + key, value]);
        }
        return root.Parse(merged, config);
    }
}

/// <summary>The options that name a champion: its brains, the search's budget and workers, and weights files.</summary>
/// <param name="file">Whether the command also takes --champion FILE to play (run, brain; gate's --champion is the one to beat).</param>
internal sealed class ChampionArgs(bool file)
{
    private readonly ChampionFileOption? _file = file ? new() : null;
    private readonly Option<string> _policy = Opt.Of("--policy", "play", "the combat brain: play, tactical, tactical-potions, tactical-lookahead, pimc, or plan (SL only)")
        .AcceptOnlyFromAmong(["pimc", "plan", "tactical", "tactical-potions", "tactical-lookahead", .. Policies.CombatNames]);
    private readonly Option<string> _macro = Opt.Of("--macro", "random", "the brain of every decision outside combat: l0 (the macro brain with V) or random")
        .AcceptOnlyFromAmong("random", "l0");
    private readonly BudgetArgs _budget = new();
    private readonly Option<int?> _workers = Opt.Maybe<int?>("--workers", "pimc's search threads, and plan's search worker processes (default: one per world, --worlds)");
    private readonly LeafArgs _leaf = new();
    private readonly Option<string> _afterstates = Opt.Of("--afterstates", "screen",
            "l0's afterstates: screen predicts them from the screen; clone, in SL only, plays each option on the node's clone")
        .AcceptOnlyFromAmong("screen", "clone");
    private readonly Option<double> _explore = Opt.Of("--explore", 0.0,
        "self-play only: the chance ε that l0 draws a decision's answer evenly, whatever V says: a card reward's outcome among its cards and skipping, " +
        "a card prompt's picks outside combat, every other screen's options but a potion's discard where it only loses the potion");
    private readonly Option<double> _macroExplore = Opt.Of("--macro-explore", 0.0,
        "self-play only: the softmax temperature τ over the log of V's values by which l0 draws every answer --explore leaves to V (0: V's best)");
    private readonly Option<string?> _favor = Opt.Maybe<string?>("--favor",
        "self-play only: card ids, comma-separated, that l0 weighs each afterstate with a bonus for, V times e^(--favor-by × those it adds)");
    private readonly Option<double?> _favorBy = Opt.Maybe<double?>("--favor-by", "self-play only: --favor's bonus in log V a card, above 0");
    private readonly Option<string?> _refuse = Opt.Maybe<string?>("--refuse",
        "self-play only: card ids, comma-separated, that l0 never lets into the deck by an answer");
    private readonly Option<string?> _keep = Opt.Maybe<string?>("--keep",
        "self-play only: card ids, comma-separated, that l0 never lets out of the deck by an answer (a removal or a transformation)");
    private readonly Option<string?> _upgradeFirst = Opt.Maybe<string?>("--upgrade-first",
        "self-play only: card ids, comma-separated, that an upgrade's prompt outside combat takes first while one is not upgraded");

    /// <summary>The champion a champion file names, with <paramref name="given"/> options over the file's (as <c>run
    /// --champion FILE OPTION...</c> would play it), and <paramref name="character"/>'s own nets over the file's.</summary>
    public static ChampionOptions Of(string championFile, IReadOnlyList<string> given, string? character = null)
    {
        var args = new ChampionArgs(file: true);
        var command = Opt.Command("champion", "a champion file's champion", args.Options);
        var root = new RootCommand { command };
        var config = new ParserConfiguration { ResponseFileTokenReplacer = null };
        string[] line = ["champion", "--champion", championFile, .. given];
        var parsed = ChampionFileOption.Merge(root, line, root.Parse(line, config), config, character);
        if (parsed.Errors.Count > 0) throw new CliException($"{championFile}: {parsed.Errors[0].Message}");
        return args.Read(parsed);
    }

    /// <summary>The options that make the champion, without --champion FILE.</summary>
    public IEnumerable<Option> Champion => [_policy, _macro, .. _budget.Options, _workers, _afterstates, .. _leaf.Options, _explore, _macroExplore, _favor, _favorBy, _refuse, _keep, _upgradeFirst];

    public IEnumerable<Option> Options => _file != null ? [_file, .. Champion] : Champion;

    /// <param name="policy">The combat brain instead of --policy's (brain's SL hosts).</param>
    /// <param name="planElsewhere">Whether plan's budget options belong to another champion of the command.</param>
    public ChampionOptions Read(ParseResult r, string? policy = null, bool planElsewhere = false)
    {
        policy ??= r.GetValue(_policy)!;
        var macro = r.GetValue(_macro)!;
        var budget = _budget.Read(r, policy, planElsewhere);
        bool clone = r.GetValue(_afterstates) == "clone";
        if (clone && macro != "l0") throw new CliException("--afterstates is l0's; it needs --macro l0");
        double explore = r.GetValue(_explore);
        if (explore is not (>= 0 and <= 1)) throw new CliException("--explore is a share of decisions, from 0 to 1");
        if (explore > 0 && macro != "l0") throw new CliException("--explore is l0's; it needs --macro l0");
        double macroExplore = r.GetValue(_macroExplore);
        if (macroExplore is not >= 0) throw new CliException("--macro-explore is a temperature, from 0");
        if (macroExplore > 0 && macro != "l0") throw new CliException("--macro-explore is l0's; it needs --macro l0");
        var cards = Lock(r.GetValue(_favor), r.GetValue(_favorBy), r.GetValue(_refuse), r.GetValue(_keep), r.GetValue(_upgradeFirst));
        if (cards != null && macro != "l0") throw new CliException("--favor, --refuse, --keep and --upgrade-first are l0's; they need --macro l0");
        var leaf = _leaf.Read(r);
        if ((leaf.Net != null) != (policy is "pimc" or "plan")) throw new CliException("--combat-net and --policy pimc or plan go together");
        if (leaf.BossNet != null && policy != "pimc") throw new CliException("--boss-combat-net is pimc's: a boss fight's own net");
        if ((leaf.Value != null) != (macro == "l0" || leaf.Net != null)) throw new CliException("--value goes with --macro l0 or --combat-net, which need it");
        if (clone && leaf.Net == null) throw new CliException("--afterstates clone needs --combat-net: a fight an option starts is valued by the combat net");
        return new(policy, macro, budget, r.GetValue(_workers) ?? budget.Worlds, leaf.Value, leaf.ValuePath, leaf, clone, explore, macroExplore, cards);
    }

    /// <summary>The card lock --favor (by --favor-by), --refuse, --keep and --upgrade-first give, or null with none.</summary>
    private static CardLock? Lock(string? favor, double? by, string? refuse, string? keep, string? upgradeFirst)
    {
        if ((favor == null) != (by == null)) throw new CliException("--favor and --favor-by go together");
        if (favor == null && refuse == null && keep == null && upgradeFirst == null) return null;
        if (by is not (null or > 0)) throw new CliException("--favor-by is a bonus in log V, above 0");
        static HashSet<string> Ids(string? list) => [.. (list ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)];
        var (favored, refused, kept, first) = (Ids(favor), Ids(refuse), Ids(keep), Ids(upgradeFirst));
        if (favored.Count + refused.Count + kept.Count + first.Count == 0)
            throw new CliException("--favor, --refuse, --keep and --upgrade-first name card ids, comma-separated");
        if (favored.Intersect(refused).FirstOrDefault() is { } both) throw new CliException($"{both} is both favored and refused");
        if (kept.Intersect(refused).FirstOrDefault() is { } neither) throw new CliException($"{neither} is both kept and refused");
        return new(favored, by ?? 0, refused, kept, first);
    }
}
