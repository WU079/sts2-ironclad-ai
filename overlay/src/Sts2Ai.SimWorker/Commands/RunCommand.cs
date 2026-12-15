using System.CommandLine;
using System.Diagnostics;
using Microsoft.Extensions.Logging;
using MegaCrit.Sts2.Core.Runs;
using Sts2Ai.Brain;
using Sts2Ai.GameBridge;
using Sts2Ai.Harness;
using Sts2Ai.Protocol;

namespace Sts2Ai.SimWorker.Commands;

/// <summary>
/// run: whole runs through Harness. --policy picks the brain of every decision of a combat, its card prompts among
/// them; --macro picks the brain of every decision outside combat. plan searches in the engine.
/// --check plays each seed again over the wire, to a brain in this process, and compares: observations, records and
/// decision logs included (each observation must survive a JSON round trip); and replays each node from its
/// checkpoint (the SL clone).
/// Reports results, hashes and surface coverage.
/// </summary>
internal static class RunCommand
{
    private static readonly Option<string?> Seeds = Opt.Maybe<string?>("--seeds", "a seed file: plays its seeds from --start, all of them unless --n");
    private static readonly Option<string?> RouteBranches = Opt.Maybe<string?>("--route-branches",
        "JSON with one {obs_hash, action} map choice per run id, for matched self-play rollouts");
    private static readonly Option<bool> FirstActEliteDetour = Opt.Of("--first-act-elite-detour", false,
        "once in act one, detour around the first forced elite within four rooms if a safer branch exists (NoSL, macro l0)");
    private static readonly Option<bool> LowHpEliteDetour = Opt.Of("--first-act-elite-detour-low-hp", false,
        "apply the act-one elite detour at 65% HP or less with no potions (NoSL, macro l0)");
    private static readonly Option<bool> EarlierCampfireDetour = Opt.Of("--first-act-elite-detour-earlier-campfire", false,
        "apply the low-HP, empty-belt detour only when a safe branch offers an earlier campfire (NoSL, macro l0)");
    private static readonly Option<string?> BossPromptBranches = Opt.Maybe<string?>("--boss-prompt-branches",
        "JSON with one {obs_hash, round, picks} second-act boss card choice per run id");
    private static readonly Option<string?> BossPromptScore = Opt.Maybe<string?>("--boss-prompt-score",
        "score Headbutt and card-generating potion picks in the second-act boss fight")
        .AcceptOnlyFromAmong("probe", "play");
    private static readonly Option<int> SecondBossDepth = Opt.Of("--second-boss-depth", ShortCombatLookahead.DefaultDepth,
        "number of plays the tactical rule looks ahead in the second-act boss fight (3 to 5)");
    private static readonly Option<bool> InsatiableRules = Opt.Of("--insatiable-rules", false,
        "use tactical rules alone against the Insatiable");
    private static readonly Option<string?> InsatiableTeacherNet = Opt.Maybe<string?>("--insatiable-teacher-combat-net",
        "PIMC combat net used only against the Insatiable");
    private static readonly Option<string?> InsatiableTeacherSaves = Opt.Maybe<string?>("--insatiable-teacher-f-net",
        "PIMC potion value net used only against the Insatiable");
    private static readonly Option<string?> InsatiableBranches = Opt.Maybe<string?>("--insatiable-branches",
        "JSON with one {obs_hash, action} play per run id, for matched Insatiable rollouts");
    private static readonly Option<string?> InsatiableRankerFile = Opt.Maybe<string?>("--insatiable-ranker",
        "compact ranking coefficients for card plays against the Insatiable");
    private static readonly Option<int?> N = Opt.Maybe<int?>("--n", "runs (default: 1, or the rest of --seeds)");
    private static readonly Option<int> Start = Opt.Of("--start", 0, "the first run's index");
    private static readonly Option<int> Seed = Opt.Of("--seed", 1, "the seed base, without --seeds");
    private static readonly Option<int> Asc = Opt.Of("--asc", 0, "the ascension");
    private static readonly Option<PlayEnvironment> Env = Opt.Of("--env", PlayEnvironment.NoSL, "the environment");
    private static readonly Option<int> MaxDecisions = Opt.Of("--max-decisions", 20_000, "a run stops here, truncated");
    private static readonly Option<bool> Check = Opt.Of("--check", false, "plays each seed again over the wire and compares, and replays each node from its checkpoint");
    private static readonly Option<bool> Trace = Opt.Of("--trace", false, "prints every decision");
    private static readonly Option<bool> Obs = Opt.Of("--obs", false, "prints every observation");
    private static readonly Option<string?> Log = Opt.Maybe<string?>("--log", "writes Harness's decision log, one JSON line per decision");
    private static readonly Option<string?> Records = Opt.Maybe<string?>("--records", "writes one run record per line");
    private static readonly Option<bool> EventLines = Opt.Of("--event-lines", false,
        "NoSL self-play with --log (pimc, l0): each event option whose result its button does not show is also played out on the node's clone " +
        "as NoSL plays it, for V's training; the answers never read the clone (plans/2026-11-18-1340-nosl-v0.md, 3.3)");
    private static readonly Option<string?> AutoWin = Opt.Maybe<string?>("--auto-win",
        "acts, numbered from 1 as the game shows them, such as 1,2: their plain monster fights, an event's included, are won at their start " +
        "(the game's win command) with their rewards, so only elites and bosses are fought there; for self-play, as no report or gate takes such a run");
    private static readonly Option<string?> Mode = Opt.Maybe<string?>("--mode",
        "the game mode: dread, which the game plays at ascension 10 only (--asc 10); the standard game if not given");
    private static readonly Option<bool> Progress = Opt.Of("--progress", false,
        "prints a line each time the run reaches a new floor (progress FLOOR HP MAXHP): what the mod's race shows as it goes");
    private static readonly Option<bool> RewardHeuristic = Opt.Of("--reward-heuristic", false,
        "give Ironclad first-act card rewards a simple pick rule (NoSL, macro l0)");
    private static readonly Option<double> LowHpUpgradePenalty = Opt.Of("--low-hp-upgrade-penalty", 0.0,
        "maximum fractional reduction to smithing's score below half health when healing is available (NoSL, macro l0)");
    private static readonly Option<string?> FirstLowHpRest = Opt.Maybe<string?>("--first-low-hp-rest",
        "sample a branch by choosing heal or smith at the first low-HP campfire offering both (NoSL, macro l0)")
        .AcceptOnlyFromAmong("heal", "smith");
    private static readonly Option<string?> ActTwoPotionBranch = Opt.Maybe<string?>("--act-two-potion-branch",
        "sample using the first promising second-act boss potion now or on the next turn")
        .AcceptOnlyFromAmong("now", "wait");
    private static readonly Option<double> BossPrepHealWeight = Opt.Of("--boss-prep-heal-weight", 0.0,
        "add healing fraction times this weight to the healing score multiplier below 60% HP immediately before a boss (capped at 15%)");
    private static readonly Option<string?> SecondBossPrepRest = Opt.Maybe<string?>("--second-boss-prep-rest",
        "sample healing or smithing below 60% HP at the last campfire before the second-act boss")
        .AcceptOnlyFromAmong("heal", "smith");
    private static readonly Option<double> ShopDiscount = Opt.Of("--shop-discount", 0.0,
        "value a shop's buy and removal at this share of its price off, 0 to under 1 (NoSL, macro l0)");
    private static readonly Option<string?> CombatScorer = Opt.Maybe<string?>("--combat-scorer", "the compact ONNX scorer for tactical-lookahead");
    private static readonly Option<bool> CombatSamples = Opt.Of("--combat-samples", false,
        "log nearby elite and boss plays for training (with --log and --records); tactical-lookahead explores, pimc keeps the teacher's picks");
    private static readonly Option<double> ScorerMargin = Opt.Of("--scorer-margin", 0.0,
        "the scorer must outscore the rule pick by this much to override it (0: any lead)");
    private static readonly Option<double> ScorerBand = Opt.Of("--scorer-band", 8.0,
        "rule-score window the tactical lookahead keeps for the scorer and combat samples, 8 by default");
    private static readonly ChampionArgs Champion = new(file: true);
    private static readonly LoadoutArgs Loadout = new();

    public static Command Command()
    {
        var command = Opt.Command("run", "whole runs through Harness",
            [Seeds, RouteBranches, FirstActEliteDetour, LowHpEliteDetour, EarlierCampfireDetour, BossPromptBranches, BossPromptScore, SecondBossDepth, InsatiableRules, InsatiableTeacherNet,
                InsatiableTeacherSaves, InsatiableBranches, InsatiableRankerFile, N, Start, Seed, Asc, Env, MaxDecisions, Check, Trace, Obs, Log, Records, EventLines, AutoWin, Mode, Progress,
                RewardHeuristic, LowHpUpgradePenalty, FirstLowHpRest, ActTwoPotionBranch, BossPrepHealWeight, SecondBossPrepRest, ShopDiscount,
                CombatScorer, CombatSamples, ScorerBand, ScorerMargin],
            Champion.Options, Loadout.Options);
        command.SetAction(Cli.Game(Run));
        return command;
    }

    private static int Run(ParseResult r, Pump pump)
    {
        var seedFile = r.GetValue(Seeds);
        var seeds = seedFile != null ? EvalReport.ReadSeeds(seedFile) : null;
        int start = r.GetValue(Start);
        int n = r.GetValue(N) ?? (seeds == null ? 1 : seeds.Count - start);
        if (seeds != null && start + n > seeds.Count) throw new CliException($"{seedFile} has {seeds.Count} seeds, not {start + n}");
        int seed = r.GetValue(Seed);
        int asc = r.GetValue(Asc);
        var autoWin = Acts(r.GetValue(AutoWin));
        var mode = GameModeOf(r.GetValue(Mode), asc);
        int maxDecisions = r.GetValue(MaxDecisions);
        _progress = r.GetValue(Progress);
        var env = r.GetValue(Env);
        bool check = r.GetValue(Check);
        bool trace = r.GetValue(Trace);
        bool printObservations = r.GetValue(Obs);
        bool observe = check || printObservations;
        double upgradePenalty = r.GetValue(LowHpUpgradePenalty);
        if (upgradePenalty is not (>= 0 and < 1))
            throw new CliException("--low-hp-upgrade-penalty must be at least 0 and less than 1");
        var bossHealWeight = r.GetValue(BossPrepHealWeight);
        if (bossHealWeight is not (>= 0 and <= 1)) throw new CliException("--boss-prep-heal-weight must be between 0 and 1");
        var shopDiscount = r.GetValue(ShopDiscount);
        if (shopDiscount is not (>= 0 and < 1)) throw new CliException("--shop-discount must be at least 0 and less than 1");
        var teacherNetPath = r.GetValue(InsatiableTeacherNet);
        var teacherSavesPath = r.GetValue(InsatiableTeacherSaves);
        if ((teacherNetPath is null) != (teacherSavesPath is null))
            throw new CliException("Both Insatiable teacher net options are required together");
        var champion = Champion.Read(r) with
        {
            RewardHeuristic = r.GetValue(RewardHeuristic), LowHpUpgradePenalty = upgradePenalty,
            FirstLowHpRest = r.GetValue(FirstLowHpRest)?.ToUpperInvariant(),
            ActTwoPotionBranch = r.GetValue(ActTwoPotionBranch),
            BossPrepHealWeight = bossHealWeight,
            SecondBossPrepRest = r.GetValue(SecondBossPrepRest)?.ToUpperInvariant(),
            RouteBranches = r.GetValue(RouteBranches) is { } routeFile
                ? ProtocolJson.Deserialize<Dictionary<string, ForcedMapChoice>>(File.ReadAllText(routeFile)) : null,
            FirstActEliteDetour = r.GetValue(FirstActEliteDetour),
            LowHpEliteDetour = r.GetValue(LowHpEliteDetour),
            EarlierCampfireDetour = r.GetValue(EarlierCampfireDetour),
            BossPromptBranches = r.GetValue(BossPromptBranches) is { } promptFile
                ? ProtocolJson.Deserialize<Dictionary<string, ForcedBossPrompt>>(File.ReadAllText(promptFile)) : null,
            BossPromptScore = r.GetValue(BossPromptScore),
            SecondBossDepth = r.GetValue(SecondBossDepth),
            InsatiableRules = r.GetValue(InsatiableRules),
            InsatiableBranches = r.GetValue(InsatiableBranches) is { } branchFile
                ? ProtocolJson.Deserialize<Dictionary<string, ForcedInsatiablePlay>>(File.ReadAllText(branchFile)) : null,
            InsatiableRanker = r.GetValue(InsatiableRankerFile) is { } rankerFile ? InsatiableRanker.Read(rankerFile) : null,
            ShopDiscount = shopDiscount,
        };
        bool insatiableMode = champion.InsatiableRules || teacherNetPath is not null || champion.InsatiableBranches is not null || champion.InsatiableRanker is not null;
        if (insatiableMode && (env != PlayEnvironment.NoSL || champion.Policy != "tactical-lookahead"))
            throw new CliException("Insatiable interventions require NoSL and --policy tactical-lookahead");
        if ((champion.InsatiableRules || champion.InsatiableRanker is not null) &&
            (teacherNetPath is not null || champion.InsatiableBranches is not null || (champion.InsatiableRules && champion.InsatiableRanker is not null)))
            throw new CliException("Rules and trained ranking are separate Insatiable interventions");
        if (teacherNetPath is not null && champion.Value is null)
            throw new CliException("The Insatiable PIMC teacher requires --value");
        using var teacherSaves = teacherSavesPath is null ? null : SavesNet.Read(teacherSavesPath);
        using var teacherNet = teacherNetPath is null ? null : CombatNet.Load(
            ProtocolJson.ReadFile<CombatNetFile>(teacherNetPath), champion.Value!, teacherSaves);
        champion = champion with { InsatiableTeacher = teacherNet };
        var scorerPath = r.GetValue(CombatScorer);
        var combatSamples = r.GetValue(CombatSamples);
        var scorerBand = r.GetValue(ScorerBand);
        var scorerMargin = r.GetValue(ScorerMargin);
        if (scorerMargin is not (>= 0 and <= 400)) throw new CliException("--scorer-margin must be between 0 and 400");
        if (scorerBand is not (>= 0 and <= 400)) throw new CliException("--scorer-band must be between 0 and 400");
        if (scorerPath is not null && (env != PlayEnvironment.NoSL || champion.Policy != "tactical-lookahead"))
            throw new CliException("--combat-scorer requires NoSL and --policy tactical-lookahead");
        if (combatSamples && (env != PlayEnvironment.NoSL || champion.Policy is not ("tactical-lookahead" or "pimc")))
            throw new CliException("--combat-samples requires NoSL and --policy tactical-lookahead or pimc");
        if (combatSamples && (r.GetValue(Log) is null || r.GetValue(Records) is null))
            throw new CliException("--combat-samples requires --log and --records");
        using var scorer = scorerPath is null ? null : new CombatScoreNet(scorerPath);
        champion = champion with { CombatScorer = scorer, CombatSamples = combatSamples, ScorerBand = scorerBand, ScorerMargin = scorerMargin };
        if (champion.RewardHeuristic && (env != PlayEnvironment.NoSL || champion.Macro != "l0"))
            throw new CliException("--reward-heuristic requires NoSL and --macro l0");
        if (upgradePenalty > 0 && (env != PlayEnvironment.NoSL || champion.Macro != "l0"))
            throw new CliException("--low-hp-upgrade-penalty requires NoSL and --macro l0");
        if (champion.FirstLowHpRest != null && (env != PlayEnvironment.NoSL || champion.Macro != "l0"))
            throw new CliException("--first-low-hp-rest requires NoSL and --macro l0");
        if (champion.ActTwoPotionBranch != null && (env != PlayEnvironment.NoSL || champion.Policy != "tactical-lookahead"))
            throw new CliException("--act-two-potion-branch requires NoSL and --policy tactical-lookahead");
        if (champion.BossPromptBranches is not null && (env != PlayEnvironment.NoSL || champion.Policy != "tactical-lookahead" || r.GetValue(Log) is null))
            throw new CliException("--boss-prompt-branches requires NoSL, --policy tactical-lookahead and --log");
        if (champion.BossPromptScore is not null && (env != PlayEnvironment.NoSL || champion.Policy != "tactical-lookahead"))
            throw new CliException("--boss-prompt-score requires NoSL and --policy tactical-lookahead");
        if (champion.SecondBossDepth is < ShortCombatLookahead.DefaultDepth or > 5)
            throw new CliException("--second-boss-depth must be between 3 and 5");
        if (champion.SecondBossDepth != ShortCombatLookahead.DefaultDepth && champion.Policy != "tactical-lookahead")
            throw new CliException("--second-boss-depth requires --policy tactical-lookahead");
        if ((bossHealWeight > 0 || champion.SecondBossPrepRest != null) && (env != PlayEnvironment.NoSL || champion.Macro != "l0"))
            throw new CliException("Boss preparation experiments require NoSL and --macro l0");
        if (champion.FirstLowHpRest != null && champion.SecondBossPrepRest != null)
            throw new CliException("Choose one rest branch experiment per run");
        if (champion.RouteBranches != null && (env != PlayEnvironment.NoSL || champion.Macro != "l0" || r.GetValue(Log) is null))
            throw new CliException("--route-branches requires NoSL, --macro l0 and --log");
        if (champion.FirstActEliteDetour && (env != PlayEnvironment.NoSL || champion.Macro != "l0"))
            throw new CliException("--first-act-elite-detour requires NoSL and --macro l0");
        if (champion.LowHpEliteDetour && (env != PlayEnvironment.NoSL || champion.Macro != "l0"))
            throw new CliException("--first-act-elite-detour-low-hp requires NoSL and --macro l0");
        if (champion.EarlierCampfireDetour && (env != PlayEnvironment.NoSL || champion.Macro != "l0"))
            throw new CliException("--first-act-elite-detour-earlier-campfire requires NoSL and --macro l0");
        if (shopDiscount > 0 && (env != PlayEnvironment.NoSL || champion.Macro != "l0"))
            throw new CliException("--shop-discount requires NoSL and --macro l0");
        // Both flush each line, so a run stopped midway (self-play, mostly) loses at most the line being written.
        using var logFile = r.GetValue(Log) is { } logPath ? new StreamWriter(logPath) { AutoFlush = true } : null;
        using var records = r.GetValue(Records) is { } recordsPath ? new StreamWriter(recordsPath) { AutoFlush = true } : null;
        bool log = check || logFile != null;
        bool eventLines = r.GetValue(EventLines);
        if (champion.Policy == "plan" && env != PlayEnvironment.SL) throw new CliException("plan plays in SL only (--env SL)");
        if (eventLines && (env != PlayEnvironment.NoSL || !champion.LogsEventLines || !log))
            throw new CliException("--event-lines is NoSL self-play's (--env NoSL, pimc and l0) and goes with --log or --check");
        using var workerPool = champion.Pool(eventLines);
        var harness = champion.Harness(workerPool, log, eventLines: eventLines);
        // --check plays each seed again over the wire, to a brain server in this process with the same champion, whose
        // decision log is compared too.
        Dispatcher? served = null;
        using var checkWire = check ? BrainConnection.InProcess(new BrainServer(hello => (served = harness(hello), champion.Shown))) : null;
        Func<Hello, IRunBrain> firstBrain = hello => new LocalBrain(harness(hello));
        // The brain over the wire is the same champion's, which takes nodes as the one here does.
        IRunBrain secondBrain(Hello hello) => WireBrain.Start(checkWire!.Wire, hello, nodes: env == PlayEnvironment.SL || eventLines);
        string character = Loadout.Character(r);
        var loadout = Loadout.Loadout(r);


        var outcomes = new Dictionary<string, int>();
        var surfaces = new Dictionary<string, int>();
        var failures = new Dictionary<string, int>();
        int mismatches = 0, gameErrors = 0, nodes = 0, nodesExact = 0, replans = 0;
        var cloneMs = new List<double>();
        Console.WriteLine($"run: {n} runs in {env}, {champion}, game {HeadlessGame.GameVersion}{HeadlessGame.JitNote}");
        var clock = Stopwatch.StartNew();
        for (int i = start; i < start + n; i++)
        {
            var setup = new RunSetup(character, seeds?[i] ?? GameSeeds.MakeSeed(seed, i), asc, loadout, autoWin, mode);
            var started = clock.Elapsed;
            var first = PlayRun(pump, setup, env, firstBrain, maxDecisions, trace, observe, printObservations);
            if (workerPool != null) first.Errors.AddRange(workerPool.TakeGameErrors());
            foreach (var entry in first.Log) logFile?.WriteLine(ProtocolJson.Serialize(entry));
            var ms = (clock.Elapsed - started).TotalMilliseconds;
            records?.WriteLine(ProtocolJson.Serialize(first.Record with { GameErrors = first.Errors.Count, ElapsedMs = ms }));
            outcomes[first.Outcome] = outcomes.GetValueOrDefault(first.Outcome) + 1;
            foreach (var (surface, count) in first.Record.Surfaces) surfaces[surface] = surfaces.GetValueOrDefault(surface) + count;
            if (first.Failure != null) failures[first.Failure] = failures.GetValueOrDefault(first.Failure) + 1;
            gameErrors += first.Errors.Count;
            replans += first.Replans;
            Console.WriteLine($"#{i} {setup.Seed} {first.Outcome} {first.Summary} decisions {first.Trace.Count} {ms:F0} ms " +
                              (first.Replans > 0 ? $"replans {first.Replans} " : "") +
                              $"maps {string.Join(",", first.MapHashes.Select(h => h.ToString("x16")))}" +
                              (observe ? $" obs {Digest(first.Observations):x16}" : ""));
            if (first.Failure != null) Console.WriteLine($"  failure: {first.Failure}");
            foreach (var e in first.Errors.Take(3)) Console.WriteLine($"  game error: {Logs.FirstLine(e)}");
            if (!check) continue;
            foreach (var wrong in ClonesReplay(pump, first, autoWin, cloneMs))
            {
                (nodes, nodesExact) = (nodes + 1, nodesExact + (wrong == null ? 1 : 0));
                if (wrong != null) Console.WriteLine($"  CLONE MISMATCH: {wrong}");
            }
            var second = PlayRun(pump, setup, env, secondBrain, maxDecisions, trace: false, observe, printObservations: false);
            workerPool?.TakeGameErrors();
            var secondLog = served!.Log;
            // Each decision's observation is shown before its action, so they pair up by index.
            int diverged = Enumerable.Range(0, Math.Min(first.Trace.Count, second.Trace.Count)).FirstOrDefault(k =>
                first.Trace[k] != second.Trace[k] || first.Observations.ElementAtOrDefault(k) != second.Observations.ElementAtOrDefault(k), -1);
            bool same = first.Trace.Count == second.Trace.Count && first.Summary == second.Summary &&
                first.MapHashes.SequenceEqual(second.MapHashes) && first.Observations.SequenceEqual(second.Observations) &&
                ProtocolJson.Serialize(first.Record with { Search = null }) == ProtocolJson.Serialize(second.Record);
            static string Timeless(DecisionEntry e) => ProtocolJson.Serialize(e with { ElapsedMs = 0 });
            bool sameLog = first.Log.Select(Timeless).SequenceEqual(secondLog.Select(Timeless));
            if (diverged < 0 && same && sameLog) continue;
            mismatches++;
            Console.WriteLine(diverged >= 0
                ? first.Trace[diverged] != second.Trace[diverged] ? $"  NOT DETERMINISTIC: decision {diverged}: {first.Trace[diverged]} vs {second.Trace[diverged]}"
                : $"  NOT DETERMINISTIC: observation {diverged} ({first.Trace[diverged]}) differs"
                : !same ? $"  NOT DETERMINISTIC: {first.Trace.Count} vs {second.Trace.Count} decisions; {second.Summary}; {second.Failure}"
                : "  NOT DETERMINISTIC: the decision logs differ");
        }
        clock.Stop();

        int decisions = surfaces.Values.Sum();
        Console.WriteLine($"done in {clock.Elapsed.TotalSeconds:F1}s: {decisions / clock.Elapsed.TotalSeconds:F0} decisions/s");
        Console.WriteLine($"pump idle waits: {pump.IdleWaits} ({pump.IdleWaitTicks} ms)");
        Console.WriteLine("outcomes: " + string.Join(" ", outcomes.OrderByDescending(kv => kv.Value).Select(kv => $"{kv.Key}={kv.Value}")));
        Console.WriteLine("surfaces: " + string.Join(" ", surfaces.OrderByDescending(kv => kv.Value).Select(kv => $"{kv.Key}={kv.Value}")));
        var missing = typeof(Surfaces).GetFields().Select(f => (string)f.GetValue(null)!).Where(s => !surfaces.ContainsKey(s)).ToList();
        if (missing.Count > 0) Console.WriteLine("surfaces never reached: " + string.Join(" ", missing));
        foreach (var (msg, count) in failures.OrderByDescending(kv => kv.Value)) Console.WriteLine($"  failure x{count}: {msg}");
        if (check) Console.WriteLine($"determinism: {n - mismatches}/{n} runs identical on replay over the wire; " +
                                     $"{nodesExact}/{nodes} nodes replay exactly from their checkpoint" +
                                     (cloneMs.Count > 0 ? $" ({cloneMs.Average():F0} ms each, max {cloneMs.Max():F0})" : ""));
        Console.WriteLine($"game Log.Error lines: {gameErrors}" + (workerPool != null ? $"; worker restarts: {workerPool.Restarts}" : "") +
                          (champion.Policy == "plan" ? $"; replans: {replans}" : ""));
        return failures.Count == 0 && mismatches == 0 && nodesExact == nodes && gameErrors == 0 ? 0 : 1;
    }

    /// <summary>
    /// Loads each node's checkpoint of a played run, taken on arrival, and replays the decisions from it to the node's
    /// end. The clone must show the run's observations one for one, and be at its horizon once it has travelled. Returns
    /// for each node what went wrong with it, or null; each load and replay time goes to <paramref name="ms"/>. The clones
    /// keep the run's rule, <paramref name="autoWin"/>.
    /// </summary>
    private static List<string?> ClonesReplay(Pump pump, RunResult run, IReadOnlyList<int>? autoWin, List<double> ms)
    {
        var starts = run.Nodes.Select(n => n.Start).ToList();
        int EndOf(int at) => starts.FirstOrDefault(s => s > at, run.Trace.Count);
        var results = new List<string?>();
        foreach (var ((save, start), k) in run.Nodes.Select((n, k) => (n, k)))
        {
            string where = $"node {k}";
            int end = EndOf(start);
            bool last = end == run.Trace.Count;
            var seen = new List<ulong>();
            string? wrong;
            var clock = Stopwatch.StartNew();
            try
            {
                var clone = new NodeClone(save, [.. run.Trace.Skip(start).Take(end - start)], autoWin);
                using var session = RunSession.Load(pump, clone, Unasked.Instance, Unasked.Instance, Unasked.Instance,
                    obs => seen.Add(ProtocolJson.Hash(obs)));
                int differs = Enumerable.Range(0, end - start).FirstOrDefault(i => seen.ElementAtOrDefault(i) != run.Observations[start + i], -1);
                wrong = differs >= 0 ? $"observation {start + differs} ({run.Trace[start + differs]}) differs"
                    : seen.Count != end - start ? $"{seen.Count} observations, not {end - start}"
                    : !last && !session.AtHorizon ? "not at its horizon after travelling"
                    : null;
                if (wrong == null && !last)
                {
                    try
                    {
                        session.Step();
                        wrong = "stepped past its horizon";
                    }
                    catch (InvalidOperationException) { }
                }
            }
            catch (Exception e)
            {
                wrong = $"{e.GetType().Name}: {Logs.FirstLine(e.Message)}";
            }
            ms.Add(clock.Elapsed.TotalMilliseconds);
            if (HeadlessGame.TakeErrors() is [var error, ..]) wrong ??= $"game error: {Logs.FirstLine(error)}";
            results.Add(wrong == null ? null : $"{where} (decisions {start}..{end - 1}): {wrong}");
        }
        return results;
    }

    /// <summary>Policies for a clone that replays everything: asking one means the recording ran out.</summary>
    internal sealed class Unasked : ICombatPolicy, IChoicePolicy, IMacroPolicy
    {
        public static readonly Unasked Instance = new();

        public CombatAction Choose(CombatDecision decision) => throw Exhausted();

        ChoiceAnswer IChoicePolicy.Choose(ChoiceDecision decision) => throw Exhausted();

        public MacroAnswer Choose(MacroDecision decision) => throw Exhausted();

        private static InvalidOperationException Exhausted() => new("asked beyond the recording");
    }

    /// <param name="Observations">Per decision, its observation's hash (when observing).</param>
    /// <param name="Log">Harness's decision log, when logging in this process.</param>
    /// <param name="Record">The run's record, its game errors and time still to fill in.</param>
    /// <param name="Nodes">Each node's checkpoint and where its decisions begin in the trace (when observing).</param>
    private sealed record RunResult(string Outcome, string Summary, IReadOnlyList<string> Trace, IReadOnlyList<ulong> MapHashes,
        IReadOnlyList<ulong> Observations, IReadOnlyList<DecisionEntry> Log, string? Failure, List<string> Errors, RunRecord Record,
        IReadOnlyList<(string Save, int Start)> Nodes, int Replans);

    /// <summary>
    /// One run to the end (or the decision cap), against the brain that <paramref name="brains"/> gives for the run's
    /// hello: its id is a hash of the seed, so the seed alone gives the same run.
    /// Observing checks that each observation survives a JSON round trip, and keeps its hash.
    /// </summary>
    private static RunResult PlayRun(Pump pump, RunSetup setup, PlayEnvironment env, Func<Hello, IRunBrain> brains, int maxDecisions, bool trace,
        bool observe, bool printObservations)
    {
        var hello = new Hello(HeadlessGame.GameVersion, env.ToString(), "worker",
            new RunHeader(RunHeader.IdOf(setup.Seed), setup.Character, setup.Ascension));
        IRunBrain? brain = null;
        var observations = new List<ulong>();
        var nodes = new List<(string Save, int Start)>();
        RunSession? session = null;
        RunResult result;
        try
        {
            brain = brains(hello);
            var export = brain.TakesNodes ? new NodeExport(brain) : null;
            Action<Observation>? observed = !observe ? null : obs =>
            {
                var json = ProtocolJson.Serialize(obs);
                if (ProtocolJson.Serialize(ProtocolJson.Deserialize<Observation>(json)) != json) throw new InvalidOperationException($"observation does not round-trip: {json}");
                if (printObservations) Console.WriteLine($"  obs {observations.Count}: {json}");
                observations.Add(ProtocolJson.Hash(obs));
            };
            IRunBrain player = export ?? brain;
            session = RunSession.Start(pump, setup, player, player, player, observed);
            if (export != null) export.Session = session;
            int printed = 0, floor = -1;
            while (!session.IsOver && session.Trace.Count < maxDecisions)
            {
                if (_progress && session.Run.TotalFloor != floor)
                {
                    floor = session.Run.TotalFloor;
                    Console.WriteLine($"progress {floor} {session.Player.Creature.CurrentHp} {session.Player.Creature.MaxHp}");
                }
                if (observe && (nodes.Count == 0 || nodes[^1].Start != session.NodeStart)) nodes.Add((session.Clone().Save, session.NodeStart));
                session.Step();
                if (!trace) continue;
                for (; printed < session.Trace.Count; printed++) Console.WriteLine($"  {printed}: {session.Trace[printed]}");
            }
            result = Result(session.Won ? "won" : session.IsOver ? "lost" : "truncated", null);
        }
        catch (Exception e)
        {
            Logs.Sim.LogError(e, "run {Seed} failed", setup.Seed);
            result = Result("failed", $"{e.GetType().Name}: {Logs.FirstLine(e.Message)}");
        }
        finally
        {
            session?.Dispose();
        }
        brain?.End(new RunEnd(result.Outcome == "won", result.Record.Floor, result.Outcome), result.Failure);
        return result;

        RunResult Result(string outcome, string? failure)
        {
            var steps = session?.Trace.ToList() ?? [];
            var surfaces = steps.GroupBy(s => s[..s.IndexOf(' ')]).ToDictionary(g => g.Key, g => g.Count());
            var config = new RunConfig(HeadlessGame.GameVersion, Program.Commit, brain?.Champion ?? "none", hello.Env, setup.AutoWin, Observe.Mode(setup.Mode));
            var player = session?.Player;
            var record = new RunRecord(config, setup.Seed, setup.Character, setup.Ascension, outcome,
                session?.Run.CurrentActIndex ?? 0, session?.Run.TotalFloor ?? 0, player?.Creature.CurrentHp ?? 0, player?.Creature.MaxHp ?? 0,
                player?.Gold ?? 0, session?.Combats.ToList() ?? [], surfaces, new Dictionary<string, int>(brain?.Brains ?? new Dictionary<string, int>()),
                session?.CardRewards ?? 0, session?.CardRewardsSkipped ?? 0, 0, failure, 0, hello.Run.RunId, brain?.Search);
            return new(outcome, session?.Summary() ?? "", steps, session?.MapHashes.ToList() ?? [], observations, brain?.Log.ToList() ?? [], failure,
                HeadlessGame.TakeErrors(), record, nodes, brain?.Replans ?? 0);
        }
    }

    /// <summary>--progress: a line at each new floor.</summary>
    private static bool _progress;

    /// <summary>--auto-win's acts as the run's rule: indexes from 0, in order, each once; null for none.</summary>
    private static IReadOnlyList<int>? Acts(string? text)
    {
        if (string.IsNullOrWhiteSpace(text)) return null;
        int count = MegaCrit.Sts2.Core.Models.ModelDb.ActsByIndex.Count;
        var acts = text.Split(',').Select(a => int.TryParse(a, out int act) && act >= 1 && act <= count ? act - 1
            : throw new CliException($"--auto-win takes acts from 1 to {count}, such as 1,2; not {a}")).Distinct().Order().ToList();
        return acts;
    }

    /// <summary>The game mode of <c>--mode</c>: the standard game, or the Dread mode at ascension 10, where its lobby puts it.</summary>
    internal static GameMode GameModeOf(string? text, int asc)
    {
        if (string.IsNullOrWhiteSpace(text)) return GameMode.Standard;
        if (!text.Equals("dread", StringComparison.OrdinalIgnoreCase)) throw new CliException($"--mode takes dread, not {text}");
        if (asc != 10) throw new CliException($"the game plays the Dread mode at ascension 10 only, not {asc} (--asc 10)");
        return GameMode.Dread;
    }

    /// <summary>One hash for a run's observation hashes, to compare runs across processes.</summary>
    private static ulong Digest(IEnumerable<ulong> hashes)
    {
        ulong digest = 14695981039346656037;
        foreach (var h in hashes) digest = (digest ^ h) * 1099511628211;
        return digest;
    }
}
