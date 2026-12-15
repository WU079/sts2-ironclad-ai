"""Summarize the three fixed 32-seed runs. The 8-game pilot is excluded."""
import gzip
import json
import math
import statistics
from collections import Counter
from pathlib import Path

D = Path(__file__).resolve().parent
SEEDS = (D / "seeds.txt").read_text().splitlines()
TAGS = {"control": "原版", "loop": "全循环版", "light": "弱修正版"}
NETS = {"control": "c-ours-2177-reg", "loop": "c-loop-115", "light": "c-loop-light-115"}


def read(tag):
    rows = [json.loads(line) for p in sorted(D.glob(f"{tag}-*-records.jsonl")) for line in p.read_text().splitlines()]
    assert len(rows) == len(SEEDS) == len(set(SEEDS)) == 32
    assert [r["seed"] for r in rows] == SEEDS
    for r in rows:
        assert r["config"] == rows[0]["config"] and r["config"]["game"] == "v0.115.0"
        assert NETS[tag] in r["config"]["champion"]
        assert r["character"] == "Ironclad" and r["ascension"] == 0
        assert r["outcome"] in ("won", "lost") and not r.get("failure") and r["game_errors"] == 0
    return rows


def won(r):
    return r["outcome"] == "won"


def final(r, act=2):
    return next((c for c in r["combats"] if c["room"] == "Boss" and c["act"] == act), None)


def metrics(rows):
    wins = sum(map(won, rows))
    boss = []
    for act in range(3):
        fights = [c for r in rows if (c := final(r, act))]
        boss.append({"reached": len(fights), "won": sum(not c["end"]["died"] for c in fights)})
    return dict(games=len(rows), wins=wins, win_rate=wins/len(rows), avg_floor=statistics.mean(r["floor"] for r in rows),
                bosses=boss, elapsed_mean_s=statistics.mean(r["elapsed_ms"] for r in rows)/1000,
                combat_decisions=sum(r["surfaces"]["combat"] for r in rows),
                failed_encounters=Counter(r["combats"][-1]["encounter"] for r in rows if not won(r) and r["combats"] and r["combats"][-1]["end"]["died"]),
                errors=sum(r["game_errors"] for r in rows))


def first_diff(a, b):
    for x,y in zip(a["combats"],b["combats"]):
        if x != y:
            return {"floor": x["floor"], "original": x, "candidate": y}
    return None


def paired(old, new):
    gained = [a["seed"] for a,b in zip(old,new) if not won(a) and won(b)]
    dropped = [a["seed"] for a,b in zip(old,new) if won(a) and not won(b)]
    n = len(gained) + len(dropped)
    # Two-sided exact McNemar test conditional on the discordant pairs.
    p = min(1.0, 2*sum(math.comb(n,i) for i in range(min(len(gained),len(dropped))+1))/2**n)
    common = [(a,b) for a,b in zip(old,new) if final(a) and final(b)]
    return dict(gained=gained, dropped=dropped, retained=sum(won(a) and won(b) for a,b in zip(old,new)),
                net_wins=len(gained)-len(dropped), exact_p=p,
                avg_floor_delta=statistics.mean(b["floor"]-a["floor"] for a,b in zip(old,new)),
                both_reached_final=len(common), old_wins_on_common=sum(won(a) for a,b in common),
                new_wins_on_common=sum(won(b) for a,b in common),
                old_only_final=sum(bool(final(a)) and not final(b) for a,b in zip(old,new)),
                new_only_final=sum(bool(final(b)) and not final(a) for a,b in zip(old,new)),
                same_combat_records=sum(a["combats"]==b["combats"] for a,b in zip(old,new)))


def outcome(r):
    return {"outcome":r["outcome"], "floor":r["floor"], "elapsed_ms":r["elapsed_ms"],
            "final_boss":final(r), "last_fight":r["combats"][-1] if r["combats"] else None}


def before_first_hard_fight(r):
    prefix = []
    for c in r["combats"]:
        if c["room"] in ("Boss", "Elite"):
            prefix.append({k:v for k,v in c.items() if k != "end"})
            break
        prefix.append(c)
    return prefix


def collect():
    runs = {tag:read(tag) for tag in TAGS}
    for tag,rows in runs.items():
        for a,b in zip(runs["control"],rows):
            assert a["run_id"] == b["run_id"]
            config = b["config"].copy()
            config["champion"] = config["champion"].replace(NETS[tag], NETS["control"])
            assert a["config"] == config
    summary = {tag:metrics(rows) for tag,rows in runs.items()}
    pairs = {f"{a}_to_{b}":paired(runs[a],runs[b]) for a,b in
             [("control","loop"), ("control","light"), ("loop","light")]}
    rows = []
    for i,seed in enumerate(SEEDS):
        rows.append({"seed":seed, **{tag:outcome(v[i]) for tag,v in runs.items()},
                     "first_different_record": {k:first_diff(runs["control"][i],runs[k][i]) for k in ("loop","light")}})
    pilot = json.loads(gzip.decompress((D / "c-loop-light-115.json.gz").read_bytes()))
    ctx = set(pilot["vocab"]["context"])
    eligible = lambda c: c["encounter"].endswith(("_BOSS","_ELITE")) and "encounter:" + c["encounter"] in ctx
    gates = {
        "eligible_runs":sum(any(eligible(c) for c in r["combats"]) for r in runs["light"]),
        "eligible_encounters":sum(eligible(c) for r in runs["light"] for c in r["combats"]),
        "prefix_mismatches":[a["seed"] for a,b in zip(runs["control"],runs["light"])
                             if before_first_hard_fight(a) != before_first_hard_fight(b)],
        "mismatch":[(r["seed"], c["floor"], c["encounter"]) for r in runs["light"] for c in r["combats"]
                    if eligible(c) != (c["room"] in ("Boss","Elite"))],
    }
    return {"config": {k:v[0]["config"] for k,v in runs.items()},
            "seed_check":json.loads((D/"seed-check.json").read_text()), "summary":summary, "paired":pairs,
            "light_gating":gates, "light_settings":pilot["trained"]["settings"],
            "offline":json.loads((D/"offline-check.json").read_text()), "games":rows}

def markdown(results):
    lines = [
        "# 铁甲战士 A0 循环修正对照",
        "",
        "三个版本分别跑相同的 32 个新种子，共 96 局。上次的 8 个种子未计入。本轮固定 v0.115.0、NoSL、PIMC 4×180、局外网、药水网和低血升级惩罚 0.15。",
        "",
        "全循环版对普通战和精英战取第 2 次循环的结果，对 Boss 取第 4 次。弱修正版复用同一组参数，普通战取原版结果，精英和 Boss 在原版隐藏向量上加回 25% 的循环修正。没有额外训练。静态 ONNX 仍计算 4 次循环。",
        "",
        "| 版本 | 通关 | 通关率 | 平均层数 | 第一幕 Boss | 第二幕 Boss | 第三幕 Boss |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for tag,s in results["summary"].items():
        stages = " | ".join(f"{a['won']}/{a['reached']}" for a in s["bosses"])
        lines.append(f"| {TAGS[tag]} | {s['wins']}/32 | {s['win_rate']:.2%} | {s['avg_floor']:.2f} | {stages} |")
    lines += ["", "Boss 栏为击败次数 / 遭遇次数。各版本到达 Boss 的种子可能不同。",
              "", "## 相同种子的胜负变化", "",
              "| 比较 | 保住胜局 | 由负转胜 | 由胜转负 | 净增胜局 | 双侧精确 p 值 |",
              "|---|---:|---:|---:|---:|---:|"]
    for key, s in results["paired"].items():
        a,b = key.split("_to_")
        lines.append(f"| {TAGS[a]} → {TAGS[b]} | {s['retained']} | {len(s['gained'])} | {len(s['dropped'])} | {s['net_wins']:+d} | {s['exact_p']:.3f} |")
    g = results["light_gating"]
    lines += ["", "p 值来自配对 McNemar 精确检验，未做多重比较校正。32 组样本适合初筛，单局对应 3.125 个百分点。",
              "", "## 最终 Boss 对照", "",
              "| 比较 | 都到达 | 仅前者到达 | 仅后者到达 | 都到达时前者胜场 | 都到达时后者胜场 |",
              "|---|---:|---:|---:|---:|---:|"]
    for key, s in results["paired"].items():
        a,b = key.split("_to_")
        lines.append(f"| {TAGS[a]} → {TAGS[b]} | {s['both_reached_final']} | {s['old_only_final']} | {s['new_only_final']} | {s['old_wins_on_common']} | {s['new_wins_on_common']} |")
    lines += ["", "同一个种子走到最终 Boss 时，血量、卡组、遗物和药水都可能不同。这里按种子描述结果，无法单独衡量同一战斗局面的出牌水平。",
              "", f"弱修正版有 {g['eligible_runs']} 局遇到目标战斗，涉及 {g['eligible_encounters']} 场。按遭遇编号识别与房间类型不符的有 {len(g['mismatch'])} 场。遇到目标战斗不一定改变出牌。",
              "", f"从开局到首场精英或 Boss 战入场，弱修正版与原版的战斗记录有 {len(g['prefix_mismatches'])} 局出现差异。战斗记录包含遭遇、血量和药水数量，未记录逐张出牌。",
              "", "## 64 局教师记录上的预测损失", "",
              "这里只对已有记录打分。数值越低越好。", "",
              "| 房间 | 回合数 | 原版 | 全循环版 | 弱修正版 |","|---|---:|---:|---:|---:|"]
    for key,s in results["offline"]["loss"].items():
        lines.append(f"| {key} | {s['round_starts']} | {s['control']:.4f} | {s['loop']:.4f} | {s['light']:.4f} |")
    lines += ["", "## 逐局结果", "", "未通关的格子标出结束楼层和最后一场遭遇。", "",
              "| 种子 | 原版 | 全循环版 | 弱修正版 |", "|---|---|---|---|"]
    for row in results["games"]:
        cells = []
        for tag in TAGS:
            r = row[tag]
            encounter = (r["last_fight"] or {}).get("encounter", "")
            cells.append("**通关**" if r["outcome"]=="won" else f"{r['floor']} 层 {encounter}")
        lines.append("| " + " | ".join([row["seed"],*cells]) + " |")
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    result = collect()
    (D/"summary.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    (D/"report.md").write_text(markdown(result),encoding="utf-8")
    for key in ("summary", "paired", "light_gating"):
        print(key, result[key])
