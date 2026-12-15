# 铁甲战士 A0 循环修正对照

三个版本分别跑相同的 32 个新种子，共 96 局。上次的 8 个种子未计入。本轮固定 v0.115.0、NoSL、PIMC 4×180、局外网、药水网和低血升级惩罚 0.15。

全循环版对普通战和精英战取第 2 次循环的结果，对 Boss 取第 4 次。弱修正版复用同一组参数，普通战取原版结果，精英和 Boss 在原版隐藏向量上加回 25% 的循环修正。没有额外训练。静态 ONNX 仍计算 4 次循环。

| 版本 | 通关 | 通关率 | 平均层数 | 第一幕 Boss | 第二幕 Boss | 第三幕 Boss |
|---|---:|---:|---:|---:|---:|---:|
| 原版 | 8/32 | 25.00% | 34.81 | 25/29 | 17/21 | 8/13 |
| 全循环版 | 11/32 | 34.38% | 36.75 | 26/29 | 19/22 | 11/18 |
| 弱修正版 | 10/32 | 31.25% | 35.94 | 25/29 | 18/22 | 10/16 |

Boss 栏为击败次数 / 遭遇次数。各版本到达 Boss 的种子可能不同。

## 相同种子的胜负变化

| 比较 | 保住胜局 | 由负转胜 | 由胜转负 | 净增胜局 | 双侧精确 p 值 |
|---|---:|---:|---:|---:|---:|
| 原版 → 全循环版 | 6 | 5 | 2 | +3 | 0.453 |
| 原版 → 弱修正版 | 8 | 2 | 0 | +2 | 0.500 |
| 全循环版 → 弱修正版 | 6 | 4 | 5 | -1 | 1.000 |

p 值来自配对 McNemar 精确检验，未做多重比较校正。32 组样本适合初筛，单局对应 3.125 个百分点。

## 最终 Boss 对照

| 比较 | 都到达 | 仅前者到达 | 仅后者到达 | 都到达时前者胜场 | 都到达时后者胜场 |
|---|---:|---:|---:|---:|---:|
| 原版 → 全循环版 | 12 | 1 | 6 | 7 | 7 |
| 原版 → 弱修正版 | 13 | 0 | 3 | 8 | 9 |
| 全循环版 → 弱修正版 | 15 | 3 | 1 | 8 | 9 |

同一个种子走到最终 Boss 时，血量、卡组、遗物和药水都可能不同。这里按种子描述结果，无法单独衡量同一战斗局面的出牌水平。

弱修正版有 30 局遇到目标战斗，涉及 128 场。按遭遇编号识别与房间类型不符的有 0 场。遇到目标战斗不一定改变出牌。

从开局到首场精英或 Boss 战入场，弱修正版与原版的战斗记录有 0 局出现差异。战斗记录包含遭遇、血量和药水数量，未记录逐张出牌。

## 64 局教师记录上的预测损失

这里只对已有记录打分。数值越低越好。

| 房间 | 回合数 | 原版 | 全循环版 | 弱修正版 |
|---|---:|---:|---:|---:|
| all | 5852 | 1.9224 | 1.9173 | 1.9207 |
| Monster | 3847 | 1.6310 | 1.6282 | 1.6310 |
| Elite | 651 | 2.5113 | 2.5090 | 2.5098 |
| Boss | 1354 | 2.4670 | 2.4543 | 2.4604 |

## 逐局结果

未通关的格子标出结束楼层和最后一场遭遇。

| 种子 | 原版 | 全循环版 | 弱修正版 |
|---|---|---|---|
| 5AYA2SLDCCSC | 6 层 SLUDGE_SPINNER_WEAK | 6 层 SLUDGE_SPINNER_WEAK | 6 层 SLUDGE_SPINNER_WEAK |
| WHYJWYD5ALDX | **通关** | **通关** | **通关** |
| XZLYMGGQFLHA | 14 层 SEWER_CLAM_NORMAL | 15 层 SEAPUNK_NORMAL | 14 层 SEWER_CLAM_NORMAL |
| ANFD1F4V9AGR | 40 层 MECHA_KNIGHT_ELITE | 48 层 TEST_SUBJECT_BOSS | 48 层 TEST_SUBJECT_BOSS |
| GGPGDYSEE9GC | 17 层 VANTOM_BOSS | 33 层 KAISER_CRAB_BOSS | 17 层 VANTOM_BOSS |
| 7PNQ74L6BH3X | 31 层 INFESTED_PRISMS_ELITE | **通关** | 48 层 QUEEN_BOSS |
| 74B4YNNRGH69 | 8 层 HAUNTED_SHIP_NORMAL | 8 层 HAUNTED_SHIP_NORMAL | 8 层 HAUNTED_SHIP_NORMAL |
| 312UH1QRN1CF | 23 层 EXOSKELETONS_WEAK | 23 层 EXOSKELETONS_WEAK | 23 层 EXOSKELETONS_WEAK |
| BDJDJPKL4DZM | 48 层 AEONGLASS_BOSS | 48 层 AEONGLASS_BOSS | 48 层 AEONGLASS_BOSS |
| 1296PR63R7ZM | **通关** | **通关** | **通关** |
| 21603DFX6MPJ | **通关** | 24 层 OVICOPTER_NORMAL | **通关** |
| E7T0T8XSQY2F | 43 层 KNIGHTS_ELITE | 48 层 QUEEN_BOSS | **通关** |
| CXND9U4P438L | 48 层 AEONGLASS_BOSS | 48 层 AEONGLASS_BOSS | 48 层 AEONGLASS_BOSS |
| MUNJJZ22UB3M | **通关** | **通关** | **通关** |
| 3L91UJ007BYH | 40 层 CONSTRUCT_MENAGERIE_NORMAL | 40 层 CONSTRUCT_MENAGERIE_NORMAL | 40 层 CONSTRUCT_MENAGERIE_NORMAL |
| 1Z5CNFTST16F | 33 层 THE_INSATIABLE_BOSS | 33 层 THE_INSATIABLE_BOSS | 33 层 THE_INSATIABLE_BOSS |
| P3CKL0AQ60XL | 40 层 CONSTRUCT_MENAGERIE_NORMAL | 17 层 VANTOM_BOSS | 46 层 MECHA_KNIGHT_ELITE |
| YZDQU593V8TM | 48 层 TEST_SUBJECT_BOSS | 48 层 TEST_SUBJECT_BOSS | **通关** |
| ER075Q7188NH | 48 层 TEST_SUBJECT_BOSS | 48 层 TEST_SUBJECT_BOSS | 48 层 TEST_SUBJECT_BOSS |
| 308DJT30X33S | **通关** | 48 层 QUEEN_BOSS | **通关** |
| LVWPR8K58A1C | 33 层 KNOWLEDGE_DEMON_BOSS | 17 层 WATERFALL_GIANT_BOSS | 33 层 KNOWLEDGE_DEMON_BOSS |
| PHBYA9EQWS3U | 17 层 WATERFALL_GIANT_BOSS | **通关** | 17 层 WATERFALL_GIANT_BOSS |
| TSDMGDUBNBY0 | 33 层 KNOWLEDGE_DEMON_BOSS | 33 层 KNOWLEDGE_DEMON_BOSS | 33 层 KNOWLEDGE_DEMON_BOSS |
| YX3APJW6M7L1 | 33 层 THE_INSATIABLE_BOSS | **通关** | 33 层 THE_INSATIABLE_BOSS |
| D8H57V52M0Y2 | **通关** | **通关** | **通关** |
| JE6UF07WLWK3 | **通关** | **通关** | **通关** |
| 4X4TSK1CQ8NZ | 17 层 VANTOM_BOSS | **通关** | 17 层 VANTOM_BOSS |
| 93UG0Q37P4A1 | 48 层 AEONGLASS_BOSS | **通关** | 48 层 AEONGLASS_BOSS |
| 00VH2301Q422 | **通关** | **通关** | **通关** |
| KZAU65RZLLV3 | 23 层 BOWLBUGS_NORMAL | 24 层 OVICOPTER_NORMAL | 23 层 BOWLBUGS_NORMAL |
| RPH4MTXCTCS0 | 17 层 LAGAVULIN_MATRIARCH_BOSS | 17 层 LAGAVULIN_MATRIARCH_BOSS | 17 层 LAGAVULIN_MATRIARCH_BOSS |
| AMXGRVMAPUK0 | 22 层 MYSTERIOUS_KNIGHT_EVENT_ENCOUNTER | 22 层 MYSTERIOUS_KNIGHT_EVENT_ENCOUNTER | 22 层 MYSTERIOUS_KNIGHT_EVENT_ENCOUNTER |
