# 杀戮尖塔 2 · 铁甲战士 A0 本地 AI

[下载完整 ZIP](https://github.com/WU079/sts2-ironclad-ai/archive/refs/heads/main.zip) · [128 局 CompactLoop 报告](results/compact-loop-report.md) · [早期 32 局报告](results/report.md) · [模型校验值](SHA256SUMS) · [战斗循环网络](overlay/learn/combat/net.py) · [局外/药水循环网络](overlay/learn/v/net.py)

面向《杀戮尖塔 2》v0.115.0 的本地训练和无界面评测项目。基于 [Spire Zero](https://github.com/shinnku-nikaidou/spire-zero/tree/fdbfe56b538d7b9323aa55ea25ab401b61a857d4)，用权重共享的紧凑循环神经网络（`CompactLoopNet`）评估战斗（`c`）、药水（`f`）与局外构筑/路线（`v`）。全部训练在单张 RTX 3080 上完成（单网训练显存峰值 < 150 MiB），模拟器在 CPU 上做 PIMC 搜索与 ONNX 推理。

下载包内包含新版 **6.53 MB CompactLoop 三件套**（推荐）、早期原版与循环修正基线模型、完整训练脚本、源代码 `overlay` 改动与 128 局 / 32 局逐种子评测报告。**运行对局需要本地游戏、匹配的引擎和 SimWorker**。包内不含游戏本体、游戏资源、生成的引擎代码、可执行文件或原始训练日志。

---

## 128 个新种子的实战对照（CompactLoop 6.53 MB 三件套）

铁甲战士 A0，六个配置使用完全相同的 128 个独立种子（`seed=2810001`，与训练集 3,549 局重叠 0 局）。固定 v0.115.0、NoSL、PIMC 4×180、低血升级惩罚 0.15。

| 配置 | 模型总体积 | 总参数量 | 通关 | 胜率 | 平均楼层 | Act 1 Boss | Act 2 Boss | Act 3 Boss | 非 Boss 阵亡 | 相对原版净胜（McNemar p） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 原版大三件 `incumbent` | 28.65 MB | 6.31M | 32/128 | 25.0% | 35.63 | 89% | 65% | 57% | 27 | — |
| 仅换新 `c` `compact-loop-3585` | 23.82 MB | 5.11M | 40/128 | 31.2% | 37.19 | 86% | 83% | 56% | 26 | +8 (`p=0.2005`) |
| 新 `c+f` + 旧 `v` `c3585-f3585-oldv` | 16.65 MB | 3.35M | 38/128 | 29.7% | 37.53 | 89% | 80% | 56% | 29 | +6 (`p=0.3616`) |
| **6.53 MB 全家桶** `c3585-f3585-vdistill` | **6.53 MB** | **1.59M** | **49/128** | **38.3%** | **39.05** | **91%** | 72% | 71% | **16** | **+17 (`p=0.0060`)** |
| **6.53 MB 全家桶（关 Act 1 抓牌启发式）** | **6.53 MB** | **1.59M** | **58/128** | **45.3%** | 37.40 | 82% | **87%** | **77%** | 19 | **+26 (`p=0.0001`)** |

> 透明说明：`c3585-f3585-vdistill` 有 3 局、`c3585-f3585-vdistill-noheur` 有 1 局触发了 C# 模拟器已知的 `HARMONIC_SHIELD` 抽牌堆记录 bug（计入失败，不扣分母；剔除后分别为 `49/125 = 39.2%` 和 `58/127 = 45.7%`）。旧版总体积 28.65 MB 中 `v-ours-r2c-mix2177.json` 未经 gzip 压缩；按纯参数量算，三件套整体压缩 **3.97×**，磁盘占用压缩 **4.39×**。

### 核心改动：为什么小 4 倍反而大幅反杀？

1. **战斗网 `c-compact-loop-3585`（`2.70 MB` / 646k 参数，原版 `7.52 MB` / 1.85M）**
   - 砍掉原版占参数一半的宽 2 层 MLP `body`（`1294 → 512 → 512`），改为 **Pre-body 锚定注入 + 门控权重共享循环块（`dim=32, hidden=64, body=160, loop_hidden=256, K=4`）**。
   - 引入**步对齐 4 维动力学辅助监督**：强制第 `k=1..4` 步潜状态分别预测未来 `k` 回合后的掉血、死亡、敌人残血比与战斗是否结束，并配合渐进深度监督 + EMA。
   - 在合并的 `pimc-all-3585`（3,549 局纯 PIMC 记录，补足前两幕死亡负样本）上训练，Act 2 Boss 胜率直接从 65% 拉升至 83%。
2. **药水网 `f-compact-loop-3585`（`1.93 MB` / 476k 参数，原版 `9.11 MB` / 2.23M）**
   - 同款 `CompactLoopBody`（`K=3`），改用新的 `c-compact-loop-3585` 在 CUDA 上重标药水收益，验证集 RMSE `5.226 HP`（基线 `5.415 HP`），单局均值耗时降至 `12.41s`。
3. **局外网 `v-distill-loop-3585`（`1.90 MB` / 469k 参数，原版 `12.02 MB` / 2.23M）**
   - 实验发现仅在 3,549 局贪心轨迹上从零训 `v` 会丢失早期探索的构筑与路线知识（实战跌至 `26/128 = 20.3%`）。
   - 改为**100% 无外部 teacher 的混合自蒸馏**：用自己训的 `v-ours-r2c-mix2177` 的 64 层生存分布提供 65% 软目标 + 35% 真实 `pimc-all-3585` 胜负 + `route-pairs-all` 路线对（权重 0.25）+ 药水单调性约束（权重 0.15），`K=2` 循环深度监督。
   - 在 706 局留出测试集上全面反超 6.3× 大的原版 `v`（`loss 1.9872 → 1.8749`，`route_agree 68.8% → 78.5%`，`potion_below_empty 69.8% → 33.2%`），实战非 Boss 阵亡腰斩（`29 → 16`）。
4. **移除历史遗留 `--reward-heuristic`（Act 1 强行抓攻防牌启发式）**
   - 新 `v` 足够强之后，摘掉启发式让跳牌率从 `23.7%` 升至 `45.7%`、均抓牌从 `13.9` 精简至 `9.5` 张，Act 2 / Act 3 Boss 胜率飙升至 `87%` / `77%`（`THE_INSATIABLE_BOSS 97%`，`QUEEN_BOSS 83%`，`TEST_SUBJECT_BOSS 81%`）。

---

## 下载和选择模型

### 推荐：CompactLoop 6.53 MB 三件套（[runs/a0-ironclad/compact-loop-3585](runs/a0-ironclad/compact-loop-3585)）

| 用途 | 文件 | 体积 | 参数量 |
|---|---|---:|---:|
| 战斗网 `c`（推荐） | [c-compact-loop-3585.json.gz](runs/a0-ironclad/compact-loop-3585/c-compact-loop-3585.json.gz) | 2.70 MB | 646k |
| 药水网 `f`（推荐） | [f-compact-loop-3585.json.gz](runs/a0-ironclad/compact-loop-3585/f-compact-loop-3585.json.gz) | 1.93 MB | 476k |
| 局外网 `v`（推荐） | [v-distill-loop-3585.json.gz](runs/a0-ironclad/compact-loop-3585/v-distill-loop-3585.json.gz) | 1.90 MB | 469k |

保留 `.gz` 后缀即可，仓库提供的读取器会自动解压。建议不加 `--reward-heuristic` 以追求最高胜率（45.3%），或保留 `--reward-heuristic` 以追求最稳前两幕（均层 39.05，胜率 38.3%）。

### 历史基线模型（保留供对照）

| 用途 | 文件 | 体积 |
|---|---|---:|
| 战斗网，原版 | [c-ours-2177-reg.json.gz](runs/a0-ironclad/deploy-2177/c-ours-2177-reg.json.gz) | 7.52 MB |
| 战斗网，早期全循环 | [c-loop-115.json.gz](runs/a0-ironclad/loop-pilot-115/c-loop-115.json.gz) | 7.74 MB |
| 战斗网，早期弱修正 | [c-loop-light-115.json.gz](runs/a0-ironclad/loop-paired-115-32/c-loop-light-115.json.gz) | 7.74 MB |
| 药水网，原版 | [f-ours-2177.json.gz](runs/a0-ironclad/deploy-2177/f-ours-2177.json.gz) | 9.11 MB |
| 局外网，原版 | [v-ours-r2c-mix2177.json](runs/a0-ironclad/v-ours-r2c-mix2177.json) | 12.02 MB |

使用 Python 3.12 或更新版本，在项目根目录执行以下命令即可离线校验全部 8 个模型的 SHA256，并复核 32 局与 128 局评测记录（无需安装 PyTorch 或游戏）：

```powershell
python prepare.py
```

---

## 准备源码和复跑 128 局

1. 安装 Git。在全新目录执行 `python prepare.py --setup`，脚本会拉取固定版本的上游源码并应用 [overlay](overlay)。若已有 `spire-zero` 目录，脚本会停止以保留现有文件。
2. 根据 [上游说明](https://github.com/shinnku-nikaidou/spire-zero/blob/fdbfe56b538d7b9323aa55ea25ab401b61a857d4/README.md) 和 `spire-zero/engine/DESIGN.md` 准备 .NET 9、Rust、v0.115.0 的本地游戏程序集及匹配的原生引擎。构建 SimWorker 时通过 `-p:Sts2BinDir=...` 指向含 `sts2.dll` 的游戏程序集目录。把配套的 `sts2ai_engine.dll` 和 `sts2ai_engine.schema.json` 放到 SimWorker 的 `bin/Release/net9.0` 目录。
3. 在 Windows PowerShell 中复跑 128 局同种子对照：

```powershell
$exp = 'runs/a0-ironclad/compact-loop-3585'
& "$exp/run.ps1" -Tags incumbent,trio,trio_noheur
python "$exp/compare.py"
```

[128 个种子](runs/a0-ironclad/compact-loop-3585/seeds.txt) 和 [128 局完整摘要](results/compact-loop-128.json) 可供离线复核。

---

## 继续训练 CompactLoop

准备好上游 `learn/pyproject.toml` 中的依赖和 `sts2_batch` 扩展（Windows 下用 Cargo 编译后放到 `spire-zero/learn/sts2_batch.pyd`），即可用两份新训练脚本复现：

```powershell
$enc = "dotnet spire-zero/src/Sts2Ai.SimWorker/bin/Release/net9.0/Sts2Ai.SimWorker.dll encode"

# 1. 训练战斗网 c-compact-loop (约 12 分钟，显存峰值 ~106 MiB)
python train_tiny_loop.py `
  --list runs/a0-ironclad/pimc-all-3585 `
  --name c-compact-loop-3585 --encoder $enc `
  --out runs/a0-ironclad/compact-loop-3585/c-compact-loop-3585.json `
  --arch tiny-loop --dim 32 --hidden 64 --body 160 --loop-hidden 256 --steps 4 `
  --aux-weight 0.25 --deep-sup --max-epochs 12 --batch-size 256 --lr 8e-4 --workers 0

# 2. 混合自蒸馏训练局外网 v-distill-loop (约 9 分钟，显存峰值 ~147 MiB)
python train_tiny_vf.py train-v `
  --list runs/a0-ironclad/pimc-all-3585 `
  --name v-distill-loop-3585 --encoder $enc `
  --out runs/a0-ironclad/compact-loop-3585/v-distill-loop-3585.json `
  --distill-v runs/a0-ironclad/v-ours-r2c-mix2177.json --distill-weight 0.65 `
  --route-pairs runs/a0-ironclad/route-pairs-all.jsonl --route-weight 0.25 `
  --potion-mono-weight 0.15 --dim 32 --hidden 96 --body 160 --loop-hidden 256 --steps 2 `
  --max-epochs 10 --batch-size 512 --lr 5e-4 --workers 0

# 3. 用新战斗网重标并训练药水网 f-compact-loop (显存峰值 ~92 MiB；维度自动继承自 --init)
python train_tiny_vf.py train-f `
  --list runs/a0-ironclad/pimc-all-3585 `
  --name f-compact-loop-3585 --encoder $enc `
  --combat-net runs/a0-ironclad/compact-loop-3585/c-compact-loop-3585.json.gz `
  --init runs/a0-ironclad/compact-loop-3585/v-distill-loop-3585.json.gz `
  --out runs/a0-ironclad/compact-loop-3585/f-compact-loop-3585.json `
  --max-epochs 12 --batch-size 512 --body-lr 4e-5 --head-lr 3e-4 `
  --weight-decay 0.02 --dropout 0.25 --workers 0
```

---

## 早期 32 局实验记录（冻结原网 + 66k 循环修正）

在重构为全紧凑循环网络之前，我们曾在 448 局教师记录上测试过冻结原版 `c-ours-2177-reg` 并叠加 512 → 64 → 512 残差循环模块（详细记录见 [results/report.md](results/report.md) 与 [runs/a0-ironclad/loop-paired-115-32](runs/a0-ironclad/loop-paired-115-32)）：

| 战斗模型 | 通关 | 通关率 | 平均楼层 | 最终 Boss | 相对原版挽回 / 丢失 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原版 `control` | 8/32 | 25.00% | 34.81 | 13 | — |
| 全循环版 `loop` | 11/32 | 34.38% | 36.75 | 18 | 5 / 2 |
| 弱修正版 `light` | 10/32 | 31.25% | 35.94 | 16 | 2 / 0 |

## 来源

[Spire Zero](https://github.com/shinnku-nikaidou/spire-zero) 上游提交为 `fdbfe56b538d7b9323aa55ea25ab401b61a857d4`。上游代码保留 [MIT 许可及版权声明](overlay/LICENSE)。本项目是独立实验，与游戏开发商无隶属关系。
