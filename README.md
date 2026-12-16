# 杀戮尖塔 2 · 铁甲战士 CompactLoop 极致轻量化本地 AI

[下载完整 ZIP](https://github.com/WU079/sts2-ironclad-ai/archive/refs/heads/main.zip) · [**AlphaDefect 3.52 MiB PPO 报告 (A10 66.0%)**](results/alphadefect-compact-loop-report.md) · [Spire Zero 反事实蒸馏报告 (A0+A10)](results/sz-distill-report.md) · [纯自研 6.53 MB 报告](results/compact-loop-report.md) · [模型校验值](SHA256SUMS) · [2 层循环 Transformer 源码](alphadefect-compact-loop/compact_loop_ad.py)

面向《杀戮尖塔 2》`v0.115.0` 的本地超轻量化训练与无界面评测项目。所有实验均在单张消费级显卡 **RTX 3080 (10 GB) + i5-13600KF** 上完成，严格遵循 **NoSL（无读档、无牌堆透视）** 规则；本仓库不包含任何游戏本体文件与官方美术资源。

本仓库完整收录**三条清晰区分的轻量化路线**：

1. **🔥 路线 A · CompactLoop × AlphaDefect 极致压缩 + 小批次 PPO 自博弈（强烈推荐，纯贪心 0 搜索）**：基于 [AlphaDefect-Public](https://github.com/hmty-CHEN/AlphaDefect-Public)（MIT License，`78.43 MB` / `19.58M` 参数），压缩为仅 **`3.52 MiB` FP16（`1.85M` 参数、文件小 `20.8×`）** 的 **2 层权重共享门控循环 Transformer（`K=3~4`）**。经在线流式 DAgger + 动态循环/候选反馈 + 三幕 Boss#1 特训 + **25 分钟小批次 KL 锚定 PPO 自博弈（EMA）** 后，在 `v0.115.0` 铁甲 **A10 NoSL 纯贪心 0 搜索** `R1[0:200]` 盲测中达到 **`132/200 = 66.0%`**（`1.49 s/局`，0 卡死），首次正面追平并小幅领先 **`78.43 MB` 官方老师（`128/200 = 64.0%`，`p = 0.7080`）**！
2. **路线 B · Spire Zero 反事实蒸馏压缩版（MIT 衍生，PIMC 搜索架构）**：基于 [Spire Zero](https://github.com/shinnku-nikaidou/spire-zero/tree/fdbfe56b538d7b9323aa55ea25ab401b61a857d4)（MIT License，`27.16 MB` / `4.97M` 参数），通过 `CompactLoopNet` + **GPU 在线反事实差分蒸馏（`CF-V`）** 压至 **`4.37 MB`（`4.75×` 压缩）**，在 `PIMC 4×180` 下 **A0 与 A10 双线 `p = 1.0000` 无损持平官方**（CPU 提速 17%~19%）；极限迷你版 **`2.74 MB`（`7.75×` 压缩）** 在 A0 同样一局不差打平官方。
3. **路线 C · 100% 无外部 Teacher 纯自研版（Spire Zero 架构）**：不使用任何上游预训练权重，仅凭自训与自蒸馏把 `28.65 MB` 本地大三件套压至 **`6.53 MB`（`4.00×` 压缩）**，128 局 A0 胜率从 `25.0%` 提升至 **`45.3%`**（`p = 0.0001`）。

---

## 🔥 路线 A：CompactLoop × AlphaDefect（3.52 MiB，A10 NoSL 纯贪心 66.0%）

全部测试固定 **`v0.115.0` · 铁甲战士 · Ascension 10 · 严格 NoSL · 纯贪心 0 搜索（`obs_format=28`）**，测试集为 `AlphaDefect-Public/seeds/R1.json[0:200]`（与全部训练/验证集经校验 0 重叠）。完整四阶段技术报告见 [results/alphadefect-compact-loop-report.md](results/alphadefect-compact-loop-report.md)，200 局逐局记录见 [results/alphadefect-r1-200.json](results/alphadefect-r1-200.json)。

### `R1[0:200]` 配对盲测总表（0 搜索，0 卡死）

| 模型 / 阶段 | 参数量 | 体积 | 胜率 (`R1[0:200]`) | 95% Wilson CI | 均层 | 进二/三幕 | 配对 McNemar $p$ vs 老师 | 耗时/局 |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| **AlphaDefect 官方老师** (`v24782`) | `19.58M` | `78.43 MB` | **`128/200` (`64.0%`)** | `57.1%–70.3%` | `45.70` | `93.5% / 89.0%` | 基准 | `1.21 s` |
| Stage 1 离线蒸馏 R0 (`K=3`) | `1.84M` | `3.59 MiB` | `82/200` (`41.0%`) | `34.4%–47.9%` | `41.64` | `87.5% / 71.5%` | `<0.0001` | `1.43 s` |
| Stage 2 在线流式 DAgger (`K=4`) | `1.84M` | `3.59 MiB` | `114/200` (`57.0%`) | `50.1%–63.7%` | `45.20` | `94.5% / 85.5%` | `0.0869` | `1.70 s` |
| Stage 3 学习动态循环 `K=3→4` (跳过 54.4% K4) | `1.85M` | `3.52 MiB` | `117/200` (`58.5%`) | `51.6%–65.1%` | **`45.86`** | **`96.0%`** / `87.0%` | `0.1770` | `1.92 s` |
| Stage 3 强化蒸馏 `K=3` | `1.85M` | `3.52 MiB` | `126/200` (`63.0%`) | `56.1%–69.4%` | `45.09` | `93.0% / 85.5%` | `0.8991` | `1.47 s` |
| Stage 4 小批次 PPO **Raw** (`K=3`) | `1.85M` | `3.52 MiB` | `118/200` (`59.0%`) | `52.1%–65.6%` | `44.91` | `92.0% / 85.0%` | `0.2750` | `1.47 s` |
| **Stage 4 小批次 PPO EMA (`K=3`, 冠军)** | **`1.85M`** | **`3.52 MiB`** | **`132/200` (`66.0%`)** | **`59.2%–72.2%`** | `45.23` | `92.0% / 86.5%` | **`0.7080` (`+4` 胜)** | **`1.49 s`** |

> **关键亮点与严谨说明**：
> - **20.8× 极致压缩**：审计发现官方 `78.43 MB` 模型中约 75% 参数是 99% 全零的 `4096×256` 遭遇词表与训练期特权头。我们改用**共享因子分解词表 + 2 层权重共享门控循环 Transformer（`d=192`, Pre-RMSNorm, QK-Norm, SwiGLU, `in_gate`, `step_gates`）**，仅 `1.85M` 参数（`3.52 MiB` FP16）即释放完整容量。
> - **EMA 是小批次 PPO 胜负手（`+7.0 pp`）**：仅用 25.4 分钟（640 局配对种子自博弈、KL 锚定 + Critic 预热），同批次 EMA 权重（`132/200 = 66.0%`）显著高于 Raw 权重（`118/200 = 59.0%`，McNemar `p = 0.0541`），并在三幕总阵亡上以 `41` vs `50` 反压 78.43 MB 老师。
> - **统计学严谨备注**：在 200 局样本上 `66.0%` vs `64.0%`（`p = 0.7080`）仍在采样方差区间内，严格结论为“3.52 MiB 模型已完全追平并呈现反超趋势”，后续将扩大测试样本与 PPO 迭代轮次继续验证。

### 快速复现路线 A（`alphadefect-compact-loop/`）

```powershell
# 1. 在 alphadefect-compact-loop/ 目录内拉取固定版本 AlphaDefect-Public (MIT)
cd alphadefect-compact-loop
git clone --no-checkout https://github.com/hmty-CHEN/AlphaDefect-Public.git
git -C AlphaDefect-Public checkout 7e8d4cbe2b3895cc085bd039bb5c7892d22f54bb -- game-v0.115.0 seeds docs LICENSE README.md tools/extract_pck.py

# 2. Windows 用户应用原生管道线程补丁（修复 selectors.DefaultSelector 在 Windows 管道上的 WinError 10038）
git -C AlphaDefect-Public apply ../windows-env.patch

# 3. 按 AlphaDefect-Public/README.md 准备本地游戏 DLL 并编译 game-v0.115.0/engine/Sts2Headless (Release)

# 4. 直接评测我们的 3.52 MiB PPO EMA 冠军权重（R1[0:200], A10 NoSL 纯贪心 0 搜索）
python eval_student.py `
  --ckpt weights/compact_ad_d192_ppo_pilot_fp16_ema_final.pt --eval-loops 3 `
  --seeds-file AlphaDefect-Public/seeds/R1.json --seed-start 0 --runs 200 --envs 16 `
  --out eval_out_ppo_ema_k3

# 5. （可选）复测 Stage 3 学习动态循环（自动跳过 54.4% 第 4 轮循环）
python eval_student.py `
  --ckpt weights/compact_ad_d192_s3_fb_fp16.pt --dynamic-loop --dyn-mode learned --dyn-esc-thr 0.35 `
  --seeds-file AlphaDefect-Public/seeds/R1.json --seed-start 0 --runs 200 --envs 16 `
  --out eval_out_s3_dyn
```

---

## 路线 B：Spire Zero 反事实蒸馏压缩版（A0 + A10 双线实测）

全部测试固定 `v0.115.0`、铁甲战士、`NoSL`、`PIMC 4×180`（公平无透视；注：官方排行榜 `PIMC 8×300` 搜索量是本评测的 3.3 倍，官方铁甲 A10 NoSL 冠军记录为 `20.0%`，而我们这套 `4.37 MB` `CF-V` 在官方 `promotion-1-100` `PIMC 8×300` 下进一步测得 `23/99 = 23.2%`）。详细数据与 64 局单网消融见 [results/sz-distill-report.md](results/sz-distill-report.md)。

### A0（127 个独立种子 `seed=2810001`）与 A10（128 个独立种子 `seed=2910001`）总战绩

| 模型三件套 | 部署 ONNX 参数 | 参数压缩比 | `gz` / `raw` 体积 | A0 胜率（配对 p） | A10 胜率（配对 p） | CPU 提速 |
|---|---:|---:|---:|---:|---:|---:|
| **Spire Zero 官方原版**（`c0+f0+v`） | 4,973,114 | 1.00× | 18.01 / 27.16 MB | 91/127 (71.7%) | 18/128 (14.1%) | 基线 |
| **A 档 `sz-tiny-a0a10-cf`（全进阶推荐）** | **1,047,866** | **4.75×** | **4.37 / 6.27 MB** | **90/127 (70.9%, `p=1.00`)** | **18/128 (14.1%, `p=1.00`)** | **快 17%~19%** |
| **B 档 `sz-ultra-642k`（A0 极限迷你）** | **641,866** | **7.75×** | **2.74 / 4.10 MB** | **91/127 (71.7%, `p=1.00`)** | 5/128 (3.9%, 未含 A10) | **快 10%~41%** |

### 核心发现：为什么 `CF-V`（GPU 在线反事实差分蒸馏）能让 4.37 MB 在 A10 反杀？
1. **单网消融定位病根**：64 局 A10 单网替换测试中，仅替换我们的 `1.86 MB` 压缩 `c`（`18.8%`）或 `1.25 MB` 压缩 `f`（`17.2%`）即双双反超官方原版（`10.9%`）；唯一拖后腿的是静态轨迹蒸馏的 `v`（`7.8%`）。
2. **反事实差分蒸馏破局**：局外决策 `MacroBrain` 实际比较的是候选状态之间的**边际胜率差值** $\Delta \log V$。在 [train_tiny_vf.py](train_tiny_vf.py) 中启用 `--lw-weight 1.0 --cf-weight 1.0`，训练时在 GPU 上直接对每批状态实时构造**“A0↔A10 难度切换 + 血量/金币交易 + 药水增删 + 选牌/敲牌/删牌”**配对反事实样本，直接监督学生拟合官方老师的 $\Delta \log V$ 与总 `log(win_chance)`。零额外参数、零额外模拟器采集，A10 胜率从 `7/128 (5.5%)` 直接翻倍跃升至 **`18/128 (14.1%)`**（Act 2 Boss **81% vs 69%**，Act 3 Boss **37% vs 33%**），与官方 `p = 1.0000` 持平。

---

## 路线 C：100% 无外部 Teacher 纯自研版（6.53 MB，A0 128 局对照）

完全不依赖上游官方权重，仅在本地 3,549 局自采记录（`pimc-all-3585`）上重构训练与自蒸馏，在 128 个独立种子（`seed=2810001`，与训练集 0 重叠）上对比原版大三件套（详细逐局数据见 [results/compact-loop-report.md](results/compact-loop-report.md)）：

| 配置 | 模型总体积 | 总参数量 | 通关 | 胜率 | 平均楼层 | Act 1 Boss | Act 2 Boss | Act 3 Boss | 相对原版净胜（McNemar p） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 原版大三件 `incumbent` | 28.65 MB | 6.36M | 32/128 | 25.0% | 35.63 | 89% | 65% | 57% | — |
| 仅换新 `c` `compact-loop-3585` | 23.82 MB | 5.15M | 40/128 | 31.2% | 37.19 | 86% | 83% | 56% | +8 (`p=0.2005`) |
| 新 `c+f` + 旧 `v` `c3585-f3585-oldv` | 16.65 MB | 3.34M | 38/128 | 29.7% | 37.53 | 89% | 80% | 56% | +6 (`p=0.3616`) |
| **6.53 MB 纯自研全家桶（开 heur）** | **6.53 MB** | **1.59M** | **49/128** | **38.3%** | **39.05** | **91%** | 72% | 71% | **+17 (`p=0.0060`)** |
| **6.53 MB 纯自研全家桶（关 heur）** | **6.53 MB** | **1.59M** | **58/128** | **45.3%** | 37.40 | 82% | **87%** | **77%** | **+26 (`p=0.0001`)** |

---

## 下载和选择模型

### 1. CompactLoop × AlphaDefect 超轻量 FP16 权重（[alphadefect-compact-loop/weights](alphadefect-compact-loop/weights)，MIT 衍生）

| 阶段与用途 | 文件 | 体积 (FP16) | 参数量 | `R1[0:200]` A10 纯贪心 |
|---|---|---:|---:|---:|
| **🔥 Stage 4 PPO EMA 冠军 (`K=3`, 推荐)** | [compact_ad_d192_ppo_pilot_fp16_ema_final.pt](alphadefect-compact-loop/weights/compact_ad_d192_ppo_pilot_fp16_ema_final.pt) | **3.52 MiB** | **1.85M** | **`132/200 (66.0%)`** |
| **Stage 3 蒸馏 + 动态循环 / 候选反馈** | [compact_ad_d192_s3_fb_fp16.pt](alphadefect-compact-loop/weights/compact_ad_d192_s3_fb_fp16.pt) | 3.52 MiB | 1.85M | `126/200 (63.0% K=3)` / `58.5% Dyn` |
| Stage 2 在线流式 DAgger 基线 | [compact_ad_d192_dagger_fp16.pt](alphadefect-compact-loop/weights/compact_ad_d192_dagger_fp16.pt) | 3.59 MiB | 1.84M | `114/200 (57.0%)` |

### 2. Spire Zero 反事实蒸馏压缩版（[runs/a0-ironclad/sz-distill-compact-loop](runs/a0-ironclad/sz-distill-compact-loop)，MIT 衍生）

| 档位与用途 | 文件 | 体积 (`gz`) | 部署参数 |
|---|---|---:|---:|
| **A 档战斗网 `c`（A0+A10 推荐）** | [c-sz-tiny-a0a10.json.gz](runs/a0-ironclad/sz-distill-compact-loop/c-sz-tiny-a0a10.json.gz) | 1.86 MB | 438k |
| **A 档药水网 `f`（A0+A10 推荐）** | [f-sz-tiny-a0a10.json.gz](runs/a0-ironclad/sz-distill-compact-loop/f-sz-tiny-a0a10.json.gz) | 1.25 MB | 306k |
| **A 档局外网 `v`（A0+A10 反事实版）** | [v-sz-tiny-a0a10-cf.json.gz](runs/a0-ironclad/sz-distill-compact-loop/v-sz-tiny-a0a10-cf.json.gz) | 1.25 MB | 304k |
| B 档战斗网 `c`（A0 7.75× 极限迷你） | [c-sz-ultra-loop.json.gz](runs/a0-ironclad/sz-distill-compact-loop/c-sz-ultra-loop.json.gz) | 1.21 MB | 274k |
| B 档药水网 `f`（A0 7.75× 极限迷你） | [f-sz-ultra-loop.json.gz](runs/a0-ironclad/sz-distill-compact-loop/f-sz-ultra-loop.json.gz) | 0.77 MB | 184k |
| B 档局外网 `v`（A0 7.75× 极限迷你） | [v-sz-ultra-loop.json.gz](runs/a0-ironclad/sz-distill-compact-loop/v-sz-ultra-loop.json.gz) | 0.77 MB | 184k |

### 3. 100% 无外部 Teacher 纯自研版（[runs/a0-ironclad/compact-loop-3585](runs/a0-ironclad/compact-loop-3585)）

| 用途 | 文件 | 体积 (`gz`) | 部署参数 |
|---|---|---:|---:|
| 战斗网 `c`（纯自研） | [c-compact-loop-3585.json.gz](runs/a0-ironclad/compact-loop-3585/c-compact-loop-3585.json.gz) | 2.70 MB | 646k |
| 药水网 `f`（纯自研） | [f-compact-loop-3585.json.gz](runs/a0-ironclad/compact-loop-3585/f-compact-loop-3585.json.gz) | 1.93 MB | 476k |
| 局外网 `v`（自蒸馏） | [v-distill-loop-3585.json.gz](runs/a0-ironclad/compact-loop-3585/v-distill-loop-3585.json.gz) | 1.90 MB | 468k |

### 4. 历史基线模型（保留供对照）

| 用途 | 文件 | 体积 |
|---|---|---:|
| 战斗网，原版 | [c-ours-2177-reg.json.gz](runs/a0-ironclad/deploy-2177/c-ours-2177-reg.json.gz) | 7.52 MB |
| 战斗网，早期全循环 | [c-loop-115.json.gz](runs/a0-ironclad/loop-pilot-115/c-loop-115.json.gz) | 7.74 MB |
| 战斗网，早期弱修正 | [c-loop-light-115.json.gz](runs/a0-ironclad/loop-paired-115-32/c-loop-light-115.json.gz) | 7.74 MB |
| 药水网，原版 | [f-ours-2177.json.gz](runs/a0-ironclad/deploy-2177/f-ours-2177.json.gz) | 9.11 MB |
| 局外网，原版 | [v-ours-r2c-mix2177.json](runs/a0-ironclad/v-ours-r2c-mix2177.json) | 12.02 MB |

在项目根目录执行以下命令，即可离线校验**全部 17 个模型**的 SHA256，并复核全部 32 局 / 128 局 / A0+A10 / AlphaDefect `R1[0:200]` 评测摘要（无需安装 PyTorch 或游戏）：

```powershell
python prepare.py
```

---

## 准备 Spire Zero 源码、复跑与继续训练（路线 B / C）

1. 执行 `python prepare.py --setup` 拉取固定版本 Spire Zero（`fdbfe56b`）并应用 [overlay](overlay)。
2. 按 [上游说明](https://github.com/shinnku-nikaidou/spire-zero/blob/fdbfe56b538d7b9323aa55ea25ab401b61a857d4/README.md) 准备本地游戏程序集与原生引擎。
3. 复跑 **4.37 MB A0+A10 双线无损版**（或 **6.53 MB 纯自研版**）：

```powershell
# 复跑 4.37 MB 反事实蒸馏版（A10 128 局 或 A0 127 局）
& 'runs/a0-ironclad/sz-distill-compact-loop/run.ps1' -Asc 10 -Tags cf_4mb
& 'runs/a0-ironclad/sz-distill-compact-loop/run.ps1' -Asc 0 -Tags cf_4mb,ultra_2mb

# 复跑 6.53 MB 纯自研版 128 局对照
& 'runs/a0-ironclad/compact-loop-3585/run.ps1' -Tags incumbent,trio,trio_noheur
python 'runs/a0-ironclad/compact-loop-3585/compare.py'
```

4. 复现 **GPU 在线反事实差分蒸馏**（需自备训练清单与教师权重）：

```powershell
$enc = "dotnet spire-zero/src/Sts2Ai.SimWorker/bin/Release/net9.0/Sts2Ai.SimWorker.dll encode"

# 1. 蒸馏战斗网 c (438k, K=4, 90% 软分布 + 0.20 步对齐动力学 + A10 5x 上采样)
python train_tiny_loop.py `
  --list ../runs/a0-ironclad/a0-plus-a10 --name c-sz-tiny-a0a10 --encoder $enc `
  --distill-c path/to/c0-nosl-2.json --distill-weight 0.90 --asc-upsample 5 `
  --arch tiny-loop --dim 24 --hidden 48 --body 128 --loop-hidden 192 --steps 4 `
  --aux-weight 0.20 --deep-sup --max-epochs 14 --batch-size 256 --lr 1e-3 --workers 0

# 2. GPU 在线反事实差分蒸馏局外网 v (305k, K=2, lw + 实时 A10/HP/Gold/Potion/Card 边际差分)
python train_tiny_vf.py train-v `
  --list ../runs/a0-ironclad/a0-plus-a10 --name v-sz-tiny-a0a10-cf --encoder $enc `
  --distill-v path/to/v-nosl-ironclad-0.net --distill-weight 1.0 `
  --aux-weight 0.0 --reach-weight 0.0 --potion-mono-weight 0.0 `
  --lw-weight 1.0 --cf-weight 1.0 --cf-interval 2 --asc-upsample 3 `
  --dim 24 --hidden 64 --body 128 --loop-hidden 192 --steps 2 `
  --max-epochs 16 --batch-size 512 --lr 1e-3 --workers 0

# 3. 蒸馏药水网 f (306k, K=3, 95% 软输出蒸馏)
python train_tiny_vf.py train-f `
  --list ../runs/a0-ironclad/a0-plus-a10 --name f-sz-tiny-a0a10 --encoder $enc `
  --combat-net c-sz-tiny-a0a10.json.gz --init v-sz-tiny-a0a10-cf.json.gz `
  --distill-f path/to/f0-nosl-2.json --distill-weight 0.95 --asc-upsample 5 --steps 3 `
  --max-epochs 14 --batch-size 512 --body-lr 3e-4 --head-lr 1.2e-3 --workers 0
```

## 来源与声明

- **[AlphaDefect-Public](https://github.com/hmty-CHEN/AlphaDefect-Public)** 上游提交为 `7e8d4cbe2b3895cc085bd039bb5c7892d22f54bb`，保留 [MIT 许可及版权声明](alphadefect-compact-loop/LICENSE.AlphaDefect-Public)（Copyright (c) 2026 Qiyue Chen）。路线 A 为基于 AlphaDefect 铁甲官方权重与 `v0.115.0` 无头接口的 2 层循环蒸馏压缩及小批次 PPO 自博弈衍生版本。
- **[Spire Zero](https://github.com/shinnku-nikaidou/spire-zero)** 上游提交为 `fdbfe56b538d7b9323aa55ea25ab401b61a857d4`，保留 [MIT 许可及版权声明](overlay/LICENSE)。路线 B 为基于 Spire Zero 官方 NoSL 冠军权重的反事实蒸馏压缩衍生版本；路线 C 为 100% 无外部 teacher 的自主训练版本。
- 本项目为独立技术实验，不包含任何《杀戮尖塔 2》游戏本体程序集或美术资源，与游戏开发商无隶属关系。
