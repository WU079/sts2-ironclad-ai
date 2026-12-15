# 杀戮尖塔 2 · 铁甲战士 A0 本地 AI

[下载完整 ZIP](https://github.com/WU079/sts2-ironclad-ai/archive/refs/heads/main.zip) · [逐局对照](results/report.md) · [模型校验值](SHA256SUMS) · [战斗网络实现](overlay/learn/combat/net.py)

面向《杀戮尖塔 2》v0.115.0 的本地训练和无界面评测项目。基于 [Spire Zero](https://github.com/shinnku-nikaidou/spire-zero/tree/fdbfe56b538d7b9323aa55ea25ab401b61a857d4)，用小型神经网络评估战斗、药水和局外选择。训练使用 RTX 3080，模拟器在 CPU 上搜索和推理。

下载包内有三个可切换的战斗模型、共用的药水和局外模型、训练脚本、源代码改动与评测报告。**运行对局需要本地游戏、匹配的引擎和 SimWorker**。包内不含游戏本体、游戏资源、生成的引擎代码、可执行文件或原始训练日志。不能把整个目录直接放入游戏模组文件夹。

## 32 个新种子的实战对照

铁甲战士 A0，每个版本使用相同的 32 个种子。共 96 局，固定 NoSL、PIMC 4×180、局外网和药水网。各版的 Boss 栏显示到达最终 Boss 的局数。

| 战斗模型 | 通关 | 通关率 | 平均楼层 | 最终 Boss | 相对原版挽回 / 丢失 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原版 `control` | 8/32 | 25.00% | 34.81 | 13 | — |
| 全循环版 `loop` | 11/32 | 34.38% | 36.75 | 18 | 5 / 2 |
| 弱修正版 `light` | 10/32 | 31.25% | 35.94 | 16 | 2 / 0 |

全循环版在这一批多赢了 3 局。弱修正版保留了原版全部 8 个胜局。样本较少，尚不能确定稳定提升。此前单独的 [8 局试验](results/pilot-8.json) 中，原版赢 2 局，全循环版赢 0 局。

### 循环修正

从 `c-ours-2177-reg` 出发，冻结原参数，新增一个共享权重的 512 → 64 → 512 残差模块，共 66,112 个部署参数。训练时另加未来 1、2、3 回合的净失血和死亡预测，辅助损失权重为 0.2。448 局教师记录按整局分为 364 局训练和 84 局验证，训练 4 轮，选择验证损失最低的第 1 轮 EMA 权重。

- **全循环版**在普通和精英战取第 2 次循环输出，Boss 战取第 4 次。
- **弱修正版**复用同一套权重。普通战保留原判断，精英和 Boss 战只加回 25% 的循环修正。
- 静态 ONNX 图仍计算 4 次循环。循环作用于当前战斗的隐藏向量，没有在游戏引擎里向前模拟 4 回合。

## 下载和选择模型

在 [runs/a0-ironclad](runs/a0-ironclad) 下选一个战斗网，再配两个共用网。弱修正版的三份文件合计约 28.87 MB。保留 `.gz` 后缀，仓库提供的读取器会自动解压。

| 用途 | 文件 |
| --- | --- |
| 战斗网，原版 | [c-ours-2177-reg.json.gz](runs/a0-ironclad/deploy-2177/c-ours-2177-reg.json.gz) |
| 战斗网，全循环 | [c-loop-115.json.gz](runs/a0-ironclad/loop-pilot-115/c-loop-115.json.gz) |
| 战斗网，弱修正 | [c-loop-light-115.json.gz](runs/a0-ironclad/loop-paired-115-32/c-loop-light-115.json.gz) |
| 药水网，共用 | [f-ours-2177.json.gz](runs/a0-ironclad/deploy-2177/f-ours-2177.json.gz) |
| 局外网，共用 | [v-ours-r2c-mix2177.json](runs/a0-ironclad/v-ours-r2c-mix2177.json) |

模型里的训练清单和配对数据路径已改为相对路径。发布副本中的 ONNX 图与实验原件逐字节一致。使用 Python 3.12 或更新版本，在项目根目录执行以下命令即可离线校验五个模型，并从逐局结果复核胜场。无需安装 PyTorch 或游戏。

```powershell
python prepare.py
```

## 准备源码和复跑

1. 安装 Git。在全新目录执行 `python prepare.py --setup`，脚本会拉取固定版本的上游源码并应用 [overlay](overlay)。若已有 `spire-zero` 目录，脚本会停止以保留现有文件。
2. 根据 [上游说明](https://github.com/shinnku-nikaidou/spire-zero/blob/fdbfe56b538d7b9323aa55ea25ab401b61a857d4/README.md) 和 `spire-zero/engine/DESIGN.md` 准备 .NET 9、Rust、v0.115.0 的本地游戏程序集及匹配的原生引擎。构建 SimWorker 时通过 `-p:Sts2BinDir=...` 指向含 `sts2.dll` 的游戏程序集目录。Windows 实验使用 `count-alloc` 特性构建引擎。把配套的 `sts2ai_engine.dll` 和 `sts2ai_engine.schema.json` 放到 SimWorker 的 `bin/Release/net9.0` 目录。
3. 在 Windows PowerShell 中运行以下命令。脚本会使用本地 `.local/dotnet/dotnet.exe` 或系统的 `dotnet`。每个版本并行运行 4 组，每组 8 局。已有同名记录时脚本会停止。

```powershell
$exp = 'runs/a0-ironclad/loop-paired-115-32'
& "$exp/run.ps1" -Tags control,loop,light
python "$exp/compare.py"
```

[32 个种子](runs/a0-ironclad/loop-paired-115-32/seeds.txt) 和 [原始对照摘要](results/summary.json) 可供复核。复跑后生成的新报告放在实验目录中。报告的离线损失来自随包的 [64 局教师评估摘要](runs/a0-ironclad/loop-paired-115-32/offline-check.json)，与新跑的对局分开统计。

## 继续训练

准备好上游 `learn/pyproject.toml` 中的依赖和 `sts2_batch` 扩展后，执行 `python train_combat_value_improved.py --help`。Windows 可在 `spire-zero/learn/batch` 中用 Cargo 编译扩展，生成的动态库按 Python 扩展名放到 `spire-zero/learn/sts2_batch.pyd`。

训练需要自行采集配对的 `PREFIX-logs.txt` 和 `PREFIX-recs.txt` 清单，并准备与游戏版本匹配的编码器。使用 `--loop` 启用共享循环，用 `--init` 指向解压后的原版战斗 JSON。实验使用 `--max-epochs 4 --batch-size 256 --lr 0.0005 --dropout 0.1 --sigma 0 --workers 0`。弱修正的导出逻辑见 [export_light.py](runs/a0-ironclad/loop-paired-115-32/export_light.py)，该脚本需要原训练和测试清单。

## 来源

[Spire Zero](https://github.com/shinnku-nikaidou/spire-zero) 上游提交为 `fdbfe56b538d7b9323aa55ea25ab401b61a857d4`。上游代码保留 [MIT 许可及版权声明](overlay/LICENSE)。本项目是独立实验，与游戏开发商无隶属关系。
