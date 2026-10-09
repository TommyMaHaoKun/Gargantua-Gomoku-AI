# Gargantua Gomoku AI

Policy/value neural networks, Monte Carlo Tree Search, self-play training and desktop/Botzone interfaces for Gomoku. Author: **Haokun Ma**.

## 中文说明

本仓库公开项目代码与模型。推荐的15路模型是 **bz15-g16**，与2026年10月5日上传Botzone的第16代权重一致；它不是旧训练谱系的Gen16。

- `models/gargantua_bz15_g16.bin`：第16代原生导出权重，约26 MB，已校验SHA-256。
- `botzone/`：对应的NumPy FP32推理和限时MCTS适配器。
- `alphazero_training/`：早期Python AlphaZero训练、评测、战术处理代码及旧桌面模型。
- `developer/`、`competition/`、`competition_g8/`：桌面与比赛版源代码。
- `native/KataGomo/`：所用KataGomo基础源码归档，保留原许可证；上游快照44dbaa4375f724b0de68e9f70bb497e1b5b7eb6a。
- `research/botzone_20261004/`：2026年10月实验训练/评测控制器和原生适配源码。历史研究脚本需要原实验数据、配置与审批文件，并非一键复训包。
- `release/`、`online/`：历史打包及服务端代码模板；部署地址已替换为示例，需自行配置服务及运行资源。

### 运行第16代（无需GPU，仅推理）

Python 3.11推荐：

```sh
python -m pip install -r requirements.txt
python tools/run_botzone.py --opening
```

该命令输出Botzone格式的落子JSON。也可从标准输入读取一行请求：

```sh
python tools/run_botzone.py < request.json
```

请求示例：`{"requests":[{"x":-1,"y":-1}],"responses":[]}`。棋盘15×15，坐标0至14。`GARGANTUA_WEIGHTS`由启动器设置为随仓库提供的权重；Botzone单文件提交时，上传原脚本并将权重放在平台的`data/gargantua_bz15_g16.bin`。

### 运行早期桌面版（19路）

```sh
python -m pip install -r alphazero_training/requirements_play.txt
python "Gomoku AI player V1.0.py"
```

这一路使用随附的`alphazero_training/latest.pt`，是不同架构的历史模型，**不等于第16代**。原生比赛/开发者界面还需要编译引擎和配置模型目录；本次没有发布这些界面的新EXE，也未宣称所有历史构建脚本可直接复现。

### 训练结果与边界

训练谱系：原Gen30 → bz15-g8 → **bz15-g16（保留）** → bz15-g24（未晋级）。

| 离线测试 | 胜/和/负 | 得分率 |
|---|---:|---:|
| g16 vs g8，64 visits晋级测试 | 65 / 7 / 34 | 64.62% |
| g16 vs g8，32 visits固定400局 | 221 / 37 / 142 | 59.88% |
| g24 vs g16，64 visits晋级测试 | 120 / 30 / 144 | 45.92% |

得分率=(胜+0.5×和)/总局数。64 visits晋级测试为序贯停止，成绩不能直接换算为线上排名。最终g16对Gen30的独立确认由作者提前停止，仅保留755个完整棋局（377个完整配对），未完成预登记2000局，不能宣称最终确认通过。未发布g24模型或事后挑选中间代。

所有旧训练与定时监控已停止。克隆本仓库不会启动训练或联网发布。模型校验信息见[`models/manifest.json`](models/manifest.json)。

## English overview

The primary included model is **bz15-g16**, a retained 15×15 model with a NumPy inference / timed MCTS Botzone adapter. Run `python tools/run_botzone.py --opening` after installing `requirements.txt`. The 19×19 Pygame application uses a separate legacy PyTorch checkpoint. Native UI runtimes and historical cloud jobs require additional build resources and configuration.

This is a clean source/model snapshot, not the private development Git history. Credentials, SSH keys, private service configuration, chats, raw self-play datasets and machine caches are excluded. Model publication is distinct from hosting an inference service.

## Attribution and usage rights

Public visibility does not by itself grant a new open-source license for original project code or weights. Existing copyright and attribution notices remain in effect. See [`NOTICE.md`](NOTICE.md). Third-party code retains its own licenses in `native/KataGomo` and `developer/licenses`.
