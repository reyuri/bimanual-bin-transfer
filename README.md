# Bimanual Bin Transfer

[English](README.en.md) · [逐局数据浏览](https://reyuri.github.io/bimanual-bin-transfer/explorer.html) · [实现指南](IMPLEMENTATION.md) · [评测口径](EVALUATION.md)

面向汽车制造物流场景的**双臂人形机器人 VLA 仿真训练与闭环执行系统**。机器人从 400 / 540 / 680 mm 三档货架取出小料箱，双臂协同抬升、越过大料框边沿，落稳后松爪撤臂。

<p align="center">
  <a href="https://reyuri.github.io/bimanual-bin-transfer/#robot"><img src="assets/z1-h.gif" width="41%" alt="ZDL Z1-H 拟用本体演示"></a>
  <a href="https://reyuri.github.io/bimanual-bin-transfer/#sim"><img src="assets/expert.gif" width="55%" alt="MuJoCo 5 kg 专家示范，540 mm 货架，四视角同步"></a>
</p>
<p align="center"><sub>左：拟用本体 ZDL Z1-H。右：MuJoCo 专家示范，5 kg。点击可播放原速视频。搬运策略全部在 MuJoCo 中评测。</sub></p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig/results.zh.dark.svg">
  <img src="assets/fig/results.zh.light.svg" alt="2、5、10 kg 五组评测中，原生 π0.5、加入 Route 1、再加入 FastHarness 的严格成功率">
</picture>

**严格成功**要求执行满 800 拍、完成任务、全程零错误零非法接触、末态稳定至少 2 秒。静态评测为 40 个场景 × 3 个种子，动静配对为 35 个场景各跑一次静止对照和一次途中横移。10 kg 的 Route 1 对照只有首个种子。

### 六个改变项目走向的发现

| 现象 | 证据 | 处理方式 |
|---|---|---|
| 离线误差已经很低，闭环却一局不成 | 权重不变，只调执行节奏与采样噪声，**0/10 → 74/90** | [每次推理执行 16 拍，初始噪声乘 0.6](#执行节奏比权重更先成为瓶颈) |
| 负载越重，箱体越往下沉 | 以实测角为锚点，10 kg 保持不动也会**每秒下沉 26 – 68 mm** | [动作块以上一拍下发指令为锚点](#动作块的锚点) |
| 图像里有位置信息，动作却没用上 | 特征线性探针误差 3.4 mm，换图后动作只变 0.01 – 0.03 rad | [用 Route 1 显式接管抓取前的视觉对准](#04route-1视觉定位几何控制与-π05-接力) |
| 纠错数据加多，成绩反而下降 | 开发集从 **29/60 降到 18/60**，转向决策前的标签左右矛盾 | [只在转向之后、且误差持续收敛时取样](#dagger-纠错与标签时机) |
| 10 kg 前倾后直不起腰 | 自重约 49 N·m，箱体再加约 54 N·m，超过 99 N·m 限幅 | [收臂缩短力臂，按实测力矩提前卸载](#0610-kg腰部力矩成为约束) |
| 执行层是否只适配某一份权重 | 换成另一套策略，2 kg **96/120 → 120/120**，5 kg **93/120 → 120/120** | [执行层与策略解耦](#换一套策略是否仍然有效) |

## 01　系统架构

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig/system.zh.dark.svg">
  <img src="assets/fig/system.zh.light.svg" alt="训练闭环与 25 Hz 执行闭环，失败回合经重新规划和回放验收后回到训练集">
</picture>

| 任务配置 | 规格 |
|---|---|
| 本体 | ZDL Z1-H · 20 DoF，左臂 7 + 右臂 7 + 腰部 4 + 左右夹爪 2 |
| 感知与控制 | 头部、左腕、右腕三路 RGB · 640 × 480 · 25 Hz 指令 · 物理步长 1 ms |
| 搬运对象 | 小料箱 400 × 300 × 148 mm → 大料框 650 × 450 × 300 mm |
| 工况 | 三档货架，覆盖不同初始位姿、光照、负载与途中位置扰动 |

训练时从失败前的状态重新规划，只有通过物理回放的纠正轨迹才进入训练集。执行时按抓持、抬离、落座、松爪、撤臂五个事件记录进度，定位一次搬运究竟在哪一步丢分。

## 02　Jetson Thor 端侧评测与模型选型

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig/thor.zh.dark.svg">
  <img src="assets/fig/thor.zh.light.svg" alt="五个 VLA 模型在 Jetson Thor 上的原生时延、最快时延与 540 mm 搬运试验成绩">
</picture>

在 Jetson Thor T5000（120 W）上用同一条双臂取放轨迹的 50 个观测时刻测试，预热后计时 3 轮，batch size 为 1。预算为平均每个动作块 **≤ 200 ms**。

| 候选模型 | 最快部署方式 | 平均时延 | 采样峰值显存 | 整板功耗 | 结论 |
|---|---|---:|---:|---:|---|
| π0 | torch.compile | 119.8 ms | 7,306 MiB | 89 W | 晋级 |
| GR00T N1.7 | TensorRT | 124.0 ms | 8,002 MiB | 96 W | 晋级 |
| **π0.5** | **TensorRT / torch.compile** | **134.8 / 137.3 ms** | **6,562 / 7,688 MiB** | **92 / 90 W** | **晋级，保留两条部署路径** |
| RDT-1B | TensorRT，文本特征预缓存 | 151.3 ms | 4,547 MiB | 102 W | 有条件晋级 |
| LingBot-VLA 2.0 · 6B MoE | FlashAttention + compile | 399.8 ms | 12,796 MiB | 73 W | 超出预算，暂缓 |

π0 推理更快，但在 540 mm 货架的 20 局搬运试验中，π0.5 完成 **16/20**，π0 为 6/20，RDT-1B 为 1/20。π0.5 同时满足时延和任务要求，成为后续唯一微调基座。各模型训练预算不同，† GR00T 只有早期诊断点，结果仅用于本项目选型。

## 03　训练与闭环调试

**π0.5 微调方式**　冻结 PaliGemma 视觉语言主干，用流匹配目标全参数微调动作专家的 18 层 Transformer，同时更新动作输入、输出投影和时间条件 MLP。固定高度阶段使用 160 条示范、69,066 个 40 步窗口，训练 8,634 步。[逐层配置与训练参数](IMPLEMENTATION.md)

| 阶段 | 核心任务 | 主要成果 |
|---|---|---|
| 1 · 端侧筛选 | 测量三路视觉输入下的时延、显存与功耗 | 5 个候选中 4 个进入任务验证 |
| 2 · 固定高度 | 生成专家示范，微调动作专家，优化重规划频率 | 固定高度 16/20，扩大扰动后 7/10 |
| 3 · 多高度训练 | 扩展至 2 kg、三档货架，开展 DAgger 纠偏 | 一轮从 136 个失败回合解出 105 条纠正轨迹，得到 888 个窗口 |
| 4 · 视觉与双臂 IK | 跟踪箱体位移，抓稳后交给 π0.5 | 2 kg 配对试验 70/70 抬离，56/70 严格完成 |
| 5 · 5 kg 重载 | 加强夹持、分段微抬，加入 FastHarness | 配对试验 20 → 46 → 70，共 70 局 |
| 6 · 10 kg 重载 | 抬升后纠偏、腰矩防护、近框制动 | 静态 108/120，34 个场景三次均成功 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig/execution.zh.dark.svg">
  <img src="assets/fig/execution.zh.light.svg" alt="左：同一权重在不同执行步长下的成功率。右：不同动作锚点下 10 kg 料箱的高度变化">
</picture>

### 执行节奏比权重更先成为瓶颈

首版 π0.5 的前 5 步关节误差只有 0.0052 rad，每执行 5 拍重规划一次时却是 0/10。箱体能抬起，但倾斜到 20° – 46°。逐级延长执行窗口后，双臂在同一动作块内保持配合，重规划接缝也随之减少。再把流匹配的初始噪声乘以 0.6，抑制偶发的偏离采样，九个种子累计 **74/90**。该组试验使用 10 个固定开发场景，最差种子为 6/10。

### 动作块的锚点

位置伺服在负载下总会低于指令，这段差值正是托住重量的力。如果把策略输出的相对动作加到**实测关节角**上，每次重规划都会丢掉这段差值，箱体逐块下沉。以**上一拍下发指令**为锚点则保持不动。`python -m transfer.anchor` 可在简化场景中复现该现象，数秒完成。

### DAgger 纠错与标签时机

从失败前的快照重新规划，整段回放合格后，只从接管时刻之后的纠正段截取 40 步窗口。原系统在接管后 0–52 拍内取 7–8 个固定位置，前密后疏；公开的精简实现改为每 8 拍取一个。早期一版在箱体转向决策之前就写入纠偏动作，同一画面被标成向左和向右两种答案，回归结果趋向两者的平均。修正后只在转向 3 拍之后取样，并要求 40 步内残差收敛到起始值的 35% 以下。[规则实现](transfer/dagger.py)

## 04　Route 1：视觉定位、几何控制与 π0.5 接力

抓取前，箱体偏移会改变两只手的目标位置。策略的视觉特征足以分辨这个偏移，线性探针误差为 3.4 mm / 0.84°，但替换图像只让动作改变 0.01 – 0.03 rad，替换本体状态则改变 0.10 – 0.13 rad。策略主要依赖本体状态，于是把抓取前的视觉对准交给显式几何控制，在**夹持稳定、料箱微抬之后**再交还策略。

| 执行阶段 | 方法 | 解决的问题 |
|---|---|---|
| 初始定位 | GlobalCornerNet → CornerNetV2 → PnP | 从四个角点估计料箱位置和偏航角，平均误差 2.49 mm |
| 悬停跟踪 | RimNet 每 16 拍更新箱沿位置，单次 0.44 ms | 过滤异常跳变，箱体移动时推迟下探 |
| 双臂抓抬 | 在料箱坐标系定义抓点，联合求解双臂 IK | 双手跟随箱体平移和旋转，同步合爪并微抬 |
| 策略交接 | 逐步降低 IK 权重（2 kg 用 32 拍，5/10 kg 用 24 拍），交给冻结的 π0.5 | 避免交接时目标跳变，继续转运与放置 |

5 kg 途中横移的 35 局中，原生策略完成 **9 局**，加入 Route 1 后完成 **24 局**。2 kg 配对试验中，Route 1 已经 **70/70 抬离并落座**，仍有 14 局未通过严格判定，问题转移到入框、撤手和稳定保持。

## 05　FastHarness：执行时的预演、监测与恢复

参考 [FastHarness 论文](https://arxiv.org/abs/2610.31427)，根据任务阶段调度监督。常规动作走快速路径，遇到异常再进入受监督的局部恢复。本项目冻结策略权重，使用 **MuJoCo 物理副本、接触状态与腰部力矩**判断何时干预。

| 模块 | 执行动作 |
|---|---|
| 动作预审 | 预演即将下发的动作窗口，有碰撞或越界风险时重采样、减速或截断 |
| 状态监测与恢复 | 监测抓空、抬升停滞和腰矩饱和，在有限步数内退避、重抓或直腰卸载 |
| 主动放置 | 越框前调整姿态，靠近侧壁时先居中再下降，松爪后检查撤手净空并保持稳定 |

**2 kg · 低位抬升停滞**　左侧深弯腰时抬升停滞。右侧先直腰减小力臂，再沿弧线转运，末态稳定 **13.12 秒**。

[![2 kg 低桌，左侧 R1，右侧加入 FastHarness](assets/2kg.gif)](https://reyuri.github.io/bimanual-bin-transfer/#2kg)

**5 kg · 转运碰撞**　左侧在 16.54 秒碰到邻箱，最大倾角约 52°。右侧先抬高越障，再对心下放，末态稳定 **13.60 秒**。

[![5 kg 高桌，左侧 R1，右侧加入 FastHarness](assets/5kg.gif)](https://reyuri.github.io/bimanual-bin-transfer/#5kg)

### 哪些动作改变了结果？

| 配对评测 | 失败转成功 | 成功转失败 | 有改善的场景 | 场景级精确检验 | 预审拒绝 | 主动放置占比 |
|---|---:|---:|---:|---:|---:|---:|
| 2 kg | 14 局 | 0 | 10/35 | p = 0.002 | 0 次 | 24.3% |
| 5 kg | 24 局 | 0 | 17/35 | p < 0.001 | 9 次 | 27.0% |

2 kg 的 70 局中，预审没有拒绝过动作，仍多完成了 14 局。增益主要来自主动放置在碰撞前接管，只看拦截次数会漏掉它。简化场景的对照给出同样结论：3 种负载 × 3 种框高下，直接执行全部碰框，只开预审全部停在框前，加入主动放置后全部落稳。

### 换一套策略是否仍然有效？

把 Route 1 组合换成另一套**视觉动作头策略**，场景和种子位不变，执行层不改。

| 负载 | 视觉动作头策略 | 加入 FastHarness | 失败转成功 | 有改善的场景 | 重抓成功 |
|---|---:|---:|---:|---:|---:|
| 2 kg | 96/120 | **120/120** | 24 局 | 9/40 | 21/21 |
| 5 kg | 93/120 | **120/120** | 27 局 | 9/40 | 18/18 |

单独运行时，40 个场景中分别有 38 个和 40 个在三个种子上结论一致。失败由场景决定，换种子重跑没有帮助，需要执行层改变动作。[逐局数据](data/policy_swap.csv)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig/timeline.zh.dark.svg">
  <img src="assets/fig/timeline.zh.light.svg" alt="2、5、10 kg 静态评测中各事件发生时间的中位数与四分位区间">
</picture>

## 06　10 kg：腰部力矩成为约束

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig/heavy.zh.dark.svg">
  <img src="assets/fig/heavy.zh.light.svg" alt="10 kg 首种子四轮迭代的分高度成功率，以及三种子 120 局的逐场景结果">
</picture>

低桌取箱时躯干深弯，机器人自重在腰部产生约 49 N·m。箱心离躯干超过 0.46 m 时，10 kg 料箱再增加约 54 N·m（折算到腰关节的等效力臂约 0.55 m），合计超过电机 99 N·m 的限幅，表现为悬停、超时或前倾。动力学偏置项只包含机器人自重，因此防护条件同时读取**偏置力矩与执行器实际力矩**，在饱和前收臂、直腰。

首个种子的 40 局依次从 20 提升到 28、36、37。三种子剩余 12 局失败均涉及左框，其中 11 局来自 400 mm 低桌。10 kg 的参数在这 40 个场景上调试过，成绩代表已知布局下的能力。

## 07　代码与复现

| 文件 | 内容 |
|---|---|
| [transfer/finetune.py](transfer/finetune.py) | 动作专家微调、相对动作标定、加权流匹配损失、EMA |
| [transfer/dagger.py](transfer/dagger.py) | 失败快照、教师重规划、回放准入、标签时机检查 |
| [transfer/route1.py](transfer/route1.py) | 平面 PnP、箱沿跟踪、双臂阻尼最小二乘 IK、策略交接 |
| [transfer/harness.py](transfer/harness.py) · [supervisor.py](transfer/supervisor.py) | 物理副本预演、候选排序、主动放置、重抓状态机 |
| [transfer/anchor.py](transfer/anchor.py) · [ablate.py](transfer/ablate.py) | 锚点实验、预审与放置对照 |
| [scripts/evaluate.py](scripts/evaluate.py) · [stats.py](scripts/stats.py) | 500 局重新判分、场景级区间与配对检验 |

~~~bash
python scripts/evaluate.py                 # 重新判分，仅需 Python 标准库
python scripts/stats.py                    # 场景级置信区间与配对检验
python -m pip install -r requirements-sim.txt
python -m transfer.demo                    # 简化 MuJoCo 搬运与两轮纠错
python -m transfer.anchor                  # 复现锚点错误导致的下沉
python -m transfer.ablate                  # 对照动作预审与主动放置
~~~

## 原定计划和项目局限

**原定计划：** 将已验证的方案部署到 Jetson Thor 与 Z1-H，用相机和本体传感器替代仿真状态，完成双臂抓取、搬运、放置与异常恢复的真机闭环。

**项目局限：** 由于项目中止，未能在 Z1-H 真机上验证料箱搬运闭环。FastHarness 读取仿真真值并依赖物理副本，迁移到真机需要先补上状态估计。
