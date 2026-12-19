# 核心实现与运行指南 · Implementation guide

[项目主页](README.md) · [原始评测口径](EVALUATION.md)

这个版本保留可独立验证的算法和接口，并用新建的 MuJoCo 场景替代专用机器人资产。**原项目成绩由历史评测记录复算。以下示例只验证算法行为。**

| 入口 | 读者可以验证什么 | 需要的输入 |
|---|---|---|
| `python scripts/evaluate.py` | 逐局严格判分、分层统计、接管比例 | 仓库 CSV，标准库 |
| `python -m transfer.demo` | 碰撞预演、接管、两轮纠错与回放 | MuJoCo，CPU |
| `python -m transfer.train_demo` | 纠错混采、流匹配反传、EMA、保存 | PyTorch，CPU，小型状态网络 |
| [Trainer](transfer/finetune.py) | 对接已有 OpenPI π0.5 模型 | 外部模型、观测适配器、训练数据与标定 |

## Quick start

Tested on Windows x64, Python 3.9.23, CPU. Run from the repository root in a clean virtual environment. No GPU, renderer or model download is required. To run only the simulation, install `requirements-sim.txt` instead and omit training and training tests. The small network has no image encoder or π0.5 weights.

~~~bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS: source .venv/bin/activate
python -m pip install -r requirements-train.txt
python -m pip check
python -m transfer.demo
python -m transfer.ablate
python -m transfer.train_demo --save tiny.pt
python -m unittest discover -v
~~~

如需匹配本次 Windows / Python 3.9 的间接依赖，在 pip install 命令后追加 `-c constraints-win-py39.txt`。其他平台未实测。出图另需 Pillow，见[评测说明](EVALUATION.md)。

预期现象：2、5、10 kg 均输出 `straight=False guarded=True`。两次纠错后窗口库从 16 扩至 32，每个已见训练条件连续稳定 50 拍。小网络训练 600 步，保存参数、EMA、步数、配方与标定。文件不含优化器状态，不能直接断点续训。

### 哪些结果可以独立复现

| 实验 | 输入与对照 | 本机结果与局限 |
|---|---|---|
| [控制器消融](transfer/ablate.py) | 2/5/10 kg × 95/125/160 mm 框高，每种控制方式 9 局，预算 200 拍 | 直行 9 局撞框；仅门控 9 局阻塞；直接放置与预审后接管均 9 局落稳。直接放置从复位即启动，故两者接管时刻不同。 |
| [小模型离线检查](transfer/train_demo.py) | 训练种子 7，噪声种子 31，单条 7 kg、135 mm 框高参考轨迹。只统计四个实际运动的滑台，前 16 拍平均绝对误差 | 初始 126.22 mm，保持上一命令 25.28 mm，训练后 16.69 mm。该开发探针用于调试，不参与训练与分位数拟合。重叠窗口不独立。 |

训练检查使用最终原始权重、10 步 Euler 采样及 τ=0.6。它没有驱动物理演示中的直线策略、近邻学生或放箱控制器。误差下降不代表闭环成功率提升。

## 1 · π0.5 动作专家微调

[finetune.py](transfer/finetune.py) · [CPU 测试模型](transfer/train_demo.py) · [训练测试](tests/test_training.py)

- 输入为 40 步绝对动作，18 个关节减去同一个上一拍下发命令。索引 7、15 的夹爪保留绝对开度。按训练集 q01/q99 缩放，20 维补零到 32 维。补齐通道不参与项目损失。
- 采样 t，构造 xₜ = (1−t)a + tε，目标速度为 ε−a。通过输出投影钩子读取带符号的预测速度 v。仅凭框架返回的平方误差无法还原动作方向。
- 关节按归一化半跨度平方加权，设置均值 0.35 倍的下限。腕部乘 1.15，末四个躯干通道乘 1.50。夹爪单独归一、乘 1.22，采用阈值 0.35 的稳健损失。前 5 步与其后 11 步时间权重分别为 4 和 1.8，最后按均值归一。
- 用 xₜ−tv 估计前 16 步动作，反归一化后检查逐关节限位余量及夹爪下界。第 11–16 步关节惩罚乘 1.5。总损失为流匹配损失加两倍边界惩罚。推理端仍需碰撞和限位检查。

### OpenPI adapter

The adapter expects the eager PyTorch API with `pi05=True`, horizon 40, action dimension 32, an `action_out_proj` module and separate PaliGemma and Gemma expert branches. The caller supplies a loaded model and upstream observation objects, including processed camera views, image masks, tokenized prompt, token mask and state. Use float32 calibration tensors on the same device. This bridge was tested with an API-compatible small network. A pretrained OpenPI run was not performed.

~~~python
from transfer.finetune import Calibration, Trainer, sample

def fit(model, batches, q01, q99, lower, upper, destination):
    cal = Calibration(q01, q99, lower, upper)
    trainer = Trainer(model, cal)
    for observation, absolute, issued in batches:
        # absolute [B,40,20], issued [B,20]
        metrics = trainer.update(observation, absolute, issued)
        if metrics["step"] == trainer.cfg.steps:
            break
    trainer.save_expert(destination)
    return trainer
~~~

`q01/q99` are length-20 **residual-action** quantiles, except the two absolute grippers. Joint limits follow the 18 non-gripper channels in order. Use matching state and prompt encoders, including the issued anchor. Default recipe: 4,000 steps, 150 warmup, peak 3e−6, floor 2.5e−7, gradient clipping 0.8, EMA 0.9985 and a learning-rate-scaled pull toward initial parameters. The trainer keeps two additional expert copies in memory. For inference, load matching EMA keys into the same base and call `sample(model, observation, issued, cal)` for 10 Euler steps at τ=0.6. Outputs are absolute. Do not add the anchor again.

## 2 · DAgger 纠错与数据准入

[dagger.py](transfer/dagger.py) · [两轮示例](transfer/demo.py)

学生闭环执行 → 保存接触前快照 → 从快照尝试多个越框高度 → 五次多项式生成平滑路径 → 回放整段 → 合格后每 8 拍切一个 H40 窗口。窗口锚点取本窗口之前的下发命令。未登记的训练家族在调用教师前被拒绝。

- **可运行示例**：用带距离门限的近邻学生展示窗口如何改变后续动作。每执行 8 步重新查询。第二轮增加框高后重新采样，再复测两个训练条件。这个结果只说明纠错数据能在已见条件回放。
- **20 维接口**：`admit_robot_plan` 对外部求解结果检查首步跳变、逐步连续性、40 步偏移及夹爪变化。调用方提供完整回放器，返回 pre-action 状态、稳定时长、非法接触、净空和完成标志。该接口不包含原机器人求解器。
- **训练混采**：原实验每批 7 个常规、2 个扰动、1 个动态、6 个后段纠错窗口。静态示例单独配置 heavy 槽，缺少 DYN 时原采样器会报错。四轴滑台位移只做张量接口测试，没有弧度意义。原训练的分高度与阶段采样、图像编码、状态噪声、显存管理和优化器参数分组未完整移植。

## 3 · Route 1 视觉几何与交接

[route1.py](transfer/route1.py) · [几何和回放测试](tests/test_sim.py)

给定有序的去畸变角点与相机内参，利用平面单应矩阵恢复相机系箱体位姿，经相机外参转到机器人基座，再把箱体系的左右抓取点一起变换。求解器堆叠双手雅可比，采用阻尼最小二乘和限幅迭代。双臂共享的关节只占一列。

`RimTracker` 对箱沿位移使用 4.5 mm 死区和 30 mm 离群门限。下探时仍变化至少 3.5 mm 则顺延 16 拍，最多顺延 32 拍。`route_chunk` 接收调用方计算的 IK 路径，在末段 24 拍逐渐交给策略。角点检测网络、实际相机外参和机器人标定均未发布。示例中四轴 IK 直接使用仿真坐标，单元测试另用已知投影验证位姿恢复。

## 4 · FastHarness 执行层

[物理副本与场景](transfer/scene.py) · [预审和接管](transfer/harness.py) · [重抓与负载状态机](transfer/supervisor.py)

原控制思路按两个层次拆开，便于分别验证。

1. **动作预审**。独立复制 MuJoCo 数据，按 25 Hz 执行窗逐拍检查，每拍检查 20 个物理子步。若有风险，对原候选、半速候选和可选重采样按无风险步数、净空排序。全部不可行时返回安全前缀或阻塞。小场景对任何非原样放行直接转入抬升、居中、下放和保持。
2. **决策层**。独立的 `Supervisor` 消费腰矩、夹持、框口、净空、进展等遥测，输出策略、放置、撤手、保持或重抓阶段。重抓最多两次，总预算 420 拍。执行器必须反馈阶段是否完成，并在预算耗尽时停止。这里提供决策逻辑，各机器人须另外实现底层动作原语。

**仿真边界**：新 MJCF 只有左右两组 X/Z 滑台和受约束料箱，等式约束代表已建立的抓持。无腕部旋转、夹爪松脱或真实腰部。示例采用落座稳定 50 拍且全程未碰框的独立判据。原系统的 800 拍完整判分见[评测说明](EVALUATION.md)。
