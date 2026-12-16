# CRS dev8 + SECA.1 fusion (experimental)

See [FUSION.md](FUSION.md) for the integrated APIs, real-data results and limitations. The original dev8 execution path remains the default. This release adds optional counterexample refinement and cost-gated, immutable certified representation growth. No separate SECA automata code is bundled.

---

# CRS 0.6-dev8 — certificate-focused polish

**Dev8** extends residual obligations with task-invariant quotient compilation, certified FP32/FP64/exact-integer decision refinement, immutable numeric snapshots, and receipt replay. See [REPORT-dev8.md](REPORT-dev8.md) for the proof sketch, limitations, audit, reproducible ablations and related work. Original historical benchmarks below remain historical. New results: `results/polish_dev8.csv`, `results/cancellation_dev8.csv`, `results/dev8_source_inventory.csv`.

# CRS · 0.6.0.dev6

CRS 从数值样本学习可执行关系，可将这些关系编译成连续输入的 CPU 内核，或为离散扫描生成查找表。二分类风险模块单独接收概率与组标识，支持外部分类器。动力学模块将状态增量导出为相同的 Model 表达式。

[本轮实验结果](REPORT.md) · [逐次记录](results) · [表格合成与 CLI](crs_v05/README.md) · [数据来源](DATA_PROVENANCE.md)

## dev6 分提前量关系编译（可选）

在 dev5 的共享时间映射、局部残差和周期模板基础上，按目标通道与 24 步提前量划分关系块。验证数据先用于原模型权重选择，再分成两个时间段独立检查关系块的预测增益。只编译在两个时段均有至少 0.5% MSE 降幅且各有至少 48 个有效目标的块；推理时仅取保留的跨通道特征。默认接口仍为 dev5，适合已有生产调用。新模式须显式开启。

```python
from crs_next import PanelForecast

model = PanelForecast(period=24, weekly=True, relation_gate=True)
model.fit(train, validation)  # 验证至少 672 行；训练仍须满足原周期模板要求
path = model.forecast(history, 96, origins=origins)
print(model.core.lead_gate.sum(), model.core.lead_gate.size)
```

`LeadRelationWide` 为直接接口，`RelationWide` 为整通道筛选消融。两者使用 8192 行分块的共享岭统计量累积。直接 96 步预测为当前实验支持的口径；短块递归可运行，但未进行预测质量验证，不能将直接预测的审查结果当作递归保证。筛选是经验性的，验证后的分布变化可能使关系失效。冻结计划不得配合原地改写模型参数使用。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -q
python -m crs_next.leadbench
python -m crs_next.leadbench --stress
python -m crs_next.grambench full
python -m crs_next.grambench 8192
python -m crs_next.relationbench  # 补充周均值岭回归及 LightGBM 比较
```

真实单通道补充实验使用 statsmodels 的 Victoria 电力负荷测试数据（需安装 statsmodels，若安装包没有该 fixture 则跳过），原五组多通道数据需要联网下载。可按原数据流程运行 `python -m crs_next.realbench pems04 phase_lead`；将 pems04 替换成 pems08、electricity、traffic、beijing 即可。`phase_coarse` 为整通道筛选对照。dev5 已有记录通过 `python -m crs_next.check_real` 核验；本轮没有重跑原五组原始数据。完整实验及限制见 [dev6 报告](REPORT.md)，历史结果见 [dev5](REPORT-dev5.md)。

## dev5 高维多步预测

按等间隔连续采样，输入为时间 × 通道。例中 x 为小时级原始数值矩阵，至少 2000 行，通道顺序固定，缺失需先按历史填补，移除训练期恒定列。时间序号从训练首行 0 开始。五分钟数据设置 period=288 并准备至少 8064 行训练记录。历史版本见 [dev4](REPORT-dev4.md)。

```python
import numpy as np
from crs_next import PanelForecast

def forecast(x):
    a, b = int(len(x)*.6), int(len(x)*.8)
    model = PanelForecast(period=24, weekly=True).fit(x[:a], x[a:b])
    t = np.arange(b, len(x)-23, 24)
    model.calibrate(x[t[:,None]+np.arange(-336,0)],
                    x[t[:,None]+np.arange(24)], origins=t)
    history = x[-336:][None]
    bounds = model.interval(history, origins=[len(x)])  # 24 步下界、点估计、上界
    path = model.forecast(history, 96, block=24, origins=[len(x)])
    return bounds, path
```

校准须提供真实历史结果，缺失位置可传 mask。样本不足的通道或步长返回无限区间。默认 weekly=False 使用 Wide。周模板至少需要四个完整周。示例只返回静态区间，按完整反馈调整宽度见 crs_next/applicationbench.py。

在解压后的 CRS 目录运行。最后一条命令会下载校验数据至 ../real11，重算并覆盖本轮结果。只查看已有记录时运行 check_real 即可，无需数据。

```bash
python -m pip install -r crs_next/requirements.txt
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m unittest discover -q
python -m crs_next.check_real
python -m crs_next.check_real --reproduce
```

## dev4 单独校准的预测前缀

新模块面向已经知道未来动作序列的离线预测。参考数据、校准数据、最终测试数据必须相互独立。输入为 NumPy 数组，B 指轨迹条数，D 指状态维度，L 指历史动作数，H 指未来动作数。

```python
from crs_next import Horizon, Replay, FrontierPlanner, transport

def prepare(law, training_states, reference, calibration):
    # training_states [N,D], reference 为状态 [B,T+1,D] 和动作 [B,T]
    engine = Horizon(law, training_states)
    replay = Replay(engine, *reference, pairs=8)
    planner = FrontierPlanner(replay, native=False)
    # 校准用观测 [B,L+1,D]、过去动作 [B,L]、未来动作 [B,H]、真值 [B,H,D]
    planner.calibrate(*calibration, tolerance=.15, alpha=.1)
    return planner

def issued(planner, observations, past, future):
    paths, lengths = planner.predict(observations, past, future)
    return [row[:n] for row, n in zip(paths, lengths)]
```

law 由 Trajectory 拟合。Linux 配备 g++ 时可选择 native=True。模型与执行后端应在校准前冻结。每个实例仅接受一次校准。拒绝步为 NaN，长度可以为零。模型分布改变后，先用独立的新轨迹执行 `updated, losses = transport(law, new_episodes)`，再用新模型构建 Horizon、Replay 和 FrontierPlanner，另取新数据重新校准。没有独立参考模型时可以用 `Replay.from_model(engine, updated)`。此时只有起点扰动探测，需自行复测。参数迁移仅支持显式 Trajectory。

**使用边界。** dev4 的评分需要完整动作计划及整段模拟。它不能节省被拒绝前缀之后的模拟成本。需要按预算逐步停算时，仍可使用下方 dev3 的 Planner。旧版实验见 [dev3](REPORT-dev3.md)、[dev2](REPORT-dev2.md) 和 [dev1](REPORT-dev1.md)。

## dev3 可控时域预测

给定训练好的 Trajectory、训练状态矩阵、独立校准历史和新观测，返回预测值、分数、每条轨迹可用步数和实际计算量。

```python
from crs_next import Horizon, Planner

def predict(law, training_states, calibration, request):
    engine = Horizon(law, training_states)
    planner = Planner(engine, native=False)
    obs, previous_actions, controls, truth = calibration
    gate = planner.calibrate(engine.estimate(obs, previous_actions),
                             controls, truth, tolerance=.15, alpha=.10)
    obs, previous_actions, controls = request
    start = engine.estimate(obs, previous_actions)
    budget = max(len(controls), controls.size // 2)
    return planner.predict(start, controls, gate=gate, budget=budget)
```

输入为 NumPy 数组。training_states 是 N×D，历史观测 B×(T+1)×D，历史动作 B×T，未来动作 B×H，校准真值 B×H×D。T 至少为 2。校准和请求批大小可以不同。仅使用每行返回长度以内的预测，其余步为 NaN。预算按主轨迹步计，每步还包含 2D 次探测。仅预算模式不具备风险校准性质。每次更换模型、状态定义、时域、数据分布或执行后端都应重新校准。重复调用时复用已冻结的校准结果，避免反复选阈值。native=True 在 Linux 使用 g++，要求没有回退到 World 的 Trajectory，其他情况用 Python 后端。Horizon.forecast 仅用于重现开发实验。

## 安装与最小示例

在 Linux、Python 3.12、GCC 14 上验证。核心依赖为 NumPy 与 SciPy，Continuous 需要本机 g++，编译结果仅在当前进程使用。

```bash
python -m pip install .
```

```python
import numpy as np
from crs_next import Model, Continuous

model = Model([("*", 0, 1), ("*", 0, 2)], np.array([1., 2.]), 0., 0.)
kernel = Continuous(model, 3, column=True)
print(kernel.predict([[2., 3., 4.]]))  # [22.]
```

也可以用 `solve(X, y, V, v, mode="stable")` 训练后传给 Continuous。频繁调用时复用编译对象。浮点重排可能放大消减误差，尤其在病态公式中，部署前应在目标域校验。对连续计算以外的工作负载可用 `Grid(model, axes).predict(codes)`。

## 含噪轨迹与表格回归

```python
from crs_next import Trajectory, robust_solve

def forecast(episodes, initial, future_actions):
    law = Trajectory(episodes)  # episodes 是 (states[T+1,D], actions[T]) 列表
    return law.rollout(initial, future_actions)  # [B,D] 和 [B,H] 产生 [B,H,D]

def forecast_with_history(episodes, history, past_actions, scale, future_actions):
    law = Trajectory(episodes, angles=(0,))  # 示例中第 0 列为弧度角
    start = law.condition(history, past_actions, scale)
    return law.rollout(start, future_actions)
```

每条轨迹独立，按顺序留出后 20% 轨迹选式。每步一个标量动作。至少 10 条轨迹，前 80% 合计至少 120 次转移。历史观测形状为 [B,L+1,D]，对应动作 [B,L]，scale 为训练观测各列的正标准差。普通表格可调用 `robust_solve(X, y, V, v)` 返回 Model，或用 `repair(X, y)` 得到修正标签及各行的修正权重。请保留原始标签供审计。边界模块 `EventGuard(law, calibration_episodes)` 需要独立的高精度校准记录，适合存在重复精确重置的系统。

## 风险接口

```python
from crs_next import LadderGate

def select(p_cal, g_cal, p_audit, g_audit, y_audit, p_new, g_new, version):
    gate = LadderGate(p_cal, g_cal, version)
    steps, passed = gate.audit(p_audit, g_audit, y_audit, limit=.15, alpha=.05)
    accepted, reasons = gate.apply(p_new, g_new, version)
    return accepted, reasons, steps, gate.trace
```

三个数据段须分离，分类器在校准前冻结。传入正类概率和整数分组。同一版本标识应绑定模型、预处理和组定义。每个实例只允许审计一次。拒绝项需要额外复核资源。要求硬性复核预算时可使用 Router.route，但它没有 LadderGate 的固定阈值统计性质。

## 复现实验

在项目根目录执行。下载脚本需 curl，向上一级目录的 uci05、riskdata 写入经过 SHA-256 核对的原始数据。实验重写同名 CSV，请先保存现有副本。

```bash
python -m pip install -r crs_next/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m unittest discover -q
python -m crs_next.frontierbench
python -m crs_next.shiftbench
python -m crs_next.transferbench
python -m crs_next.check_frontier
# 以下为历史实验
python -m crs_next.planbench
python -m crs_next.jointbench
python -m crs_next.check_plans
# 复现早期开发对照与历史实验
python -m crs_next.horizonbench
python -m crs_next.download
python -m crs_next.noisebench
python -m crs_next.historybench
python -m crs_next.eventbench
python -m crs_next.tablebench
python -m crs_next.summary
# 上一轮的独立对照，见 REPORT-dev1.md
python -m crs_next.riskbench
python -c 'from crs_next.riskbench import run; run(dev=True); run(shift=True)'
python -m crs_next.continuousbench
python -m crs_next.worldbench
```

保留 crs_v05 的表格接口及既有成绩记录。新项目只安装 crs_v05 和 crs_next 两个包。Apache-2.0，详见 LICENSE 和 NOTICE。

## Dev7: Residual Obligation Calculus (opt-in)

See [REPORT-dev7.md](REPORT-dev7.md) for the mathematical claims, assumptions,
measurements and limitations. Historical defaults are unchanged.

```python
from crs_next import CertifiedArgmax, CertifiedWide, Evidence
# weights [vocab, hidden], historical_queries [n, hidden], finite float32
engine = CertifiedArgmax.from_queries(weights, historical_queries, rank=8)
index, receipt = engine.predict(query)
# Exact real argmax of float32 inputs, earliest index on ties.
assert receipt.obligation.kind == Evidence.EXACT
# A fitted PeriodicWide or LeadRelationWide:
wide = CertifiedWide(fitted_model)
point, receipt = wide.predict(history, origins, horizon=96, tolerance=0.05)
assert receipt.obligation.bound <= 0.05  # relative to wide.full, not future truth
```

`Obligation`, `compose`, and `audit_fixed_policy` retain distinct deterministic,
statistical and empirical semantics. The declarations assume trusted producers;
they are not a general theorem prover. No recursive forecast certification.
Run the new tests and benchmarks using the commands in REPORT-dev7.md.
