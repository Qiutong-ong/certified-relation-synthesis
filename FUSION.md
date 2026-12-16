# CRS 0.6-dev8 + SECA.1 融合实验版

本版本以原始 CRS-0.6-dev8.zip 为基础，保留全部历史计算路径、许可证、测试和数据记录。只引入 SECA 0.1 的反例分化与表征演化思想，不引入自动机学习器，不包含 dev9–dev12 或其他从零探索的独立实验。不是已经验证全面优于 dev8 的正式替代版本。

## 实际修改

- `crs_v05/refinement.py`：短指纹成为候选桶地址，发生碰撞时比较当前训练/验证特征面板上的标准化表达式输出。若出现差异，保留不同候选并记录见证行、差异值和候选索引。仍然只是经验性筛选，不是全局等价证明，也不能保证所有等价或非线性嵌套机会都被保留。保留原始搜索作为默认路径。
- `crs_v05/synth.py`, `bank.py`, `regions.py`：将该策略直接接入原有关系搜索；通过 `refinement=True` 启用。默认保持 dev8 行为；区域学习继承此选项。
- `crs_next/certified_argmax.py`：增加 `extend_basis`，追加新的投影方向，只计算新增的 W B 列，沿用不可写的权重及锚点快照。旧证书绑定旧模型 ID，不会被新模型覆盖。新增 `predict_full`，绕过候选筛选但使用原有多精度计算和证书接口。
- `crs_next/adaptive_argmax.py`：从昂贵查询的真实残差中提出新方向，有限预算下追加基。以单独验证面板交错计时，对比现有执行、增量表示和直接全量精确执行。使用预计未来查询数判断更新成本能否摊销。默认不自动启动更新，必须由调用方明确提供验证数据及预计查询数量。未通过则保留原路径；已通过的更新不会使旧证书失效。此运行时成本门控属于经验判断，不是未来速度保证；调用方负责确保验证数据与学习数据独立、具有代表性。旧证书仍由 dev8 的完整参考重放核验，不宣称已实现低成本独立证明检查器。

## API

```python
from crs_v05 import solve, Bank
from crs_next import CertifiedArgmax, AdaptiveArgmax

# 原始行为不变；需要分化候选时开启。
model = solve(X_train, y_train, X_valid, y_valid, refinement=True)
# Bank.learn(..., refinement=True) 也可使用。

base = CertifiedArgmax.from_queries(W, historical_queries, rank=4)
learner = AdaptiveArgmax(base, max_rank=12, max_examples=64, max_attempts=1)
for x in subsequent_queries:
    winner, receipt = learner.predict(x)
# 使用此前未参与学习的代表性查询；horizon 是预计未来查询数。
report = learner.adapt(independent_validation_queries, horizon=10000, add_rank=4)
winner, receipt = learner.predict(new_query)
assert learner.verify_receipt(new_query, winner, receipt)
# 也可显式使用全量精确执行（保留证书）。
winner, receipt = base.predict_full(new_query)
```

`Adaptation.new_rank` 为本次提出的候选基秩；实际当前秩用 `learner.rank`。`old_seconds` / `new_seconds` / `full_seconds` 分别记录现有路径、候选路径、全量精确路径的验证平均单次耗时中位数。`selected_execution` 为实际保留/选择的执行方式。成本门槛包含本次候选构建与验证/计时，不包含过去采集的历史费用；完整实验另外计入查询采集开销。旧快照以共享权重的形式存留，投影快照占用额外内存，更新次数和秩受限。系统并未实现开放式概念生成或学习规则自演化。

## 本轮真实数据结果

环境：单线程 CPU，NumPy/SciPy，scikit-learn 内置真实数据。随机划分和代码见 `crs_next/fusionbench.py`，原始数值见 `results/fusion_real.json` 和 `.log`。真实数据上的余弦最近邻分类，固定训练样本为权重，历史/更新/验证/测试查询互不重叠。计时为同一进程多次执行的中位数，未包含双方共同的初始模型建立成本。

| 数据 | 未见查询 | dev8 原路径总耗时（ms） | 自适应总耗时（ms） | 更新是否启用 | 增量建模 vs 完整重建 |
|---|---:|---:|---:|---|---:|
| Digits | 739 | 81.91 | 139.32 | 否 | 12.80× |
| WDBC | 125 | 11.97 | 52.69 | 否 | 6.86× |

两个数据集共864个未见查询，增量快照、完整重建快照和 dev8 精确参考决策一致。这里增量建模加速为**同一已知新基下的编译/构建成本**，不包括寻找新方向的成本，也不是端到端推理加速。直接全量精确执行带证路径的测试耗时为34.36和4.18 ms，均低于原筛选路径；普通 FP32 BLAS 更快，不具备同一显式精确性保证。

| 真实回归 | dev8 搜索耗时（ms） | 启用分化（ms） | 测试 NRMSE（两者相同） | 新增保留候选 |
|---|---:|---:|---:|---:|
| Diabetes（前三项特征） | 139.86 | 154.42 | 0.86015 | 1 |
| Linnerud（脉搏） | 139.33 | 137.85 | 0.99111 | 2 |

真实回归未发现可重复的精度提升，故默认不启用分化。另有专门构造的反例单元测试，用于验证短指纹误合并能够被修复；不将该测试视为现实基准优势。

## 复现

```bash
python -m pip install .
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -q
python -m pip install scikit-learn
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m crs_next.fusionbench
```

90项单元测试通过（dev8 原有81项 + 新增9项）。新增测试覆盖碰撞反例、经验仿射合并、增量模型的精确有理数参考、证书快照绑定、全量精确证书、拒绝和接受决策等。计时门控的确定性单元测试使用模拟时钟数值，只检验逻辑，不计入性能证据。

结论：本轮实现了真实的双向兼容改造，并使已有证书状态的增量扩展成本下降。未实现认知学习端到端净收益，不能宣称根本性突破。默认执行仍是 dev8；新功能供明确选择。没有新做 GPU 或真实大模型测试，没有验证学术首创性。

## SECA.2 调优

本文上方保留上传版 SECA.1 的说明与历史数据。本轮源码版本为 0.6.0.dev8+seca.2，逐次计时见 results/seca_tuning.json，结论见 REPORT-SECA2.md。

AdaptiveArgmax.adapt 从校验面板以固定等距索引抽取最多 16 个查询。交错拆成选择与确认两组，以两组中较低的单次节省时间计算回本查询量。确认时仍会用精确扫描复核获胜方案。调用方须提供独立且具代表性的面板。耗时字段是已执行组的均值，回本计算使用较保守的组间下界。批量查询可直接调用 model.predict_full_batch(Q)，返回与单条 API 相同结构的 (winner, receipt) 列表；此 API 复用原有浮点误差界和高精度回退。

复现实验需要原始上传 ZIP，以及 NumPy、SciPy 和 scikit-learn。运行后会重新写入逐次计时结果。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m crs_next.tuningbench /path/to/CRS-0.6-dev8-SECA-fusion.zip
```

## SECA.3

源码版本为 0.6.0.dev8+seca.3。研究报告为 REPORT-SECA3.md。旧测试与 API 随包保留。

```python
from crs_next import CertifiedArgmax, CoordinateArgmax, coordinate_order
from crs_v05 import solve

base = CertifiedArgmax(W, anchor)
order = coordinate_order(base, historical_queries, objective="margin")
engine = CoordinateArgmax(base, order, prefix=240, groups=4)
index, receipt = engine.predict(query)
assert base.verify_receipt(query, index, receipt)

law = solve(X_train, y_train, X_valid, y_valid, mode="symbolic_guarded")
```

prefix 必须小于特征数，示例面向 784 维图像。组数、坐标顺序与前缀均可在验证面板上预选。已有批量查询时，对照 base.predict_full_batch。

精度优先的可选入口是 `from crs_v05 import solve_residual`，同样接收训练与验证的四个数组，返回标准 Model。它允许更复杂的符号式，并在 Concrete 的留出比较中出现退步。各算法接口、实验记录和运行边界见本轮报告。
