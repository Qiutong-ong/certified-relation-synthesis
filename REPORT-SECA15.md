# SECA.15 — 性质驱动的关系轨道计算

版本 0.8.1.dev7+seca.15。以 SECA.14 为基线，保留原始抽象路径 `reference=True`、历史求解器、精确检索内核及原数据。新机制默认启用于可选的 AbstractRelationSpace.propose；不改变普通 solve 或 propose_accuracy 的默认算法。

## 机制与适用边界

1. 端口置换分析：对1–3端口模板从有类型的表达式树导出交换不变子群 G，使用 Burnside 计数 `(sum(m**cycles(g) for g in G))/len(G)`，按字典序生成轨道代表。对二元完全对称模板，原 m² 次绑定降至 m(m+1)/2 次。最终结构去重仍保留。默认预算计入轨道代表；`legacy_budget=True` 保留旧的枚举预算。
2. 有符号性质：以自主实现的保守符号规范形推导端口置换与输出符号之间的关系。加减、乘积、sin 的奇性、cos/abs 的偶性可组合；其他子树保持不透明。禁止结合律重排、消去、幂和除法改写。该规则是实数域恒等式推导，不是任意 IEEE 浮点值的形式证书。对可证明的交换反号/不变绑定，仅共享表达式数值求值，保留原候选列、顺序和正则化度量；代表结果为零或非有限时回放原表达式。未证明的关系不做此优化。性质规则由程序提供，而非从样本独立归纳奇偶定律。
3. 任务内编译：纯逐行历史表达式一次编译，跨训练折重放。各折的域有效性检查、标准化、候选评分、标签和拟合仍独立。历史基准与扩展路径共享不变的 law-program 锚点、原始变量求解、候选评分和已生成的基础字典；只对增量关系评分，保持候选顺序与重复覆盖规则。近并列时回退原路径。历史矩阵编译设置32 MiB估计预算，折状态缓存设置独立64 MiB估计阈值，非整个进程内存上限；超过则回退。仅在准确类型 AccuracyLawSpace 上启用共享，其他子类回退原方案。

## 实验

单线程CPU，三轮随机交错计时取中位数；时间包含目标任务学习和测试预测，不含历史关系发现的共同成本。源公式由原 symbolic 求解器从独立源观测中发现，入库时独立评估；目标数据完全独立。受控任务共享已设计的结构族，不能视为自然数据上的普遍泛化。`reference=True` 是保留的 SECA.14 路径，`legacy_budget=True` 用新内核保持旧预算；默认轨道预算可纳入原本被跳过的模板。

| 面板 | 数量 | 旧耗时(s) | 新耗时(s) | 旧NRMSE | 新NRMSE |
|---|---:|---:|---:|---:|---:|
| 常规抽象 | 15 | 1.285939 | .794004 | .07983554 | .07983554 |
| 有符号交换性质 | 6 | 1.781879 | 1.352725 | .03806322 | .03806322 |
| 16/24/32维，同候选1024预算 | 9 | 2.215289 | 1.217455 | .05297591 | .05297591 |
| 16/24/32维，固定600预算（加入有符号回放前的同机制记录） | 9 | 1.225269 | 1.155840 | .29849046 | .05297591 |
| 自然任务（初版优化记录） | 14 | .998199 | 1.012582 | .80574186 | .80574186 |

常规15组及有符号6组、1024预算9组全部提速，配对配置及预测完全一致，折损失最大差为0。三个面板共30个不同目标任务（600和1024预算使用相同9个宽任务，不重复统计）。有符号面板识别888个潜在数值重放别名；这是候选别名计数，不是实际跳过的独立操作次数（零或非有限回退，未单独计量）。有符号面板加速包含所有共享机制，未作单独耗时消融，不能归因于有符号性质单项。

1024预算中16/24/32维累计耗时加速1.71/1.77/1.90倍。固定600预算的32维场景，旧版因1024次枚举超过预算跳过模板，新版仅需528个轨道代表，三组NRMSE .793330 -> .056786，降92.84%；耗时每组均增加，因为从不搜索变成搜索。其他维度精度相同。600预算全9组总耗时仍略降。常规15组初始源学习成本约1.432秒（3次独立源准备，不重复计数），计入共同成本累计2.718秒 vs 2.226秒（约1.22倍）。自然任务没有产生可准入模板，精度持平、耗时约持平。暂不改变源模板发现条件，不宣称自然抽象效果增强。

## 使用与复现

```python
from crs_v05.abstractcompile import port_properties, port_symmetries
# template is an existing abstraction.template; arity is abstraction.arity
# port_properties(template, arity) returns (permutation, output_sign) pairs
# library.propose(space, X, y, V, v).binding_stats exposes orbit counts
# library.propose(space, X, y, V, v, reference=True) replays old path
```

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -q
python -m crs_next.orbitbench results/seca15_controlled.json controlled 31501 31502 31503
python -m crs_next.orbitbench results/seca15_signed.json signed 31531 31532 31533
python -m crs_next.orbitbench results/seca15_wide.json wide 31511 31512 31513
python -m crs_next.orbitbench results/seca15_wide_full.json wide_full 31511 31512 31513
python -m crs_next.orbitbench results/seca15_natural.json natural 31521 31522
```

189项自动化测试全部通过（新增7项），覆盖轨道、符号性质、预算、无效/有符号零回退、共享评分覆盖、标签隔离和完整基线重放。未进行GPU、全Feynman或外部竞品复测。自主实现使用成熟群作用、奇偶性和线性代数思想，尚未完成学术原创性查新。
