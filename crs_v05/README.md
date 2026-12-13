# CRS v0.5 使用与实验说明

从数值样本生成可执行公式，按工况选择局部关系，并在新观测出现后校准持续偏移。表格模式用独立测试集验证预测效果。有界观测下的递归乘积使用 [v0.3 认证接口](../crs_v03/README_v03.md)。

[完整成绩与竞品对照](RESULTS.md) · [测试记录](records) · [更新前的 v0.5](https://github.com/Qiutong-ong/certified-relation-synthesis/tree/92e588c7c2038227a489ab65a07291bf0613c69d)

## 本次改进

- **含噪关系恢复**。按观测幅度给对数残差加权，降低近零目标的影响。候选要通过原尺度误差检查，并在重组训练列后保持有限、稳定的响应。5% 标签噪声下，R² > 0.999 的表从 64/99 增至 81/99。
- **多工况组合**。以分位点或相邻离散取值的中点构造平滑过渡。先拟合单变量效应，再比较两个训练子集上交互项对残差的解释方向。筛选最多 384 个交互项，按验证误差选择正则强度和项数。
- **重复设置**。在低基数输入中检查成对工况覆盖。组合单元至少出现三次且验证集所用水平在训练中出现过时，加入重复设计候选。验证误差低于训练标准差的 0.6 倍、同时不超过原候选两倍时优先采用该路径。
- **跨期校准**。把近期带标签样本按时间分六段，用其余五段的均值偏差校正当前段。至少五段获益且平均收益达到残差均方的 2% 时才调整截距。保留原模型，返回新副本。

## 表格入口

从仓库根目录运行，求解器仅依赖 NumPy。输入为有限实数。训练集至少 8 行，验证集至少 3 行。最终测试集必须另留。

```python
import numpy as np
from crs_v05 import solve

rng = np.random.default_rng(103)
x = rng.normal(size=(800, 18))
y = abs(x[:, 0]) + x[:, 3] * x[:, 4] - x[:, 7]
y[:600] += rng.normal(0, 0.05, 600)
model = solve(x[:450], y[:450], x[450:600], y[450:600], mode="stable")
print(model.expression)
print(np.mean((model.predict(x[600:]) - y[600:]) ** 2))
```

- `stable` 最多 32 列，适用于实测数据、负值和分段变化。训练不足 24 行时仅尝试单列仿射拟合。
- `symbolic` 最多 16 列，尝试互补子树、幂积消元、双因子匹配、内部系数恢复和组合搜索。不同搜索子程序有更窄的维数或定义域限制。
- `auto` 为默认值。至多 16 列且训练不超过 512 行时先做结构搜索。若未达到极低验证误差，再引入稳定分支候选。更宽或更多行的数据直接使用稳定分支。列编号从 x0 开始，乘方显示为 ^。

CSV 示例为 `python -m crs_v05.cli data.csv --inputs a b c --target y --mode stable --tol 0.1 --save rules.json`。输入按原顺序划分 60%、20%、20%，阈值为测试 RMSE 除以测试目标总体标准差。仅达标的表达式写入 Bank；已有文件不会被覆盖。对分组或时序数据，优先用 Python 接口显式拆分。Bank 支持保存、加载、组合和按依赖失效。

## 使用近期观测校准

```python
from crs_v05 import calibrate
updated = calibrate(model, x[600:700], y[600:700])
print(updated.bias - model.bias)
print(updated.predict(x[700:705]))
```

默认至少需要 48 行近期观测。校准后模型的 validation 设为 NaN，另留未来样本评分。燃气轮机实验用 2014 年标签选式并校准，2015 年只评分。NOx 测试 R² 从 −0.491 提到 0.504，同样校准下 ExtraTrees 为 0.582。

## 稳定分支如何选择方向

稳定分支独立构造正负值均可用的中心化坐标、绝对偏差、平滑过渡和变量交互。较大样本另尝试条件变化项，使一个输入的局部斜率随另一个输入的取值变化。

对已选项剔除后的候选向量 a 和目标残差 r，把训练行分为三组。对每组 g，在其余两组估计斜率 w，再计算在 g 中可减少的平方误差

```
G_g = 2 w <a_g, r_g> - w² <a_g, a_g>
score = sum(G_g) + min(0, min(G_g))
```

若某个方向只在部分行有效，最差一组的损失会额外降低其评分。每次接受得分最高的正增益项，剔除该方向后再搜索。在至多 2,048 行上筛方向，在全训练集上重新估计表达式系数，用独立验证集选长度。三组共享训练侧预处理和已选方向，该评分只用于筛选。搜索逻辑由本项目实现，基础运算使用 NumPy。

## 复核

在仓库根目录执行。实际环境为 Python 3.12。重建 v0.3 需要其单独的依赖，临时目录会隔离新旧结果。

```bash
python -m unittest discover -s crs_v05 -t .
python -m crs_v05.report
python -m pip install -r crs_v03/requirements.txt
python -m crs_v05.compat
```

兼容检查使用原版 prepare_data.py、recursive.py、blind.py、drift.py 和 audit_v03.py。要求 4,608 条 LP 记录、442 条盲组合晋升记录均通过，recursive_joint 通过 190/288，active_union 在 20 条流上每条认证 36 个任务。历史版本 DOI 只对应 v0.3。

## 重做实验

建议独立虚拟环境，使用 Python 3.12、Julia 1.10.10、curl。输入数据来自 PMLB 和 UCI，清单及 SHA256 见 inputs.json，原始出处见 [数据说明](../DATA_PROVENANCE.md)。在没有历史输出的新目录 D 中运行。首轮 PySR 重新运行开销较大，也可以把 records/base.jsonl 复制为 D/results/PySR.jsonl 跳过 initial。

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=1 PYTHON_JULIACALL_THREADS=1
python -m pip install -r crs_v05/requirements-bench.txt
python -m crs_v05.download D
mkdir -p D/results
python -m crs_v05.initial D
cp D/results/PySR.jsonl D/base.jsonl
python -m crs_v05.retry D D/extra.jsonl
for method in auto trees; do
  python -m crs_v05.evaluate "$method" physics D/samples D/"$method".phys
done
for method in stable trees; do
  python -m crs_v05.evaluate "$method" industrial D/uci D/"$method".uci
  python -m crs_v05.evaluate "$method" transfer D/uci D/"$method".transfer
done
python -m crs_v05.evaluate PySR industrial D/uci D/pysr.uci
for method in stable trees; do
  python -m crs_v05.followup D/uci "$method" D/follow."$method"
done
cp crs_v05/records/follow.previous D/
python -m crs_v05.report D
```

## 实验设置

**公开方程**　PMLB 第一至三卷分别有 51、33、15 张表，用于开发与回归测试。每表按种子 2103 无放回取训练 128 行、验证 64 行、测试 1,024 行。噪声试验以种子 530 对训练与验证标签加入标准差为训练目标标准差 5% 的高斯噪声，测试使用干净目标。NRMSE 等于测试 RMSE 除以测试目标总体标准差。严格达标要求 NRMSE ≤ 0.0001。

**符号回归对照**　复用第一卷的 PySR 2.7.3 与 SymbolicRegression.jl 2.7.2 实测记录。种子 171 和 172 各运行最多 100 轮、50 万次评估，最大复杂度 32。验证 NRMSE 高于 0.0001 的 26 题增加种子 709，最多 300 轮、100 万次评估、最大复杂度 48，使用通用初始式和扩展算子。按验证误差选式，双方仅获得数值列。R² > 0.999 口径的差距较小，配对检验见成绩表。1e50 标记非有限预测。

**工业及模拟数据**　电厂按相同输入、混凝土按配比、翼型按工况、建筑模拟按几何参数分组，组数约按 60/20/20 拆分。71–76 用于开发，151–156 用于追加检查。PySR 复用 71 的扩展配置结果，超过 512 行时使用 128 行小批量。ExtraTrees 使用 200 棵树和种子 531。稳定分支在两组六次划分的四项平均 R² 上均较原版提升。建筑供热对留出几何组合依然敏感，追加组均值为负。

**迁移测试**　燃气轮机前九列分别预测 CO 和 NOx，2011–2013 年训练，2014 年验证，2015 年测试。葡萄酒质量按相同输入分组。自行车按天顺序预测总需求，排除构成总量的两个计数。家电用过去的环境和时钟信息预测下一时间段的用电量。游艇按船型分组留出，验证跨船型阻力预测。负 R² 表示误差高于使用测试均值的常数参照。新增的三项任务中，游艇 R² 达 0.997，两个时间序列仍为负。

历史对照 follow.previous 使用同一 followup.py 的样本划分，调用更新前提交 92e588c 的 stable 求解器。运行时间受并发与预热影响，成绩表按精度比较。
