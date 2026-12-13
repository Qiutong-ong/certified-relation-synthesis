# CRS v0.5 使用与实验说明

本版有两个并存的接口。原有 `crs_v03/` 处理有界误差和递归关系，v0.5 的 `crs_v05/` 处理数值表格，两者的通过标准不能互换。表格结果仅表示样本外数值误差达到指定阈值，不能据此认定表达式恒等或对未来数据作保。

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

## 新搜索如何处理结构偏差

原来的双因子路径利用对数幅值关系，遇到含零、带噪或以加法为主的目标时，精确匹配很容易失效。稳定分支独立构造正负值均可用的中心化坐标、绝对偏差、平滑过渡和变量交互。较大样本另尝试条件变化项，使一个输入的局部斜率随另一个输入的取值变化。

对已选项剔除后的候选向量 a 和目标残差 r，把训练行分为三组。对每组 g，在其余两组估计斜率 w，再计算在 g 中可减少的平方误差

```
G_g = 2 w <a_g, r_g> - w² <a_g, a_g>
score = sum(G_g) + min(0, min(G_g))
```

若某个方向只在部分行有效，最差一组的损失会额外降低其评分。每次接受得分最高的正增益项，剔除该方向后再搜索。在至多 2,048 行上筛方向，在全训练集上重新估计表达式系数，用独立验证集选长度。三组共享训练侧预处理和已选方向，这个分数是启发式筛选量，不能当作无偏交叉验证成绩。搜索和筛选逻辑由本项目实现，使用标准线性代数与数学运算。未作学术首创性主张。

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
python -m crs_v05.report D
```

## 比较边界

- PMLB 第一卷 51 表，第二卷 33 表，第三卷 15 表，共 99 表。未覆盖其他论文中的全部 100 个方程。它们在此前开发中使用过，属于回归测试。每表固定种子 2103，无放回取训练 128、验证 64、测试 1,024 行。噪声条件对训练和验证标签叠加标准差等于训练标签标准差 5% 的高斯噪声，测试对照干净标签。每题使用同一固定随机序列，不能估计噪声种子间波动。
- PySR 2.7.3，SymbolicRegression.jl 2.7.2。第一卷复用之前两个固定种子 171、172 的实际输出。每次最多 100 轮、50 万次评估、最大复杂度 32。验证 NRMSE 仍高于 0.0001 的题另用种子 709 搜索，最多 300 轮、100 万次评估、最大复杂度 48，24 个种群、每群 42 个，加入通用初始表达式。全程由验证误差择优，未按测试集选式。评估次数和迭代次数是两个不同的上限。
- 追加运行使用加减乘除、幂、平方、平方根、对数、指数、正余弦。未提供单位表或逐题提示，两方均只获得数值列，没有名称和正确方程。没有复现其他论文的采样、算子、量纲先验或恢复判定。本实验不能估计 PySR 的最高能力。计时含并行负载、预热与历史环境差异，不作为胜负指标。1e50 是非有限预测的失败标记。
- UCI 以电厂相同输入、混凝土相同配比、翼型同工况不同频率、建筑相同几何参数分组，按组数约 60/20/20 拆分。前 3 个种子 71–73 用于检查稳定路径，之后加入条件项并追加 74–76，不能将六次划分都称为盲测。PySR 仅跑 71，使用追加配置，训练超过 512 行时启用 128 行小批量。ExtraTrees 使用 200 棵树、固定种子 531，仅拟合训练集。建筑供热目标为模拟数据。
- 单独的时间迁移测试使用燃气轮机前九个输入分别预测 CO 和 NOx，不使用另一种排放量作为特征。2011–2013 年训练、2014 年验证、2015 年测试。红、白葡萄酒质量分开建模，相同输入归为一组。两组任务均以稳定模式和 ExtraTrees 对照。负 R² 表示误差超过以测试均值作常数预测的误差。
- 结果见 [RESULTS.md](RESULTS.md)。分组及时间迁移任务不保证获胜。请先验证数据分布与定义域，再决定是否复用关系。

## 对结果的解释

第一卷按 R² > 0.999 计，增加搜索预算与通用初始式后，PySR 从 33/51 提高到 41/51，CRS 为 44/51。两方分别单独通过 4 和 7 题，这个差距不足以说明 CRS 在该指标上稳定领先。按严格误差口径，CRS 通过 41/51，扩展 PySR 通过 29/51。不能将其中一个口径与其他工作的另一种成功定义比较。

含噪情况下，严格达标率降到零。真实电厂、混凝土和翼型分组测试上，CRS 的六次平均 R² 低于 ExtraTrees。时间迁移中的 NOx 预测出现负 R²，说明真实工况变化仍然是主要限制。公式可读性不能抵消预测失败。
