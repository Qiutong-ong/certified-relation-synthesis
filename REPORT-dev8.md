# CRS 0.6-dev8：任务商空间证书与代码打磨

2026-12-15 | 基准：CRS-0.6-dev7.zip | 自研代码，Apache-2.0

## 1. 摘要

本轮保持既有 CRS 的关系学习、残差传播和证书回退结构，重点把证书的对象从整个中间数值向最终任务所需的信息推进。提出任务商空间残差义务（Task-Quotient Residual Obligation，TQRO）作为 ROC 的扩展设计；将公共分量的无损消除、低维关系复用和逐级精度计算接入同一个精确决策内核。另对旧版关系库、预测计划、统计审查和原生执行接口修补。

最终 81/81 项测试通过（原有 73 + 新增 8）；80 个 Python 文件均通过 AST 解析和字节码编译（共 9,413 行，包含本轮新增测试/实验脚本）；Python wheel 成功构建。96 个大规模合成查询的 dev8、无商空间消元消融、dev8 完整参考均与原版精确参考一致。独立 Fraction 小规模对抗检验另行执行。输出层权重存储从 125 MiB 降到 62.5 MiB；这是权重矩阵的大小，不是全进程峰值内存。正常结构化输入对 FP32 BLAS 约 8.63–9.81 倍；公共分量＋中噪声输入相对 dev7 约 13.54 倍。无结构输入仍慢于直接 FP32 BLAS。

## 2. 代码审查与修复

源文件清单：`results/dev8_source_inventory.csv`（80 个文件）。审查范围覆盖符号合成/关系库、时序与动态模型、统计风险、证书、C++ 编译执行、数据与实验脚本。全库执行静态语法检查和全部单元测试；重点人工审阅核心实现及接口。没有逐行形式化验证全部 9,413 行，也没有重跑所有历史外部数据实验。以下为实际落地修改。

| 文件 | dev7 问题 | dev8 修订 |
|---|---|---|
| `crs_next/certified_argmax.py` | 全量 FP64 权重存储；不区分任务无关的公共权重；精确 Fraction 兜底开销大 | 精确商空间消元；FP32 存储；分块 FP64 预计算；FP32→FP64→整数精确比较；零输入快捷处理；候选密集时全量扫描；快照封闭、凭证重放 |
| `crs_next/certified_wide.py` | 数组只读但属性仍可重绑定；凭证无法直接重放核对 | SealedSnapshot；与模型/输入/输出哈希及预算绑定的完整参考重放 |
| `crs_next/wide.py` | 编译计划只绑定 net 对象，net/links 可变导致缓存权重或连接陈旧 | 拟合后的 net/links 使用 bytes-backed 不可写数组；计划绑定两者对象身份，替换后必须重编译 |
| `crs_next/risk.py` | 数值统计函数返回 NaN 时 LadderGate 的 `upper > limit` 判断可能绕过失败；组 ID 类型约束不足 | 非有限或超区间上界按 1 处理；KS p 值非有限则拒绝；阈值组 ID 必须整数 |
| `crs_next/nativepath.py` | 原生输入缺少部分有限性、尺度与边界验证 | 校验原生缓冲区形状、有限性、尺度正值、边界顺序、噪声 |
| `crs_next/nativefront.py` | 原生入口缺少全部数值有限性检查 | 输入及输出有限性检查，失败时抛错 |
| `crs_v05/synth.py` | zip 默默截断错配节点与权重；整数 bias 可导致整数数组加浮点时失败 | strict zip；浮点累加；二维输入校验 |
| `crs_v05/bank.py` | 预测未检测被修改关系图中的循环，依赖失效只按当前字典顺序传播，重复读取根 | 循环拒绝、传递失效闭包、根缓存；名称及数据切分校验 |
| `pyproject.toml` | 版本 | 0.6.0.dev8 |
| `test_polish.py` / `polishbench.py` | 缺少商空间、精度级联和证书篡改回归与消融 | 新增独立参考、精度极端值、同模型对照、编译计划/统计失败回归 |

风险语义：ROC `Obligation` 仍为受信证书生产者的类型化声明接口；其 `compose`/`transport` 需要外部证明，不能把字符串当成机器核验的证明。SealedSnapshot 防普通误操作，不提供恶意 Python 代码隔离、数字签名或密码学可信执行。`verify_receipt` 为完整参考重放，不是更快的独立形式化证明检查器。统计门控、经验关系、轨迹/时序预测的外部真实性不由计算误差证书保证。Continuous/Grid 的浮点重组和经验预测保持原语义，未升级成精确证书。历史实验数据未在本轮重新下载。

## 3. 理论：任务商空间残差义务（TQRO）

ROC 以 r=F-R 产生残差义务。TQRO 让义务由任务语义 T 决定。设原始中间输出 F(x)∈Y、替代关系 R(x)∈Y，任务 T:Y→Z。设 N 为 Y 的线性子空间，对所有 y∈Y,n∈N，有 T(y+n)=T(y)。若 F(x)=R(x)+n(x)+e(x)，并有可验证的 e(x)∈E(x)，则

T(F(x))∈{T(R(x)+e):e∈E(x)}。

证明：从任务不变性去掉 n(x)，再利用 e(x)∈E(x)。若右侧集合为单点，任务决策精确；若其到返回值的最大任务距离≤τ，则返回值满足误差预算。组合时必须传播每个残差集合及其相关性；独立无关的误差上界可保守求和。若使用新不变空间或关系，须重新证明不变性与残差包含。统计证据仅能在明示的概率前提下给出包含事件；经验凭证不升级为确定性包含。

对于范数空间，可以定义任务商空间残差大小 inf_{n∈N}||r-n||。当 N=span{1}，L∞ 商范数等于 (max_i r_i−min_i r_i)/2：最优平移为最大/最小残差的中点，最大偏离最小。于是若候选 j 的代理分数严格大于其他候选，且代理最小胜差 > 2 倍商范数界，argmax 精确。这一充分条件只是理论说明，当前实现使用更细的逐行上下界，而非直接估算真实残差的最大最小值。

### 3.1 精确决策商空间编译

矩阵 W∈R^{n×d}，任务为 argmax_i w_i·x，采用固定最小索引打破并列。对于任意公共向量 c，定义 W'=W−1c^T，则 W'x=Wx−(c·x)1，因此二者排序和并列完全一致。c 可在编译时自由选择，且不需计算 c·x。每一坐标以行最值中点作为候选，最小化该坐标最大绝对偏差；代码还要求总坐标 L1 包络缩小。由于目标是输入 FP32 数的实数内积，任何有限精度舍入都必须检查：用 binary64 TwoSum 的误差项确认减法实数精确，再检查回写 FP32 可精确表示；失败的整列取 c=0，保留原权重。这样不变式以实数等式成立，不依赖近似中心化或分布假设。

随后以历史查询学得低维关系 x=a+Bq+e，将 W'x 拆为 W'a+(W'B)q+W'e。对每行余项使用 ||w'_i||_1||e||∞，并附加浮点误差裕量。消除公共量可缩小行范数与误差界，且不改变决策。任何候选只能在其上界严格小于已验证的胜者下界时被淘汰；等号保留，以保证并列语义。候选密度超过 40% 时执行连续全量扫描，这是成本启发式，仅增加计算，不影响安全性。

### 3.2 精度级联

FP32 权重常驻；锚点、投影及保守行 L1 范数按行块用 FP64 编译。粗算使用 FP32，仅在行范数乘输入最大幅值低于 FP32 最大值四分之一时启动；保守误差为 4(d+2) eps32·||w'||_1||x||∞ + 4(d+2) tiny32，并将上界向外舍入。对于 d≤100000，这个系数覆盖标准有限点积累积误差（含渐进下溢的绝对裕量）。FP32 无法区分的候选进入 FP64；再不明确的候选使用精确整数比较。FP64 采用原版保守系数 32(d+32)eps64 和外向舍入。对于有限 binary32，数值恰为整数 I·2^-149，因此点积是整数和 S·2^-298，比较 S 即可；并列选择最小索引。与 Fraction 逐项构造相比，使用相同分母的整数避免反复约分。

假设：IEEE-754 binary32/binary64、round-to-nearest、gradual underflow、无 unsafe-math/DAZ/FTZ，遵循标准 dot-product 累积模型。所有输入按 API 的 FP32 表示解释；不等同任意框架 FP16/BF16/GPU 或原始 FP64 logits 的逐位结果。本轮没有对 BLAS 后端进行形式化验证，也未实现 top-k 全序、softmax 概率或带 bias 的通用 API。对 argmax 的公共偏移无损，其他任务需各自证明不变性。

## 4. 查新结论（公开索引摘要/论文页面，非穷尽专利检索）

- Teflioudi & Gemulla, *Exact and Approximate Maximum Inner Product Search with LEMP*, ACM TODS 2017, DOI 10.1145/2996452: https://madoc.bib.uni-mannheim.de/42428/ 。范数、坐标与逐步上界筛选已成熟。
- Li, Chan, Yiu & Mamoulis, *FEXIPRO: Fast and Exact Inner Product Retrieval in Recommender Systems*, SIGMOD 2017, DOI 10.1145/3035918.3064009: https://hub.hku.hk/handle/10722/245443 。最接近的算法之一，已有 SVD、整数上界和无损变换的精确内积检索框架。下一轮必须做同数据、同正确性语义的对照。
- *To Index or Not to Index: Optimizing Exact Maximum Inner Product Search*, ICDE 2019: https://ieeexplore.ieee.org/document/8731356/ 。MAX-IMUS 强调精确索引与硬件友好扫描之间的选择。
- Tiwari et al., *Faster Maximum Inner Product Search in High Dimensions*, ICML 2024: https://proceedings.mlr.press/v235/tiwari24a.html 。高维 MIPS 为持续研究主题，不能把新内核的 BLAS 加速直接等同于领域领先。
- Dantas et al., *Expanding Boundaries of Gap Safe Screening*, JMLR 2021: https://www.jmlr.org/papers/volume22/21-0179/21-0179.pdf 。安全区域和筛选界思想已有系统理论；这里只核对索引摘要，未逐页全文审阅。
- Solovyev et al., *Rigorous Estimation of Floating-Point Round-off Errors with Symbolic Taylor Expansions*, FM 2015: https://soarlab.org/publications/2015_fm_sjrg/ 。FPTaylor 提供有形式化证明的舍入误差分析，CRS 目前是受信证明规则实现，不等同此级别形式验证。
- Daisy, *Framework for Analysis and Optimization of Numerical Programs*, 2018: https://link.springer.com/chapter/10.1007/978-3-319-89960-2_15 。误差有界的近似程序优化并非新领域。
- Ogita, Rump & Oishi, *Accurate Sum and Dot Product*, SIAM J. Sci. Comput., 2005: https://epubs.siam.org/doi/10.1137/030601818 。高精度与补偿计算已有扎实基础；精确整数累加亦有 Kulisch 路线。https://bebop.cs.berkeley.edu/reproblas/ 为可复现 BLAS 对照。
- *Accelerating LLM Inference via Vector Index Based Output Embeddings*, arXiv:2608.27460（预印本）: https://arxiv.org/abs/2608.27460 。利用 HNSW 替换词表全量投影，是商业场景相关的近似索引路线；本轮未实跑。

原创性判断：ROC 基础命题、商空间不变性、内积界、逐级精度和精确整数累加分别存在成熟数学基础。CRS 本轮自主提出的是**任务不变分量消元作为证书关系的编译步骤，并与历史查询子空间残差迁移、精确退化路径和受类型约束的执行权限组合**。目前未确认完全相同的整体机制，也未进行足够深的全文/专利查重，因此不能声明理论或算法世界首创。优先检验这一组合是否在跨任务、跨查询及实际模型中带来可归因收益，而非仅更换名称。

## 5. 本轮实测

CPU 单线程 OPENBLAS_NUM_THREADS=1、OMP_NUM_THREADS=1，NumPy 2.3.5。32000×512 权重，rank 8，从160条历史合成查询学得子空间，独立生成测试系数和噪声。每种条件16次查询，计时5轮轮换方法顺序，报告每轮平均每查询耗时的中位数。旧版完整精确参考直接从原 dev7 ZIP 载入；另以 Fraction 为小规模独立实数参考。新算法不调用外部搜索库。普通 FP32 BLAS 不是同等严格实数 argmax 证书，虽然本实验96/96一致。完整精确 dev8 是同语义消融基线。

| 权重公共偏移 | 输入 | dev7 ms | dev8 ms | dev8完整 ms | 普通FP32 ms | dev8保留行数 |
|---:|---|---:|---:|---:|---:|---:|
|0|子空间|0.451|0.428|5.718|4.197|1|
|0|中噪声|0.627|0.503|5.922|4.335|301.375|
|0|无结构|8.199|6.772|5.719|4.530|32000|
|1000|子空间|0.394|0.452|5.847|4.454|1|
|1000|中噪声|7.984|0.590|6.025|4.214|330.8125|
|1000|无结构|7.835|6.034|5.624|4.243|32000|

完整CSV：`results/polish_dev8.csv`，包括关闭商空间机制的消融、构建时间、匹配数、权重大小及消元列数。普通随机零均值权重未找到可精确消元且收益为正的列，因此贡献主要来自精度级联和权重存储；公共偏移1000的512列均能安全消元。公共偏移＋中噪声时，关闭商空间的候选数为32000，开启后为330.8125，削减98.97%。相对于 dev7 的13.54×加速是该合成结构的机制检验，不能外推到现实词表。公共偏移＋无噪声条件中，dev8 反而比 dev7 稍慢，保留该负结果。无结构条件下 dev8仍慢于普通BLAS约1.42–1.49倍。构建开销为0.411–0.451秒，旧版0.218–0.517秒，关闭商空间构建开销更低；需要任务复用摊销。

独立兜底微基准：512×128，重复严重相消权重 `[1e20, 小整数, -1e20, 2]`，关闭商空间以隔离整数兜底，三次计时中位数。dev7 Fraction 94.921 ms，dev8整数21.092 ms（4.50×），512个候选进入精确兜底，最小获胜索引均为2。该结果是专项合成压力测试。构造和复现见 `polishbench.py` 中 cancellation 函数。

## 6. 复现与使用

```
python -m pip install .
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -q
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m crs_next.polishbench /path/to/CRS-0.6-dev7.zip
```

`CertifiedArgmax.from_queries(W, train, rank=8, quotient=True)`；默认开启经精确检查的公共量消元；`quotient=False` 可关闭用于消融或快速构建。`predict(x)` 返回 `(winner, receipt)`；`verify_receipt(x,winner,receipt)` 用全参考检查输入、模型、获胜索引、声明。旧版 API 基本兼容，`w` 的 dtype 现在为 FP32 且可能是商空间权重；`rational_rows` 字段名保留以兼容历史记录，实际使用整数精确比较。`CertifiedWide.verify_receipt(history,origins,output,receipt,horizon,tolerance=...)` 可核对输出及误差预算。

## 7. 研发优先级

1. 继续打磨证书，不增加不相关模块。建立可独立检查的证明对象，替换由受信生产者声明的部分义务；用严格浮点规范和更多对抗输入核验，并对 C++/BLAS 环境建契约。
2. 真实模型权重和隐藏状态下测试：统计公共方向可消除程度、残差分布、实际时延、内存、构建回收期。按同语义对照 FEXIPRO/LEMP/MAX-IMUS 和完整精确参考。检验真实 logits 的量化和采样契约；不能把精确实数 top1 等同于所有解码算法。
3. 证书驱动的任务级关系学习：直接以可安全消除的计算量、证书检查成本和复用收益作为训练/保留目标，而非只学重构误差。TQRO 扩展给出了任务不变性的统一入口，未来需验证组合层级是否能形成新的理论贡献。

目前交付为研究开发版，不是独立安全认证或生产级发布。未进行 GPU 验证、真实数据重跑、第三方代码审计、完整形式化证明、完整外部算法性能复现或专利检索。
