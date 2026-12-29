# CRS SECA.59 | 有界误差下的自适应公式族识别

给定全程异常次数上限 k，先在 d 个分离位置各测 k+1 次。若仍有多个族可行，就补测某个可行解释能在单个位置删掉最多记录的地方。最多补测 k 次。适用条件、最优性与计算说明见 THEOREM59.md。兼容入口见 API58.md。

## 复核

解压后进入源码目录，使用 Python 3.12 标准库运行。

    python -S poly_proof.py
    python -S test59.py
    python -S test_bands59.py
    python -S exhaustive59.py
    python -S test_thermo59.py

分别检查连续域下界、离散系数、连续系数带、有限读数穷举、铂电阻标定。最后一项还检查三点分离和连续设定域的公共读数。测试使用数学模型生成数据。

## 多项式

    from bands59 import solve, DEFAULT
    from verify59 import replay
    record = solve(2, 1, lambda x: 2*x*x-1)
    print(record)

调用 solve(n,k,read,spec)。n 为 2 至 8，精确输入 x 在 [-1,1] 内。read(x) 返回整数、精确数字字符串或 Fraction。正常值与固定函数 a T_n(x)+p(x) 相差至多 0.49，p 次数小于 n。T_n 为第一类切比雪夫多项式。spec 为非空字典，键为族名字符串，值为 a 的闭区间端点对，无穷端填 None。使用有理数或十进制字符串。默认取 0、≥1、≤−1 三族。间距不足时拒绝运行。输出 intervals 是该族可行系数区间的并。调用 replay(n,k,spec,trusted_trace,record) 独立检查，轨迹逐行保存 [节点序号,约分后的有理数字符串]，节点按横坐标升序从 0 编号。

## 铂电阻

    python -S thermo59.py 2 120 120 NA 120 300

首参数是 k，其余为同一未知温度的 2k+1 个查询值。按提示输入标定读数。也可用 thermo59.run(sensor,query,k)，sensor 接收 0、100 或 200，返回示值字符串。示值在 0 至 400 Ω 内，步长 0.01 Ω，缺失填 NA 并计一次异常。标定全程和查询批次各自最多 k 条异常。温度设定误差 ≤0.08 °C，正常电阻误差 ≤0.08 Ω 加示值的 0.015%。参数固定，PT385、PT392 增益在 [95,105]，仿射斜率在 [0.3,0.5]，截距在 [85,115]。曲线定义见 audit.curve。

查询取中位数。正常示值集合是区间，严格多数正常使中位数落在该区间内。按全部可行标定参数向外取整，microdegrees 用微摄氏度表示。若反算需要超出 [-40,210] °C，就返回空值，不交付温度区间。查询不参与选点。调用 replay_thermo59.verify(k,trusted_history,trusted_query,record) 核对，标定轨迹逐行保存 [设定温度整数,示值字符串]。

两种核验都要求调用方独立保存真实观测和设定点，固定模型与异常预算。把证书自身的轨迹当作可信输入只能检查内部一致性。超预算异常、参数漂移、设定点错标或候选库漏掉真实模型都可能导致错误识别。高预算时区间并和核验计算量可显著增长。
