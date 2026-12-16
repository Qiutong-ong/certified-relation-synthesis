## v0.5 evaluation

The repository contains experiment metrics and expression text. Input tables are downloaded separately by `python -m crs_v05.download DATA` using the SHA-256 list in crs_v05/inputs.json. The PMLB source is [Epistasis Lab, PMLB](https://github.com/EpistasisLab/pmlb), using AI Feynman equation samples (Udrescu and Tegmark, 2020). Include all file stems starting with feynman_I_, feynman_II_ or feynman_III_ in the pinned list.

UCI Machine Learning Repository downloads are subject to the terms and author attributions on the original dataset pages:

- [Combined Cycle Power Plant](https://archive.ics.uci.edu/dataset/294) and [Concrete Compressive Strength](https://archive.ics.uci.edu/dataset/165).
- [Airfoil Self-Noise](https://archive.ics.uci.edu/dataset/291) and [Energy Efficiency](https://archive.ics.uci.edu/dataset/242).
- [Gas Turbine CO and NOx Emission](https://archive.ics.uci.edu/dataset/551) and [Wine Quality](https://archive.ics.uci.edu/dataset/186).

PySR, SymbolicRegression.jl and scikit-learn are optional benchmark dependencies under their respective licenses.

Additional generalization checks use [UCI Bike Sharing](https://archive.ics.uci.edu/dataset/275), [Appliances Energy Prediction](https://archive.ics.uci.edu/dataset/374) and [Yacht Hydrodynamics](https://archive.ics.uci.edu/dataset/243). See the dataset pages for author credits and terms. The download manifest pins the ZIP files. The repository includes the evaluation code and numerical scores.

## New experiments

The risk experiments use UCI [Adult](https://archive.ics.uci.edu/dataset/2), [Bank Marketing](https://archive.ics.uci.edu/dataset/222), [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350) and [MAGIC Gamma Telescope](https://archive.ics.uci.edu/dataset/159). See original dataset pages for citations and terms. The dynamics experiments generate local trajectories from Gymnasium Classic Control. Only metrics and download manifests are distributed. Third-party packages retain their respective licenses.

## dev5 高维序列

数据仅按需下载，原始文件不随源码分发。归档地址与 SHA-256 在 crs_next/realdata.py。请按上游许可使用数据。

* [ASTGNN 数据镜像](https://github.com/guoshnBJTU/ASTGNN/tree/main/data) 的 PeMS04、PeMS08，来源为加州 [PeMS](https://pems.dot.ca.gov/)。每站流量、占用率、速度依次展开，保留上游零值，不另推断故障。
* [LSTNet 数据](https://github.com/laiguokun/multivariate-time-series-data) 的 traffic、electricity、solar-energy。用电序列上游见 [UCI](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014)。光伏来源涉及 [NREL 模拟数据](https://www.nrel.gov/grid/solar-power-data)，仅作补充。
* [北京多站空气质量数据](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data)，Chen 等，UCI，DOI 10.24432/C5RK5G，CC BY 4.0。按文件名顺序拼接，检查逐小时对齐，去除站名、编号、时间和风向分类字段。缺失用过去观测前填，开头缺失置零，保留评分掩码。
