# Thermal Twin DA

一个面向工业换热系统的、可复现的数据同化作品集项目。项目从双容积动态换热器机理模型出发，逐步加入带噪声、缺失和漂移的传感器数据，并实现 EKF/EnKF 在线状态估计、参数反演和不确定性评估。

## 工程问题

目标是在无法直接测量全部内部状态、且传感器存在误差时，实时估计热侧/冷侧出口温度，并为传热系数 `UA` 的在线校准打基础。这对应工业数字孪生中的 **模型—传感器—可信状态** 闭环。

## Week 1：机理模型

采用两侧完全混合控制体：

$$
C_h \frac{dT_h}{dt}
= \dot{m}_h c_{p,h}\left(T_{h,\mathrm{in}}-T_h\right)-UA\left(T_h-T_c\right)
$$

$$
C_c \frac{dT_c}{dt}
= \dot{m}_c c_{p,c}\left(T_{c,\mathrm{in}}-T_c\right)+UA\left(T_h-T_c\right)
$$
其中状态为 `x=[T_h,T_c]`，输入为两侧入口温度和质量流量，`UA` 是总传热能力。该简化模型保留了能量守恒和耦合传热结构，适合作为后续状态估计与参数反演的最小工程模型。

## 快速开始

```powershell
python -m pip install -e .[dev]
python scripts/run_open_loop.py
python scripts/generate_sensor_data.py
python scripts/run_kalman_filter.py
python scripts/run_extended_kalman_filter.py
python scripts/run_augmented_ekf.py
pytest
```

输出图位于 `results/open_loop_response.png`。

## Week 2：传感器数据质量

`scripts/generate_sensor_data.py` 从同一真值轨迹生成两路温度传感器观测：

- 独立高斯测量噪声；
- 随机通信缺失（CSV 中为 `NaN`）；
- 线性校准偏置漂移。

输出 `data/simulated_sensor_data.csv` 与 `results/sensor_data_quality.png`。真值列只用于离线评估，后续在线滤波器不能使用它们。

## 当前结构

```text
src/thermal_twin_da/   # 可复用模型代码
scripts/               # 可运行实验
tests/                 # 单元测试
docs/                  # 模型推导、实验记录与技术报告
results/               # 可再生结果（不提交大文件）
```

## 路线图

- [X] Week 1: 双容积换热器机理仿真
- [ ] Week 2: 传感器噪声、缺失和偏置漂移数据生成
- [ ] Week 3: Kalman Filter 基线
- [ ] Week 4: EKF 与非线性状态估计
- [ ] Week 5–6: 参数增广与 EnKF
- [ ] Week 7–8: 鲁棒性实验、报告与发布

## 复现约定

- 所有随机实验将固定种子并通过配置文件记录。
- 不使用未公开的工业数据；后续数据全部为公开数据或可再生仿真数据。
- 每项结果都需要与“无滤波/纯机理”基线比较。
