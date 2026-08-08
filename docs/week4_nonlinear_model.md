# Week 4：为什么这里需要 EKF

## 非线性来源

本周令有效传热能力随两侧平均温度平滑变化：

\[
UA_{eff}=UA_0\left[1+\alpha\tanh\left(\frac{(T_h+T_c)/2-T_{ref}}{T_s}\right)\right]
\]

这用一个有界、可微的有效参数近似温度对物性和对流换热的综合影响。它不是特定设备的经验关联式；若用于真实设备，需以实验或文献关联式校准。

## KF 与 EKF

线性 KF 使用一个固定的状态转移矩阵 `F`。非线性 EKF 则在每个时间步、当前状态估计点计算：

\[
F_k\approx I+\Delta t\left.\frac{\partial f}{\partial x}\right|_{\hat x_k}
\]

因此，`F_k` 会随温度变化。`jacobian()` 的解析表达式已通过中心有限差分测试验证。
