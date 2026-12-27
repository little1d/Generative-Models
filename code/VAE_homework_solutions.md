# VAE 课后作业解答 · 重参数化

[返回 VAE Notebook 第 10 节的练习](Variational_Autoencoders.ipynb)

## 第 1 题　逐维采样

$\odot$ 表示逐元素相乘。先算相对均值的偏移量，再把各自的均值加回去。

$$
\begin{aligned}
\sigma\odot\epsilon
&=(2\times(-1),\ 0.5\times2,\ 1\times0.5)\\
&=(-2,1,0.5),\\
z&=(1,-2,3)+(-2,1,0.5)\\
&=\boxed{(-1,-1,3.5)}.
\end{aligned}
$$

**用方向查符号。** 标准差为正，所以偏移量的符号由噪声决定。第一维在均值左侧，后两维在各自均值右侧。第二维的 $-1$ 虽然是负数，但它在 $-2$ 右边。第三维从 $3$ 出发再向右走 $0.5$，结果一定大于 $3$。

## 第 2 题　从对数方差还原标准差

给定 $\ell=\log\sigma^2=\ln16$，先还原方差，再开平方。

$$
\sigma^2=e^\ell=16,\qquad
\sigma=e^{\ell/2}=\sqrt{16}=\boxed{4}.
$$

用标准差缩放噪声，得到

$$
z=2+4(-0.5)=\boxed{0}.
$$

**反向检查。** 这个样本比均值小 2，正好相差半个标准差。代回标准化公式得到 $(0-2)/4=-0.5$。

## 第 3 题　从解码器传回梯度

固定这次的噪声 $\epsilon=-2$，采样公式变成 $z=\mu-2\sigma$。因此 $\partial z/\partial\mu=1$，$\partial z/\partial\sigma=-2$。乘以上游梯度 $g=\partial R/\partial z=3$。

$$
\begin{aligned}
\frac{\partial R}{\partial\mu}&=3\times 1=\boxed{3},\\
\frac{\partial R}{\partial\sigma}&=3\times(-2)=\boxed{-6}.
\end{aligned}
$$

沿负梯度方向更新，**均值减小，标准差增大**。均值减小使样本整体左移。噪声为负，增大标准差会使样本离均值更远，继续左移。

还可以把这个判断定量化。假设对这两个量直接做一步梯度下降，学习率为 $\eta>0$。

$$
\Delta\mu=-3\eta,\qquad \Delta\sigma=6\eta,
$$

$$
\Delta z=\Delta\mu-2\Delta\sigma=-3\eta-12\eta=-15\eta<0.
$$

上游梯度为正，局部减小 $z$ 有利于降低重构损失，和两个调整的合成效果一致。这里固定了同一次噪声，只分析重构项。实际网络还会通过对数方差、先验 KL 和共享参数传递梯度。
