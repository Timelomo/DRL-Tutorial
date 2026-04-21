# 1 数学基础

> **学习目标**：本节将系统介绍强化学习所需的三大数学工具：概率论与统计、线性代数、微积分与优化。每一个概念都会结合强化学习的具体场景进行说明，并附有完整的 Python 代码练习。读完本节后，你将具备理解后续所有 DRL 算法的数学基础。



## 一、概率论与统计

概率论是强化学习的语言基础。强化学习中的智能体（Agent）生活在一个**不确定的世界**里：它不知道执行某个动作之后会到达哪个状态，也不能确定会获得多少奖励。概率论为我们提供了一套严格的数学工具，用来描述和推理这种不确定性。

### 1.1 随机变量与概率分布

**什么是随机变量？**

**随机变量（Random Variable）** 是一个从实验结果映射到数值的函数。举个简单的例子：掷一枚骰子，实验结果是六个面之一，而随机变量 $X$ 把这些结果分别映射为数值 1、2、3、4、5、6。在强化学习中，几乎所有核心概念都是随机变量：

- 当前状态 $S_t$（智能体在时刻 $t$ 所处的状态）
- 执行的动作 $A_t$（智能体在时刻 $t$ 所选择的动作）
- 获得的即时奖励 $R_t$（执行动作后环境给出的反馈信号）
- 下一个状态 $S_{t+1}$（环境响应动作后转移到的新状态）

这些量之所以是随机变量，是因为它们的取值具有不确定性：相同的状态下执行相同的动作，环境可能给出不同的下一状态和奖励。例如，在嘈杂的机器人控制场景中，传感器读数和执行机构都存在噪声。



**离散型随机变量**

当随机变量的取值是有限个或可数无穷多个时，称为**离散型随机变量**。其概率分布由**概率质量函数（PMF, Probability Mass Function）**描述：$P(X = x_i) = p_i$，其中 $p_i \geq 0$ 且 $\sum_i p_i = 1$。例如，在 CartPole 游戏中，动作空间是离散的：$A \in \{0(\text{向左推}),\ 1(\text{向右推})\}$。策略网络会输出一个概率分布，例如 $P(A=0) = 0.3$，$P(A=1) = 0.7$，智能体根据这个分布随机选择动作。



**连续型随机变量**

当随机变量可以取某个区间内的任意实数值时，称为**连续型随机变量**。由于连续随机变量在任何一个点上的概率为零（不可数无穷多个点），我们改用**概率密度函数（PDF, Probability Density Function）**来描述其分布：$P(a \leq X \leq b) = \int_a^b p(x)\, dx$，其中 $p(x) \geq 0$ 且 $\int_{-\infty}^{+\infty} p(x)\, dx = 1$。例如，在机器人手臂控制任务中，动作是连续的关节角度 $A \in [-\pi, \pi]$。策略网络通常输出一个高斯分布的均值 $\mu$ 和标准差 $\sigma$，然后从该分布中采样出具体的动作值。



### 1.2 期望

**什么是期望？**

**期望**是随机变量在大量重复实验中的**平均值**，也叫**均值**，记作 $\mathbb{E}[X]$。直觉上，如果你重复一个随机实验无数次，结果的算术平均值就趋向于期望值。

- 对于**离散型随机变量**，期望的计算方式是用每个可能取值乘以对应的概率，再求和：$\mathbb{E}[X] = \sum_x x \cdot P(X = x)$

- 对于**连续型随机变量**，求和变为积分：$\mathbb{E}[X] = \int_{-\infty}^{+\infty} x \cdot p(x)\, dx$

**例子**：一枚骰子每个面的概率都是 $\frac{1}{6}$，因此期望点数为：$\mathbb{E}[X] = 1 \times \frac{1}{6} + 2 \times \frac{1}{6} + \cdots + 6 \times \frac{1}{6} = 3.5$, 这意味着如果你掷骰子非常多次，平均每次得到的点数为3.5。



**为什么期望在 RL 中如此重要？**

**强化学习的最终目标**就是找到一个策略 $\pi$，使得智能体从初始状态出发，能够获得的**折扣累积奖励的期望值最大**：

$J(\pi) = \mathbb{E}_{\tau \sim \pi}\left[\sum_{t=0}^{T} \gamma^t R_t\right]$

其中：
- $\tau = (S_0, A_0, R_0, S_1, A_1, R_1, \ldots)$ 表示智能体与环境交互产生的一条**轨迹（trajectory）**
- $\gamma \in [0, 1)$ 是**折扣因子**，它让近期奖励的权重高于远期奖励
- $\mathbb{E}_{\tau \sim \pi}[\cdot]$ 表示在策略 $\pi$ 下对所有可能轨迹取期望

这个目标函数完全由期望定义，因此几乎所有 RL 算法都在想方设法地估计或优化某种形式的期望。



**期望的线性性质**

期望有一个非常重要的性质：**线性性（Linearity of Expectation）**：

$\mathbb{E}[aX + bY] = a\mathbb{E}[X] + b\mathbb{E}[Y]$

这个性质即使在 $X$ 和 $Y$ 不独立的情况下也成立。后续推导策略梯度定理时，我们会频繁用到这个性质来交换求和与期望的顺序。



### 1.3 方差

**什么是方差？**

期望描述了随机变量的中心位置，而**方差**描述了随机变量围绕期望的**离散程度（波动大小）**：$\text{Var}(X) = \mathbb{E}\left[(X - \mathbb{E}[X])^2\right]$

展开后可得计算更简便的等价公式：

$$\text{Var}(X) = \mathbb{E}[X^2] - \left(\mathbb{E}[X]\right)^2$$

方差的平方根称为**标准差（Standard Deviation）**：$\sigma = \sqrt{\text{Var}(X)}$，它与原始随机变量具有相同的量纲。



**方差在 RL 中的意义**

方差在强化学习中有两层重要含义：

- **训练稳定性**。在用蒙特卡洛方法估计策略梯度时，采样得到的梯度估计量具有高方差，这会导致训练过程中参数更新忽大忽小，训练曲线剧烈抖动，收敛变慢甚至发散。这就是为什么 Actor-Critic、基线函数（Baseline）等技术被设计出来，它们的核心目的就是**在不引入偏差的前提下降低梯度估计的方差**。

- **探索策略**。在连续动作空间中，策略往往被参数化为高斯分布 $\pi(a|s) = \mathcal{N}(\mu_\theta(s), \sigma^2)$。方差 $\sigma^2$ 控制了探索的程度：方差大，动作随机性强，探索(exploration)范围广；方差小，动作接近均值，更趋向于利用（exploitation）。



### 1.4 条件概率与联合概率

**联合概率**

**联合概率 $P(A, B)$** 表示事件 $A$ 和事件 $B$ **同时发生**的概率。在强化学习中，轨迹的概率就是一个联合概率：

$$P(\tau) = P(S_0, A_0, R_0, S_1, A_1, R_1, \ldots)$$



**条件概率**

**条件概率 $P(A|B)$** 表示在事件 $B$ 已经发生的前提下，事件 $A$ 发生的概率：

$P(A|B) = \frac{P(A \cap B)}{P(B)}, \quad P(B) > 0$

理解这个公式的直觉：$P(A \cap B)$ 是两个事件都发生的概率，除以 $P(B)$ 是因为我们已知 $B$ 发生了，相当于把样本空间从全集缩小到了$B$ 发生的那部分。

**强化学习中最核心的条件概率**是**状态转移概率**：$P(S_{t+1} = s' \mid S_t = s, A_t = a)$，它描述了：在时刻 $t$，智能体处于状态 $s$ 并执行动作 $a$ 后，下一时刻转移到状态 $s'$ 的概率。这个概率完整地刻画了环境的动力学特性，也是马尔可夫决策过程（Markov Decision Process, MDP）中最重要的组成部分之一。



**链式法则**

对于多个随机变量，联合概率可以通过条件概率逐步分解：$P(A, B, C) = P(A) \cdot P(B \mid A) \cdot P(C \mid A, B)$，这个公式被称为概率的**链式法则**。在 RL 中，整条轨迹的概率可以分解为：

$$P(\tau) = P(S_0) \cdot \pi(A_0 \mid S_0) \cdot P(S_1 \mid S_0, A_0) \cdot \pi(A_1 \mid S_1) \cdot P(S_2 \mid S_1, A_1) \cdots$$

其中 $P(S_0)$ 是初始状态分布，$\pi(A_t \mid S_t)$ 是策略（在状态 $S_t$ 下选择动作 $A_t$ 的概率），$P(S_{t+1} \mid S_t, A_t)$ 是环境的状态转移概率。



**贝叶斯定理**

**贝叶斯定理**描述了如何根据新的证据（观测）来更新对某个假设的信念：$P(A \mid B) = \frac{P(B \mid A) \cdot P(A)}{P(B)}$，各项名称：

- $P(A)$：**先验概率（Prior）**，在观测到 $B$ 之前对 $A$ 的信念
- $P(B \mid A)$：**似然（Likelihood）**，假设 $A$ 成立时观测到 $B$ 的概率
- $P(A \mid B)$：**后验概率（Posterior）**，在观测到 $B$ 之后对 $A$ 的更新信念
- $P(B)$：**证据（Evidence）**，归一化常数

在**基于模型的强化学习（Model-Based RL）**中，贝叶斯定理用于根据智能体的历史经验（观测到的转移样本）来估计环境模型（即状态转移概率）。



### 1.5 常用概率分布

强化学习中反复出现几种核心概率分布，理解它们的形状和参数含义至关重要。

1. **伯努利分布（Bernoulli Distribution）**

伯努利分布描述**只有两种结果**的随机实验，例如抛硬币（正/反）：

$P(X = 1) = p, \quad P(X = 0) = 1 - p, \quad p \in [0, 1]$，其期望为 $\mathbb{E}[X] = p$，方差为 $\text{Var}(X) = p(1-p)$。

**RL 用途**：最简单的二元动作选择，例如"是否探索"的 $\varepsilon$-贪心策略。

2. **类别分布（Categorical Distribution）**

类别分布是伯努利分布的推广，描述从 $K$ 个类别中选择一个的随机实验：

$P(X = k) = p_k, \quad k \in \{1, 2, \ldots, K\}, \quad \sum_{k=1}^K p_k = 1$

**RL 用途**：离散动作空间中的策略输出。策略网络的最后一层通常使用 **Softmax** 函数将原始分数（logits）转化为类别分布的概率：$p_k = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}$，其中 $z_k$ 是网络对动作 $k$ 输出的原始分数。

3. **高斯（正态）分布（Gaussian/Normal Distribution）**

高斯分布是最重要的连续概率分布，由均值 $\mu$ 和标准差 $\sigma$ 两个参数完全确定：$p(x) = \frac{1}{\sigma\sqrt{2\pi}} \exp\left(-\frac{(x - \mu)^2}{2\sigma^2}\right)$，记作 $X \sim \mathcal{N}(\mu, \sigma^2)$。其期望为 $\mu$，方差为 $\sigma^2$。高斯分布的形状是钟形曲线：以 $\mu$ 为中心对称，在 $[\mu - \sigma, \mu + \sigma]$ 内包含约 68% 的概率，在 $[\mu - 3\sigma, \mu + 3\sigma]$ 内包含约 99.7% 的概率。

**RL 用途**：
- 连续动作策略：在 MuJoCo 等连续控制任务中，策略被参数化为高斯分布 $\pi_\theta(a|s) = \mathcal{N}(\mu_\theta(s), \sigma^2)$，网络输出均值 $\mu_\theta(s)$，从中采样得到动作。

- 探索噪声：DDPG 算法在确定性策略上叠加高斯噪声来实现探索。

- SAC 算法：使用高斯策略并通过重参数化技巧（reparameterization trick）实现可微分采样。



### 1.6  代码练习一：概率论基础

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# 设置随机种子以保证结果可复现
np.random.seed(42)

# ============================================================
# 实验 1：验证期望的蒙特卡洛估计
# 思路：重复实验足够多次，样本均值应趋近于理论期望
# ============================================================
print("=" * 60)
print("实验 1：期望的蒙特卡洛估计（以骰子为例）")
print("=" * 60)

theoretical_mean = (1 + 2 + 3 + 4 + 5 + 6) / 6  # 理论期望 = 3.5
theoretical_var  = np.mean([(x - theoretical_mean)**2 for x in range(1, 7)])

# 随着试验次数增加，观察样本均值如何收敛到理论期望
trial_sizes = [10, 100, 1000, 10000, 100000]
for n in trial_sizes:
    rolls = np.random.randint(1, 7, size=n)
    empirical_mean = rolls.mean()
    error = abs(empirical_mean - theoretical_mean)
    print(f"  n={n:>8d} 次：样本均值 = {empirical_mean:.4f}，"
          f"理论期望 = {theoretical_mean:.4f}，误差 = {error:.4f}")

print(f"\n理论方差 = {theoretical_var:.4f}（= {theoretical_var}）")

# ============================================================
# 实验 2：状态转移概率模拟
# 思路：模拟 RL 中最核心的条件概率 P(s'|s,a)
# ============================================================
print("\n" + "=" * 60)
print("实验 2：状态转移概率模拟")
print("=" * 60)

# 定义一个简单的状态转移表
# 含义：在状态 s0 执行动作 a0，有 60% 概率到达 s1，30% 到 s2，10% 停留在 s0
transition_table = {
    ('s0', 'a0'): {'s0': 0.10, 's1': 0.60, 's2': 0.30},
    ('s0', 'a1'): {'s0': 0.50, 's1': 0.20, 's2': 0.30},
    ('s1', 'a0'): {'s0': 0.00, 's1': 0.70, 's2': 0.30},
}

def simulate_transitions(state, action, n_episodes=50000):
    """模拟从给定状态执行给定动作的状态转移"""
    probs = transition_table[(state, action)]
    next_states = list(probs.keys())
    weights = list(probs.values())
    
    samples = np.random.choice(next_states, size=n_episodes, p=weights)
    
    print(f"\n  从状态 {state} 执行动作 {action}（模拟 {n_episodes} 次）：")
    for s in next_states:
        empirical_p = (samples == s).mean()
        theoretical_p = probs[s]
        print(f"    P({s} | {state}, {action}) = {empirical_p:.4f}  "
              f"（理论值: {theoretical_p:.2f}）")

simulate_transitions('s0', 'a0')
simulate_transitions('s0', 'a1')

# ============================================================
# 实验 3：高斯分布与连续动作策略
# 思路：策略网络输出 mu 和 sigma，从中采样动作
# ============================================================
print("\n" + "=" * 60)
print("实验 3：高斯分布与连续动作策略")
print("=" * 60)

# 假设策略网络在某个状态下输出的均值和标准差
mu_policy    = 0.5   # 策略均值（例如：关节角速度的期望值）
sigma_policy = 0.2   # 策略标准差（控制探索程度）

# 从策略分布中采样动作
n_samples = 10000
actions = np.random.normal(mu_policy, sigma_policy, size=n_samples)

# 验证采样结果与理论值的吻合程度
print(f"  策略参数：μ = {mu_policy}, σ = {sigma_policy}")
print(f"  采样均值：{actions.mean():.4f}（理论值: {mu_policy}）")
print(f"  采样标准差：{actions.std():.4f}（理论值: {sigma_policy}）")
print(f"  约 68% 的动作落在 [{mu_policy-sigma_policy:.2f}, "
      f"{mu_policy+sigma_policy:.2f}] 内")
print(f"  实际比例：{((actions > mu_policy-sigma_policy) & "
      f"(actions < mu_policy+sigma_policy)).mean():.4f}")

# 可视化：绘制采样分布与理论 PDF 的对比
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 左图：高斯分布可视化
ax = axes[0]
ax.hist(actions, bins=80, density=True, alpha=0.6,
        color='steelblue', label='采样动作（直方图）')
x = np.linspace(mu_policy - 4*sigma_policy, mu_policy + 4*sigma_policy, 300)
pdf = stats.norm.pdf(x, mu_policy, sigma_policy)
ax.plot(x, pdf, 'r-', linewidth=2.5, label=f'理论 PDF: N({mu_policy}, {sigma_policy}²)')
ax.axvline(mu_policy, color='orange', linestyle='--', linewidth=1.5, label=f'均值 μ={mu_policy}')
ax.axvspan(mu_policy-sigma_policy, mu_policy+sigma_policy,
           alpha=0.15, color='green', label='μ ± σ (≈68%)')
ax.set_xlabel('动作值', fontsize=12)
ax.set_ylabel('概率密度', fontsize=12)
ax.set_title('连续动作策略的高斯分布', fontsize=13)
ax.legend(fontsize=10)

# 右图：不同标准差（探索程度）的对比
ax = axes[1]
for sigma_val, color, label in [
    (0.05, 'blue',   'σ=0.05（高利用，低探索）'),
    (0.20, 'green',  'σ=0.20（均衡）'),
    (0.50, 'red',    'σ=0.50（高探索，低利用）'),
]:
    pdf_val = stats.norm.pdf(x, mu_policy, sigma_val)
    ax.plot(x, pdf_val, color=color, linewidth=2, label=label)

ax.set_xlabel('动作值', fontsize=12)
ax.set_ylabel('概率密度', fontsize=12)
ax.set_title('不同σ对探索程度的影响', fontsize=13)
ax.legend(fontsize=10)
ax.set_xlim(-0.5, 1.5)

plt.suptitle('高斯分布在连续动作策略中的应用', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('gaussian_policy.png', dpi=150, bbox_inches='tight')
plt.show()
print("  图像已保存。")
```



## 二、线性代数

线性代数是深度强化学习的计算基础。神经网络的每一次前向传播本质上都是一系列矩阵乘法和向量运算；反向传播则需要对矩阵求导。掌握线性代数，就掌握了理解深度 RL 底层计算的钥匙。



### 2.1 向量

**什么是向量？**

**向量（Vector）**是一组有序数值的集合，可以看作空间中的一个点或一个方向。在数学中，我们通常将 $n$ 维向量写为列向量：$\mathbf{v} = \begin{bmatrix} v_1 \\ v_2 \\ \vdots \\ v_n \end{bmatrix} \in \mathbb{R}^n$，符号 $\mathbb{R}^n$ 表示 $n$ 维实数空间。



**向量在 RL 中的核心作用**

在强化学习中，**状态（State）** 必须以某种数值形式表达，才能被神经网络处理。向量就是这种表达的自然选择：

- **CartPole 环境**：状态是一个 4 维向量 $\mathbf{s} = [x,\ \dot{x},\ \theta,\ \dot{\theta}]^\top$，分别表示小车位置、小车速度、杆的角度、杆的角速度。
- **Atari 游戏**：状态是像素矩阵，但在神经网络中会被展平为向量或以张量形式处理。
- **机器人控制（MuJoCo）**：状态是关节角度、角速度、质心位置等物理量组成的向量，通常有数十到数百维。

策略网络接受状态向量作为输入，输出动作的概率分布（离散动作）或分布参数（连续动作）。



**向量的基本运算**

- **向量加法（逐元素相加）**：$\mathbf{u} + \mathbf{v} = \begin{bmatrix} u_1 + v_1 \\ u_2 + v_2 \\ \vdots \\ u_n + v_n \end{bmatrix}$

- **标量乘法（缩放）**：$\alpha \mathbf{v} = \begin{bmatrix} \alpha v_1 \\ \alpha v_2 \\ \vdots \\ \alpha v_n \end{bmatrix}$

- **内积（Dot Product / Inner Product）**：$\mathbf{u} \cdot \mathbf{v} = \mathbf{u}^\top \mathbf{v} = \sum_{i=1}^n u_i v_i$

内积有一个重要的几何解释：$\mathbf{u} \cdot \mathbf{v} = \|\mathbf{u}\| \|\mathbf{v}\| \cos\theta$，其中 $\theta$ 是两个向量之间的夹角。当两个向量方向相同时内积最大，方向相反时内积最小（负值），垂直时内积为零。



### 2.2 矩阵

**什么是矩阵？**

**矩阵（Matrix）**是一个二维数值数组，由 $m$ 行 $n$ 列的元素排列而成：

$\mathbf{A} = \begin{bmatrix} a_{11} & a_{12} & \cdots & a_{1n} \\ a_{21} & a_{22} & \cdots & a_{2n} \\ \vdots  & \vdots  & \ddots & \vdots \\ a_{m1} & a_{m2} & \cdots & a_{mn} \end{bmatrix} \in \mathbb{R}^{m \times n}$，记 $\mathbb{R}^{m \times n}$ 表示 $m$ 行 $n$ 列的实数矩阵。



**矩阵乘法：神经网络的核心运算**

设 $\mathbf{A} \in \mathbb{R}^{m \times k}$，$\mathbf{B} \in \mathbb{R}^{k \times n}$，则乘积 $\mathbf{C} = \mathbf{AB} \in \mathbb{R}^{m \times n}$，其中：$C_{ij} = \sum_{l=1}^k A_{il} \cdot B_{lj}$。$\mathbf{A}$ 的列数必须等于 $\mathbf{B}$ 的行数（都是 $k$）。

**神经网络层的本质**：全连接层（Linear Layer）接受输入向量 $\mathbf{x} \in \mathbb{R}^{d_{\text{in}}}$，通过权重矩阵 $\mathbf{W} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ 和偏置向量 $\mathbf{b} \in \mathbb{R}^{d_{\text{out}}}$ 进行线性变换：$\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$。然后经过非线性激活函数（如 ReLU）：$\mathbf{h} = \text{ReLU}(\mathbf{z}) = \max(\mathbf{0}, \mathbf{z})$

一个三层策略网络的计算图：

- $$\mathbf{h}_1 = \text{ReLU}(\mathbf{W}_1 \mathbf{s} + \mathbf{b}_1)$$
- $$\mathbf{h}_2 = \text{ReLU}(\mathbf{W}_2 \mathbf{h}_1 + \mathbf{b}_2)$$
- $$\mathbf{a} = \text{Softmax}(\mathbf{W}_3 \mathbf{h}_2 + \mathbf{b}_3)$$

其中 $\mathbf{s}$ 是状态向量输入，$\mathbf{a}$ 是动作的概率分布输出。



### 2.3 范数

**范数（Norm）**是对向量长度的度量。最常用的是 **L2 范数（欧几里得范数）**：$\|\mathbf{v}\|_2 = \sqrt{\sum_{i=1}^n v_i^2} = \sqrt{v_1^2 + v_2^2 + \cdots + v_n^2}$

另一个常用的是 **L1 范数**：$\|\mathbf{v}\|_1 = \sum_{i=1}^n |v_i|$

**RL 中的应用**：

1. **正则化（Regularization）**：在损失函数中加入权重的 L2 范数惩罚项 $\lambda \|\mathbf{w}\|_2^2$，防止参数过大导致过拟合。
2. **梯度裁剪（Gradient Clipping）**：当梯度范数 $\|\nabla_\theta L\|_2$ 超过阈值 $c$ 时，将梯度缩放到：$\nabla_\theta L \leftarrow \frac{c}{\|\nabla_\theta L\|_2} \nabla_\theta L$。这是训练深度 RL 时防止梯度爆炸的常用手段，PPO 等算法中普遍使用。



### 2.4 特征值与特征向量

**定义**

对于一个方阵 $\mathbf{A} \in \mathbb{R}^{n \times n}$，如果存在非零向量 $\mathbf{v}$ 和标量 $\lambda$，使得：$\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$，则称 $\lambda$ 为 $\mathbf{A}$ 的**特征值（Eigenvalue）**，$\mathbf{v}$ 为对应的**特征向量（Eigenvector）**。

直觉上，特征向量是矩阵变换中**只发生缩放（不改变方向）的特殊向量**，缩放的倍数就是对应的特征值。

矩阵 $\mathbf{A}$ 所有特征值中绝对值最大的那个，称为**谱半径（Spectral Radius）**：$\rho(\mathbf{A}) = \max_i |\lambda_i|$



**在 RL 中的意义**

贝尔曼算子 $\mathcal{T}^\pi$ 是 TD 学习的核心，它的矩阵形式为 $\mathbf{T} = \gamma \mathbf{P}^\pi$，其中 $\mathbf{P}^\pi$ 是策略 $\pi$ 下的状态转移矩阵，$\gamma$ 是折扣因子。**TD 学习收敛的充要条件**是 $\rho(\mathbf{T}) = \gamma \cdot \rho(\mathbf{P}^\pi) < 1$。由于 $\mathbf{P}^\pi$ 是随机矩阵（每行之和为 1），其谱半径为 1，因此只要 $\gamma < 1$，TD 学习就能收敛。这就是为什么折扣因子严格小于 1 是 RL 收敛的必要条件。



### 2.5 代码练习二：线性代数基础

```python
import numpy as np

# ============================================================
# 实验 1：状态向量与策略网络的前向传播
# ============================================================
print("=" * 60)
print("实验 1：策略网络的矩阵运算（前向传播）")
print("=" * 60)

# CartPole 状态向量
state = np.array([0.02, 0.01, -0.04, 0.03])
print(f"  CartPole 状态: {state}")
print(f"  状态维度: {state.shape[0]} 维")
print(f"  状态 L2 范数: {np.linalg.norm(state):.6f}")

# 初始化一个简单的两层策略网络（随机权重）
np.random.seed(0)
input_dim, hidden_dim, output_dim = 4, 64, 2

W1 = np.random.randn(hidden_dim, input_dim) * np.sqrt(2.0 / input_dim)  # He 初始化
b1 = np.zeros(hidden_dim)
W2 = np.random.randn(output_dim, hidden_dim) * np.sqrt(2.0 / hidden_dim)
b2 = np.zeros(output_dim)

print(f"\n  网络结构：输入({input_dim}) → 隐藏({hidden_dim}) → 输出({output_dim})")
print(f"  W1 形状: {W1.shape}，参数量: {W1.size}")
print(f"  W2 形状: {W2.shape}，参数量: {W2.size}")
print(f"  总参数量: {W1.size + b1.size + W2.size + b2.size}")

# 前向传播
z1 = W1 @ state + b1         # 线性变换: [64,4] @ [4] + [64] = [64]
h1 = np.maximum(0, z1)       # ReLU 激活
z2 = W2 @ h1 + b2            # 线性变换: [2,64] @ [64] + [2] = [2]
# Softmax 输出动作概率
exp_z2 = np.exp(z2 - z2.max())    # 数值稳定性：减去最大值
action_probs = exp_z2 / exp_z2.sum()

print(f"\n  前向传播结果：")
print(f"    隐藏层激活 h1 形状: {h1.shape}")
print(f"    输出 logits z2: {z2}")
print(f"    Softmax 后的动作概率: {action_probs}")
print(f"    选择动作 0（向左）的概率: {action_probs[0]:.4f}")
print(f"    选择动作 1（向右）的概率: {action_probs[1]:.4f}")
print(f"    概率之和（验证 Softmax）: {action_probs.sum():.6f}")

# ============================================================
# 实验 2：批量状态的矩阵乘法（并行处理多个状态）
# ============================================================
print("\n" + "=" * 60)
print("实验 2：批量状态的并行处理")
print("=" * 60)

batch_size = 32
states_batch = np.random.randn(batch_size, input_dim)  # [32, 4]

# 批量前向传播：矩阵乘法 [32,4] @ [4,64] = [32,64]
Z1_batch = states_batch @ W1.T + b1   # [32, 64]
H1_batch = np.maximum(0, Z1_batch)    # [32, 64] ReLU
Z2_batch = H1_batch @ W2.T + b2       # [32, 2]
exp_Z2   = np.exp(Z2_batch - Z2_batch.max(axis=1, keepdims=True))
probs_batch = exp_Z2 / exp_Z2.sum(axis=1, keepdims=True)  # [32, 2]

print(f"  批量大小: {batch_size}")
print(f"  输入批量形状: {states_batch.shape}")
print(f"  输出概率分布形状: {probs_batch.shape}")
print(f"  前5个状态的动作概率:\n{probs_batch[:5].round(4)}")
print(f"  验证每行概率之和为1: {probs_batch.sum(axis=1)[:5].round(6)}")

# ============================================================
# 实验 3：特征值分析 —— 贝尔曼算子的收敛性
# ============================================================
print("\n" + "=" * 60)
print("实验 3：特征值分析 —— TD 学习的收敛性")
print("=" * 60)

# 定义一个3状态 MDP 的状态转移矩阵
# P[i,j] 表示从状态 i 转移到状态 j 的概率
P = np.array([
    [0.1, 0.6, 0.3],   # 从状态0出发的转移概率
    [0.4, 0.3, 0.3],   # 从状态1出发的转移概率
    [0.2, 0.3, 0.5],   # 从状态2出发的转移概率
])

print(f"  状态转移矩阵 P:\n{P}")
print(f"  每行之和（验证随机矩阵）: {P.sum(axis=1)}")

for gamma in [0.5, 0.9, 0.99, 1.0]:
    T = gamma * P
    eigenvalues = np.linalg.eigvals(T)
    spectral_radius = np.max(np.abs(eigenvalues))
    converge_status = "✓ 收敛" if spectral_radius < 1.0 else "✗ 不收敛"
    print(f"  γ={gamma:.2f}：谱半径 ρ(γP) = {spectral_radius:.4f}  {converge_status}")

# ============================================================
# 实验 4：梯度裁剪示例
# ============================================================
print("\n" + "=" * 60)
print("实验 4：梯度裁剪（防止梯度爆炸）")
print("=" * 60)

# 模拟一个梯度爆炸的场景
exploded_gradient = np.array([10.5, -8.3, 15.2, -12.7, 6.8])
clip_threshold = 5.0

grad_norm = np.linalg.norm(exploded_gradient)
print(f"  原始梯度: {exploded_gradient}")
print(f"  原始梯度 L2 范数: {grad_norm:.4f}（超过阈值 {clip_threshold}）")

if grad_norm > clip_threshold:
    clipped_gradient = exploded_gradient * (clip_threshold / grad_norm)
else:
    clipped_gradient = exploded_gradient

print(f"  裁剪后梯度: {clipped_gradient.round(4)}")
print(f"  裁剪后范数: {np.linalg.norm(clipped_gradient):.4f}（等于阈值）")
```



## 三、微积分与优化

微积分是强化学习中学习这一过程的数学描述。当我们说训练一个策略网络，本质上就是用微积分中的**梯度下降**方法，不断调整网络参数，使目标函数（累积奖励的期望）增大。

### 3.1 导数与梯度

**导数：函数的变化率**

对于一元函数 $f(x)$，在点 $x$ 处的**导数**定义为：$f'(x) = \frac{df}{dx} = \lim_{\Delta x \to 0} \frac{f(x + \Delta x) - f(x)}{\Delta x}$

导数描述了函数值随自变量变化的**瞬时变化率**。如果 $f'(x) > 0$，说明在 $x$ 处 $f$ 随 $x$ 的增大而增大；如果 $f'(x) < 0$，则随 $x$ 的增大而减小。



**偏导数：多元函数中某一方向的变化率**

当函数有多个自变量时，我们对其中一个变量求导，同时将其余变量视为常数，得到**偏导数**：$\frac{\partial f}{\partial x_i} = \lim_{\Delta x_i \to 0} \frac{f(\ldots, x_i + \Delta x_i, \ldots) - f(\ldots, x_i, \ldots)}{\Delta x_i}$



**梯度：所有偏导数组成的向量**

**梯度（Gradient）**是多元函数所有偏导数构成的向量，记为 $\nabla_{\mathbf{x}} f$ 或 $\nabla f$：$\nabla_{\mathbf{x}} f = \begin{bmatrix} \frac{\partial f}{\partial x_1} \\ \frac{\partial f}{\partial x_2} \\ \vdots \\ \frac{\partial f}{\partial x_n} \end{bmatrix}$

**梯度的几何意义**：梯度向量指向函数值**上升最快**的方向，其模长表示上升的速率。沿梯度方向移动一小步，函数值增加最多；沿**负梯度**方向移动一小步，函数值减少最多。



### 3.2 链式法则

链式法则是微积分中最重要的规则之一，描述了**复合函数的求导方式**。

**一维链式法则**：若 $y = f(u)$，$u = g(x)$，则：$\frac{dy}{dx} = \frac{dy}{du} \cdot \frac{du}{dx}$

**多层复合（反向传播的数学本质）**：$\frac{\partial L}{\partial \mathbf{W}_1} = \frac{\partial L}{\partial \mathbf{h}_2} \cdot \frac{\partial \mathbf{h}_2}{\partial \mathbf{z}_2} \cdot \frac{\partial \mathbf{z}_2}{\partial \mathbf{h}_1} \cdot \frac{\partial \mathbf{h}_1}{\partial \mathbf{z}_1} \cdot \frac{\partial \mathbf{z}_1}{\partial \mathbf{W}_1}$

其中每一个 $\frac{\partial \cdot}{\partial \cdot}$ 都是一个局部梯度，可以独立计算。反向传播算法就是**从输出层向输入层逐步应用链式法则**，高效计算所有参数的梯度。

**为什么链式法则对 RL 如此关键**：在深度 RL 中，策略网络可能有数十层，其参数可能有数百万个。但我们不需要对每个参数单独推导梯度公式，PyTorch 的自动微分系统在底层自动应用链式法则，一次反向传播就能得到所有参数的梯度。



### 3.3 梯度下降与常用优化器

**基础梯度下降**

找到使损失函数 $L(\theta)$ 最小的参数 $\theta$，最基础的方法是沿**负梯度方向**迭代更新：$\theta \leftarrow \theta - \alpha \nabla_\theta L(\theta)$，其中 $\alpha > 0$ 是**学习率（Learning Rate）**，控制每次更新的步长大小。学习率太大会导致在最优点附近震荡甚至发散；学习率太小则收敛速度极慢。



**Adam 优化器：DRL 的标准选择**

**Adam（Adaptive Moment Estimation）**是目前深度 RL 中最常用的优化器。它结合了两个改进：

1. **动量（Momentum）**：利用梯度的历史移动平均，减少更新方向的震荡，加速收敛。
2. **自适应学习率**：为每个参数分别维护一个自适应的学习率，使更新更加平稳。

Adam 的更新规则如下（设当前步数为 $t$，梯度为 $g_t = \nabla_\theta L(\theta_t)$）：

- $$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t \quad \text{（一阶矩：梯度的指数移动平均）}$$

- $$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2 \quad \text{（二阶矩：梯度平方的指数移动平均）}$$

- $$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t} \quad \text{（偏差修正，消除初期低估）}$$

- $$\theta_t = \theta_{t-1} - \frac{\alpha}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t \quad \text{（参数更新）}$$


默认超参数：$\beta_1 = 0.9$，$\beta_2 = 0.999$，$\epsilon = 10^{-8}$，$\alpha = 3 \times 10^{-4}$（RL 中的典型值）。

**直觉理解**：分母 $\sqrt{\hat{v}_t}$ 是梯度历史平方根的估计，如果某个参数的历史梯度很大（说明损失对它很敏感），则步长会被压缩（除以一个大数）；如果历史梯度很小，则步长会相对放大。这使得每个参数都能以合适的速度更新。



### 3.4 对数导数技巧

这是从数学到强化学习的一座关键桥梁，策略梯度定理的推导完全依赖此技巧。

**核心恒等式**：对于任何可微函数 $\pi_\theta(a|s) > 0$，有：$\nabla_\theta \pi_\theta(a|s) = \pi_\theta(a|s) \cdot \nabla_\theta \log \pi_\theta(a|s)$

这是因为 $\frac{d}{d\theta} \log f(\theta) = \frac{1}{f(\theta)} \cdot f'(\theta)$，即对数函数的求导法则（链式法则的直接应用）。

**策略梯度定理的推导**：

我们想计算目标函数关于策略参数的梯度：

$$\nabla_\theta J(\theta) = \nabla_\theta \mathbb{E}_{a \sim \pi_\theta}[R(a)]$$

展开期望，代入对数导数技巧：

$$= \nabla_\theta \sum_a \pi_\theta(a|s) R(a)$$

$$= \sum_a R(a) \nabla_\theta \pi_\theta(a|s) \quad \text{（R 与 θ 无关，可提出）}$$

$$= \sum_a R(a) \cdot \pi_\theta(a|s) \cdot \nabla_\theta \log \pi_\theta(a|s) \quad \text{（代入对数导数技巧）}$$

$$= \mathbb{E}_{a \sim \pi_\theta}\left[R(a) \cdot \nabla_\theta \log \pi_\theta(a|s)\right] \quad \text{（还原为期望形式）}$$

**这一推导的深远意义**：最终结果是一个**期望**的形式，意味着我们可以通过**采样**来估计梯度——只需让智能体与环境交互，收集 $(s, a, R)$ 三元组，就能通过 $R \cdot \nabla_\theta \log \pi_\theta(a|s)$ 来估计梯度。这正是 REINFORCE 算法的核心。



### 3.5 代码练习三：梯度与优化

```python
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 实验 1：数值梯度 vs 解析梯度（验证梯度计算的正确性）
# ============================================================
print("=" * 60)
print("实验 1：数值梯度验证")
print("=" * 60)

def value_loss(theta, states, targets, gamma=0.99):
    """
    模拟价值函数的均方误差损失
    theta: 参数向量 [w1, w2, w3, w4]
    states: 状态矩阵 [N, 4]
    targets: 目标值向量 [N]
    """
    predictions = states @ theta        # 线性价值函数 V(s) = theta · s
    errors = predictions - targets
    return 0.5 * np.mean(errors ** 2)   # MSE loss

def analytic_gradient(theta, states, targets):
    """解析梯度：∇_theta (1/2N)||Sθ - y||² = (1/N) S^T(Sθ - y)"""
    predictions = states @ theta
    errors = predictions - targets
    return states.T @ errors / len(targets)

def numerical_gradient(f, theta, eps=1e-5, **kwargs):
    """数值梯度：有限差分法（用于验证解析梯度）"""
    grad = np.zeros_like(theta)
    for i in range(len(theta)):
        theta_plus  = theta.copy(); theta_plus[i]  += eps
        theta_minus = theta.copy(); theta_minus[i] -= eps
        grad[i] = (f(theta_plus, **kwargs) - f(theta_minus, **kwargs)) / (2 * eps)
    return grad

# 生成模拟数据
np.random.seed(42)
N = 100
states  = np.random.randn(N, 4)    # 100个4维状态
targets = np.random.randn(N)       # 目标价值

theta_init = np.random.randn(4)

num_grad  = numerical_gradient(value_loss, theta_init, states=states, targets=targets)
anal_grad = analytic_gradient(theta_init, states, targets)

print(f"  参数向量 θ: {theta_init.round(4)}")
print(f"  数值梯度:   {num_grad.round(6)}")
print(f"  解析梯度:   {anal_grad.round(6)}")
print(f"  最大绝对误差: {np.max(np.abs(num_grad - anal_grad)):.2e}（接近0说明实现正确）")

# ============================================================
# 实验 2：SGD vs Adam 的收敛速度对比
# ============================================================
print("\n" + "=" * 60)
print("实验 2：SGD vs Adam 优化器对比")
print("=" * 60)

def optimize_sgd(theta_init, states, targets, lr=0.01, n_steps=200):
    theta = theta_init.copy()
    losses = []
    for _ in range(n_steps):
        loss = value_loss(theta, states, targets)
        grad = analytic_gradient(theta, states, targets)
        theta -= lr * grad
        losses.append(loss)
    return losses, theta

def optimize_adam(theta_init, states, targets, lr=0.01, n_steps=200,
                  beta1=0.9, beta2=0.999, eps=1e-8):
    theta = theta_init.copy()
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    losses = []
    for t in range(1, n_steps + 1):
        loss = value_loss(theta, states, targets)
        grad = analytic_gradient(theta, states, targets)
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * grad ** 2
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        theta -= lr * m_hat / (np.sqrt(v_hat) + eps)
        losses.append(loss)
    return losses, theta

theta0 = np.array([2.0, -1.5, 0.5, -2.0])
sgd_losses,  sgd_theta  = optimize_sgd(theta0.copy(),  states, targets, lr=0.05)
adam_losses, adam_theta = optimize_adam(theta0.copy(), states, targets, lr=0.05)

print(f"  SGD  最终损失: {sgd_losses[-1]:.6f}")
print(f"  Adam 最终损失: {adam_losses[-1]:.6f}")

plt.figure(figsize=(10, 4))
plt.semilogy(sgd_losses,  label='SGD',  color='blue',  linewidth=2)
plt.semilogy(adam_losses, label='Adam', color='red',   linewidth=2)
plt.xlabel('训练步数', fontsize=12)
plt.ylabel('损失（对数刻度）', fontsize=12)
plt.title('SGD vs Adam：价值函数的收敛速度对比', fontsize=13)
plt.legend(fontsize=11)
plt.grid(True, which='both', linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('optimizer_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# 实验 3：对数导数技巧的数值验证
# ============================================================
print("\n" + "=" * 60)
print("实验 3：对数导数技巧验证（策略梯度的数学基础）")
print("=" * 60)

# 策略：高斯分布，参数为均值 mu，方差固定为 sigma^2
# 目标：最大化 E_π[R(a)]，其中 R(a) = -(a-1)^2（最优动作 a=1）
mu    = 0.0      # 当前策略均值（偏离最优值1.0）
sigma = 0.5      # 策略标准差（固定）
n_samples = 500000

np.random.seed(0)
actions  = np.random.normal(mu, sigma, size=n_samples)
rewards  = -(actions - 1.0) ** 2    # 奖励函数：距离最优动作越近奖励越高

# 方法1：策略梯度估计（对数导数技巧）
# ∇_mu log π(a|mu) = (a - mu) / sigma^2
log_grad_mu = (actions - mu) / sigma**2
pg_estimate = np.mean(rewards * log_grad_mu)

# 方法2：解析梯度
# J(mu) = E[-(a-1)^2] = -((mu-1)^2 + sigma^2)
# ∇_mu J = -2*(mu-1)
analytic_pg = -2 * (mu - 1.0)

print(f"  当前策略参数：μ = {mu}，σ = {sigma}")
print(f"  当前期望奖励：E[R] ≈ {np.mean(rewards):.4f}")
print(f"  （理论值：-((μ-1)²+σ²) = {-((mu-1)**2 + sigma**2):.4f}）")
print(f"\n  策略梯度（采样估计）: {pg_estimate:.4f}")
print(f"  策略梯度（解析梯度）: {analytic_pg:.4f}")
print(f"  相对误差: {abs(pg_estimate - analytic_pg) / abs(analytic_pg) * 100:.2f}%")
print(f"\n  梯度方向为正，说明应增大 μ（向最优值 1.0 靠近）✓")

# 模拟一步梯度上升
lr = 0.1
mu_new = mu + lr * pg_estimate
print(f"\n  执行一步梯度上升（lr={lr}）：μ: {mu:.2f} → {mu_new:.4f}（更接近最优值 1.0）")
```

