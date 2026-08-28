# 第二讲 Bigram的实现
## Pytorch Broadcasting Semantics
本部分主要梳理Pytorch Broadcasting Semantics的内容，如果两个张量满足以下条件，则broadcastable（可广播的）
1. 每个张量至少拥有一个维度
2. 将张量维度向右对其（即从后往前遍历维度），每个维度的大小满足以下条件之一：
    - 两个维度相等
    - 其中一个维度为1
    - 其中一个张量不存在该维度

维度为1或者不存在该维度时，就会自动填充，可以参考以下案例
```python
# 可以从末尾维度开始对齐比较
x=torch.empty(5,3,4,1)
y=torch.empty(  3,1,1)
# x 和 y 是可广播的：
# 倒数第 1 维：两者尺寸均为 1
# 倒数第 2 维：y 的尺寸为 1
# 倒数第 3 维：x 的尺寸 == y 的尺寸
# 倒数第 4 维：y 在该维度上不存在
(x+y).size() # torch.Size([5, 3, 4, 1])
```

## 基于频数统计实现bigram
我们拥有一个names.txt, 其中记录了常见的人名，需要依靠该数据集得到一个bigram模型。
bigram的核心时一次只处理连续的两个字符，也就是仅根据当前的这一个字符，来预测序列中的下一个字符

使用`.`来标注单词的开始与结束

我们使用一个大矩阵N来统计每个二元组出现的次数，在此之前我们还需要做好字符和数字（即矩阵下标）的对应

```python
data_path = Path(__file__).with_name("names.txt")

with data_path.open(encoding="utf-8") as f:
    words = f.read().splitlines()

chars = ["."] + sorted(set("".join(words)))
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}

# N[i, j] is the number of times character i is followed by character j.
N = torch.zeros((len(chars), len(chars)), dtype=torch.int32)

for w in words:
    chs = ["."] + list(w) + ["."]
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        N[ix1, ix2] += 1
```

紧接着，我们需要根据该计数矩阵得到频率矩阵。这里我们需要注意的是，我们应该对行做归一化处理，例如第二行`N[1]`代表的是接续在a之后每个字母的计数，利用该计数得到频率

```py
P = (N+1).float()
P /= P.sum(1, keepdim=True)
print(P.shape)
print(P[1].shape)
```
这里注意`keepdim=True`,保留维度是一个非常重要的内容。`P.shape`为`(27,27)`，如果不keepdim，`P.sum(1).shape = (27,)`，而keepdim以后，这里是消除第二个维度（列），也就是对每一行的内容求和，得到的`P.sum(1, keepdim=True).shape = (27,1)`
根据上文的传播规律，我们需要对每一行的内容求和，得到其频率，因此需要keepdim

N+1是为了平滑曲线，以防止某些训练的数据中从来没有出现过的组合在生成时绝对不出现的极端情况

得到频率矩阵以后，就可以根据该频率矩阵的内容来随机生成结果了
```py
g = torch.Generator().manual_seed(2147483647)
for i in range(100):
    out = []
    ix = 0
    while True:
        p = P[ix]
        # p = torch.ones([27])
        # p /= p.sum(0)
        ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
        out.append(itos[ix])
        if ix == 0:
            break
    print(''.join(out))
```
首先使用Generator得到一个生成器，然后使用multinomial随机生成结果

## 评估模型质量
我们需要使用似然函数的概念，其定义如下：

在统计学中，“似然”指在已观测到数据的前提下，不同参数取值使这些数据出现的“可能性”大小，其核心工具是似然函数 $L(θ∣x)$,似然能够衡量模型对观测数据的解释能力

因此，我们希望最大化似然（Maximizing Likelihood），通过调整模型参数，使得观测数据在模型下的发生概率尽可能高

我们总共有 27 个可用字符（26 个字母加 1 个特殊标记 `.`）。如果每个字符出现的概率完全均等，我们期望的基准概率约为 4%（`1/27.0 ~= 3.7%`）。因此，只要模型给出的概率 `prob > 4%`，就意味着模型从统计数据中学习到了有价值的先验规律。

对于一个极为优秀的高精度模型，我们期望 `prob` 能够趋近于 100%，这表明模型对下一个字符做出了极其确信且正确的预测

从统计理论来看，似然函数是所有 Bigram 条件概率的连乘积。它衡量了在我们训练的模型下，生成整个数据集所有观测字符序列的联合概率。这就是模型质量的直接度量：联合概率乘积越大，说明模型质量越高。

然而，由于每个概率都是介于 0 和 1 之间的数值，数十万个小数相乘会导致极其微小的数值（引发浮点数下溢）。为了数值计算的稳定与便捷，我们**采用对数似然（Log-Likelihood）**，即对似然值取自然对数。根据对数的运算法则，乘积的对数等于各个因数对数的和：

$\log(abc) = \log(a) + \log(b) + \log(c)$

当似然趋近于 1 时，对数似然趋近于 0；当似然趋近于 0 时，对数似然趋向于负无穷大 $-\infty$

然而在机器学习中，我们习惯于定义一个“越小越好”的损失函数（Loss Function）来进行最小化优化。因此，我们对对数似然取相反数，这就是**负对数似然（Negative Log-Likelihood, NLL）**。

我们通常还将NLL除以总样本数（即求平均值），得到**平均负对数似然（Average NLL）**，这样数值大小不会随数据集大小膨胀。至此，基于频数计数的模型已经完全训练就绪，模型的参数就是概率矩阵P中的数值。

## 基于梯度计算的神经网络实现bigram

首先构建训练集