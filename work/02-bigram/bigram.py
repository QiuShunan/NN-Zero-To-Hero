from pathlib import Path
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from visualize import plot_bigram_counts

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

P = (N+1).float()
P /= P.sum(1, keepdim=True)
#print(P.shape)
#print(P[1].shape)


# g = torch.Generator().manual_seed(2147483647)
# for i in range(5):
#     out = []
#     ix = 0
#     while True:
#         p = P[ix]
#         # p = torch.ones([27])
#         # p /= p.sum(0)
#         ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
#         out.append(itos[ix])
#         if ix == 0:
#             break
#     print(''.join(out))

# image_path = Path(__file__).with_name("bigram-counts.png")
# plot_bigram_counts(N, itos, image_path)

log_likelihood = 0.0
n = 0

# for w in words:
#     chs = ["."] + list(w) + ["."]
#     for ch1, ch2 in zip(chs, chs[1:]):
#         ix1 = stoi[ch1]
#         ix2 = stoi[ch2]
#         prob = P[ix1,ix2]
#         logprob = torch.log(prob)
#         log_likelihood += logprob
#         n += 1

# nll = -log_likelihood
# avg_nll = nll / n
# print(f'\nlog_likelihood = {log_likelihood:.4f}')
# print(f'negative log_likelihood = {nll:.4f}')
# print(f'average negative log_likelihood = {avg_nll:.4f}')


# nn
xs,ys=[],[]
for w in words:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs,chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        xs.append(ix1)
        ys.append(ix2)

xs = torch.tensor(xs)
ys = torch.tensor(ys)
num = xs.nelement()

# 权值 W
g = torch.Generator().manual_seed(2147483647)
W = torch.randn((27,27),generator=g,requires_grad=True)

# 点乘
for k in range(1):
    xenc = F.one_hot(xs,num_classes=27).float()
    log_counts = xenc @ W
    # 处理一下点乘出来的结果，并以此模拟矩阵N（计数矩阵）和概率矩阵P
    counts = log_counts.exp() # N
    probs = counts/counts.sum(1, keepdim=True) # P
    loss = -probs[torch.arange(num), ys].log().mean()
    print(loss.item())
    # backward
    W.grad = None
    loss.backward()
    W.data += -0.1 * W.grad


def train_NN(n_iter=100, lr=50):
    losses, steps = [], []
    for k in range(n_iter):
        steps.append(k+1)
        xenc = F.one_hot(xs,num_classes=27).float()
        log_counts = xenc @ W
        # 处理一下点乘出来的结果，并以此模拟矩阵N（计数矩阵）和概率矩阵P
        counts = log_counts.exp() # N
        probs = counts/counts.sum(1, keepdim=True) # P
        loss = -probs[torch.arange(num), ys].log().mean()
        losses.append(loss.item())

        W.grad = None
        loss.backward()

        W.data += -lr * W.grad
    return [steps, losses]

_train_loss = train_NN()
# 获取各个字典中的数值
train_values = _train_loss[1]
 
# 生成迭代轮数序列
n_iter = _train_loss[0]
 
# 绘制训练与验证损失曲线
plt.plot(n_iter, train_values, label='Training Loss')
 
# 添加图表标题与坐标轴标签
plt.title('Training Loss')
plt.xlabel('Iterations')
plt.ylabel('Loss')
 
# 设置坐标轴刻度
# plt.xticks(np.arange(0, 21, 2))
 
# 显示绘制的图表
plt.legend(loc='best')
plt.show()


# finally, sample from the 'neural net' model
g = torch.Generator().manual_seed(2147483647)

for i in range(5):
  
  out = []
  ix = 0
  while True:
    
    # ----------
    # BEFORE:
    # p = P[ix]
    # ----------
    # NOW:
    xenc = F.one_hot(torch.tensor([ix]), num_classes=27).float()
    logits = xenc @ W # predict log-counts
    counts = logits.exp() # counts, equivalent to N
    p = counts / counts.sum(1, keepdims=True) # probabilities for next character
    # ----------
    
    ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
    out.append(itos[ix])
    if ix == 0:
      break
  print(''.join(out))






