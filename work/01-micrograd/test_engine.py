from engine import Value
from visualize import draw_dot

# 两个输入特征
x1 = Value(1.5, label="x1")
x2 = Value(-2.0, label="x2")

# 这个神经元的两个权重和一个偏置
w1 = Value(0.7, label="w1")
w2 = Value(-0.4, label="w2")
b = Value(-0.2, label="b")

# 神经元前向计算：z = w1*x1 + w2*x2 + b
z = w1 * x1 + w2 * x2 + b
z.label = 'z'

# 激活函数
prediction = z.relu()
prediction.label = 'prediction'

# 假设正确答案是 1.0，使用平方误差作为 loss
target = Value(1.0, label="target")
loss = (prediction - target) ** 2
loss.label = 'loss'

# 反向传播
loss.backward()

print("z:", z)
print("prediction:", prediction)
print("loss:", loss)
print()

print("w1.grad:", w1.grad)
print("w2.grad:", w2.grad)
print("b.grad:", b.grad)
print("x1.grad:", x1.grad)
print("x2.grad:", x2.grad)

# 先打印图描述；即使系统 Graphviz 尚未安装，这一步也能运行
dot = draw_dot(loss)
print(dot.source)

# 安装好 dot.exe 后，取消下一行注释即可生成 SVG 图：
dot.render("runs/neuron_loss_graph", view=True, cleanup=True)