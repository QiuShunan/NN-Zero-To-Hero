# 第一讲 micrograd的实现
## engine.py的实现
实现了一个自动微分的系统。前向传播的方式，就是普通的数学运算。
```python
    def __init__(self,data,_children = (), _op = '',label=''):
        self.data = data
        self.grad = 0
        self._prev = set(_children)
        self._backward = lambda:None
        self._op = _op
        self.label = label
```
以上代码中便展示了一个节点的内容，其中grad是梯度，prev是前驱节点，一个集合（set），backward是一个函数，op是对应操作。
对于每个非初始节点，我们都可以通过各种运算得到其结果。
实现的重点是反向传播，即**backward**
对于宏观的反向传播，我们需要采用一个逆拓扑排序，优先找到最后的那个节点，其自己对自己的偏导是1。紧接着利用逆拓扑排序和链式法则，逐步向前计算中间变量的偏导数，直到最初的自变量对其的偏导数
```python
    def backward(self):
        # 逆向拓扑排序
        topo=[]
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)

        self.grad = 1
        for v in reversed(topo):
            v._backward()
```
该函数中得到的topo是正向的拓扑排序，而我们需要从结果开始，因此需要reversed。每个节点调用自己的_backward函数
我们以乘法的_backward为例：
```py
    def __mul__(self,other) -> Value:
        if not isinstance(other, Value):
            other = Value(other)
        out = Value(self.data * other.data,(self, other), '*')
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
```
该节点在创建的时候，其backward函数则已经完成。实际使用的时候，是在反向传播的时候，我们应该以**当前的梯度（即偏导数）为基准**，乘以系数（即另一个运算数）
例如a \* b = c，我们知道c的梯度是c.grad，即∂L/∂c，当反向传播的时候，c对a和b求偏导，因此得到a和b对于最终结果L的偏导数就是`c.grad * b.data`和`c.grad * a.data`，即得到的是∂L/∂a和∂L/∂b

同理对于加法，指数幂和ReLU函数的导数也可以通过类似的方式得到

除去反向传播，还值得注意的是，对于和常数的运算，我们需要先将其包装成Value，以及使用radd，rmul等函数的定义

## nn.py的实现
首先我们需要实现的是一个神经元。一个神经元有nin个输入的数字，因此其输出的数值是

$$\tanh(\sum_{i=1}^{nin}x_iw_i + b)$$

这里比较容易搞混的是初始化整个对象和使用call的调用
我们需要初始化随机的w权值和b偏置，而具体的输入x，应该是初始化了一个具体的对象之后再输入的。

具体代码如下：
```python
class Neuron:
    def __init__(self,nin):
        self.w = [Value(random.uniform(-1,1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1,1))

    def __call__(self, x):
        act = 0
        for wi, xi in zip(self.w,x):
            act += wi*xi
        act += self.b
        out = act.tanh()
        return out
```

然后是一层的实现，一层应该有nout个神经元，每个神经元接受nin个数值，并拥有 nin 个权重和 1 个偏置。因此初始化一个Layer的时候需要初始化nout个拥有nin个输入的Neuron

对于Layer的call，我们希望得到其nout个神经元的输出组成的列表。

具体代码如下：
```python
class Layer:
    def __init__(self,nin,nout):
        self.neurons = []
        for _ in range(nout):
            self.neurons.append(Neuron(nin))

    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

```

接下来我们需要完成整个MLP，MLP中有很多层，我们需要一个列表nout来得到每一层的神经元个数，以及需要接收一个nin，其代表原始输入的个数。

MLP的调用则是传入最初的输入值x，并得到该输入值经过整个MLP之后的输出值（一个列表或者一个单值）

具体代码如下：
```python
class MLP:
    def __init__(self,nin,nouts):
        sz = [nin] + nouts
        self.layers = []
        for i in range(len(nouts)):
            self.layers.append(Layer(sz[i],sz[i+1]))
    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
```

例如，我们运行如下代码：
```python
x = [2.0, 3.0, -1.0]
n = MLP(3, [4, 4, 1])
n(x)
```
首先，MLP被创建，得到一个`sz=[3,4,4,1]`，即除了初始输入了3个数字以外，第一层为4个节点，第二层为4个节点，第三层为1个节点

我们得到了`n.layers = [Layer(3, 4),Layer(4, 4),Layer(4, 1),]`

紧接着调用`n(x)`，于是执行了每个Layer。以第一层Layer为例，nin为3，nout为4，会得到四个神经元`Neuron(3)`，每个神经元有3个参数(w)和一个偏置(b)

最后经过三层，该MLP得到一个输出，即最后的`Layer(4,1)`返回的out

## zero_grad
如果你要开始反复训练 MLP，就需要清零梯度。
训练的过程大致如下：
```python
for step in range(100):
    prediction = n(x)
    loss = ...
    loss.backward()

    for p in n.parameters():
        p.data += -0.1 * p.grad
```
每次循环虽然会创建新的中间节点，但网络中的权重和偏置是同一批对象：`n.layers[0].neurons[0].w[0]`
它们会跨多轮训练保留自己的 grad。如果不清零,那么参数更新使用的就不再是当前这一次 loss 的梯度，而是历史梯度的累积,因此我们需要在每次反向传播之前进行梯度清零
```python
for step in range(100):
    prediction = n(x)
    loss = ...
    n.zero_grad()
    loss.backward()

    for p in n.parameters():
        p.data += -0.1 * p.grad
```