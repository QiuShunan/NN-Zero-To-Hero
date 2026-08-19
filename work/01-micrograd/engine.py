from __future__ import annotations
import math
class Value:
    def __init__(self,data,_children = (), _op = '',label=''):
        self.data = data
        self.grad = 0
        self._prev = set(_children)
        self._backward = lambda:None
        self._op = _op
        self.label = label

    def __add__(self, other) -> Value:
        if not isinstance(other, Value):
            other = Value(other)

        out = Value(self.data + other.data, (self, other), '+')
        def _backward():
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self,other) -> Value:
        if not isinstance(other, Value):
            other = Value(other)
        out = Value(self.data * other.data,(self, other), '*')
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward

        return out

    def __pow__(self, other) -> Value:
        assert isinstance(other, (int, float)), "only supporting int/float powers for now"

        out = Value(self.data**other, (self,), f'**{other}')

        def _backward():
            self.grad += (other * self.data**(other-1)) * out.grad
        out._backward = _backward

        return out
    
    def exp(self) -> Value:
        out = Value(math.exp(self.data), (self,), 'exp')

        def _backward():
            self.grad += out.data * out.grad
        out._backward = _backward
        return out

    def relu(self) -> Value:
        if self.data < 0:
            x = 0
        else:
            x = self.data
        out = Value(x,(self,),'ReLU')

        def _backward():
            if out.data > 0:
                self.grad += out.grad
        out._backward = _backward
        return out


    def __repr__(self):
        return f"Value(data = {self.data}, grad = {self.grad})"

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

    def tanh(self):
        x = self.data
        t = (math.exp(2*x) - 1)/(math.exp(2*x) + 1)
        out = Value(t,(self,),'tanh')

        def _backward():
            self.grad += (1 - t**2) * out.grad
        out._backward = _backward
        return out
    def __neg__(self):
        return self * -1
    def __sub__(self, other):
        return self + (-other)
    def __radd__(self, other):
        return self + other
    def __rsub__(self, other):
        return other + (-self)
    def __rmul__(self, other):
        return self * other
    def __truediv__(self, other):
        return self * other ** -1
    def __rtruediv__(self, other):
        return other * self ** -1