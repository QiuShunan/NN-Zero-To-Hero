import random
from engine import Value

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

    def parameters(self):
        return self.w + [self.b]

class Layer:
    def __init__(self,nin,nout):
        self.neurons = []
        for _ in range(nout):
            self.neurons.append(Neuron(nin))

    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        out = []
        for neuron in self.neurons:
            for p in neuron.parameters():
                out.append(p)
        return out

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
    def parameters(self):
        out = []
        for layer in self.layers:
            for p in layer.parameters():
                out.append(p)
        return out
    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0
        


        