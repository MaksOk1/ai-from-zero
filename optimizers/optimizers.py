import numpy as np

class Optimizer:
    '''Base class for optimizers.'''
    def __init__(self, lr=0.01, lr_decay=None):
        self.lr = lr
        self.lr_decay = lr_decay
        self.iteration = 0
    
    def update_lr(self):
        '''Update learning rate based on decay strategy.'''
        if self.lr_decay:
            self.lr = self.lr_decay(self.lr, self.iteration)
        self.iteration += 1
    
    def step(self, params, grads):
        '''Update parameters based on gradients.'''
        raise NotImplementedError("This method should be overridden by subclasses.")

class SGD(Optimizer):
    '''Stochastic Gradient Descent optimizer implementation.'''
    def __init__(self, lr=0.01, momentum=0.0, lr_decay=None):
        super().__init__(lr, lr_decay)
        self.momentum = momentum
        self.velocities = {}
    
    def step(self, params, grads):
        self.update_lr()
        for i, (p, g) in enumerate(zip(params, grads)):
            if i not in self.velocities:
                self.velocities[i] = np.zeros_like(g)
            v = self.momentum * self.velocities[i] - self.lr * g
            self.velocities[i] = v
            params[i] += v

class Adam(Optimizer):
    '''Adam optimizer implementation.'''
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.9, eps=1e-8, lr_decay=None):
        super().__init__(lr, lr_decay)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = {}
        self.v = {}
    
    def step(self, params, grads):
        self.update_lr()
        t = self.iteration + 1
        for i, (p, g) in enumerate(zip(params, grads)):
            if i not in self.m:
                self.m[i] = np.zeros_like(g)
                self.v[i] = np.zeros_like(g)
            
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (g ** 2)

            m_hat = self.m[i] / (1 - self.beta1 ** t)
            v_hat = self.v[i] / (1 - self.beta2 ** t)

            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

def step_decay(lr, iteration, drop=0.5, every=50):
    '''Step decay learning rate schedule.'''
    if iteration % every == 0 and iteration > 0:
        lr *= drop
    return lr

def exponential_decay(lr, iteration, k=0.01):
    '''Exponential decay learning rate schedule.'''
    new_lr = lr * np.exp(-k * iteration)
    return new_lr

def cyclic_lr(lr, iteration, min_lr=1e-4, max_lr=1e-2, step_size=100):
    '''Cyclic learning rate schedule.'''
    cycle = np.floor(1 + iteration / (2 * step_size))
    x = np.abs(iteration / step_size - 2 * cycle + 1)
    scale = np.maximum(0, 1 - x)

    new_lr = min_lr + (max_lr - min_lr) * scale
    return new_lr