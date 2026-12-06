import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad


class DoubleWell():
    def __init__(self, kT=.15, k=1, x0=0, a1=-1, x1=1.5, l=0.25):
        self.k = k
        self.x0 = x0
        self.a1 = a1
        self.x1 = x1
        self.l = l
        self.kT = kT 
        self.P = lambda x: np.exp(-self.V(x) / self.kT)
        self.V = lambda x: 0.5 * self.k * (x - self.x0)**2 + self.a1 * np.exp(-(x - self.x1)**2 / self.l**2)

    def potential_energy(self, x):
        return self.V(x)

    def force(self, x):
        return -self.k * (x - self.x0) + self.a1 * 2 * (x - self.x1) / self.l**2 * np.exp(-(x - self.x1)**2 / self.l**2)

    def direct_integration(self, lo=-6, hi=6):
        Z = quad(self.P, lo, hi, points=[self.x1], limit=200)[0]
        num = quad(lambda x: self.V(x) * self.P(x), lo, hi, points=[self.x1], limit=200)[0]
        return num / Z

    def metropolis_sample(self, x0=0, interval=0.5, n_sample=50000):
        x = x0
        xs = np.empty(n_sample)
        for i in range(n_sample):
            x_new = x + np.random.uniform(-interval, interval)
            dE = self.V(x_new) - self.V(x)
            if dE <= 0 or np.random.rand() < np.exp(-dE / self.kT):
                x = x_new
            xs[i] = x
        return xs

    def md_sample(self, x0=-5.0, v0=0.0, dt=0.01, n_steps=200000, m=1.0):
        xs = np.empty(n_steps)
        x, v = x0, v0
        f = self.force(x)
        for i in range(n_steps):
            v += 0.5 * dt * f / m
            x += dt * v
            f = self.force(x)
            v += 0.5 * dt * f / m
            xs[i] = x
        return xs

    def plot_sample(self, x0=0, interval=0.5, n_sample=50000, ax=None, bins=10):
        if ax is None:
            fig, ax = plt.subplots()
        xs = self.metropolis_sample(x0, interval, n_sample)
        V_mc = np.mean(self.V(xs))
        V_ex = self.direct_integration()
        x = np.linspace(-3, 3, 400)
        ax.hist(xs, bins=bins, density=True, alpha=0.6)
        ax.plot(x, self.V(x), 'k')
        ax.set_xlim(-3, 3)
        ax.set_ylim(0, 1.4)
        ax.set_title(f'kT={self.kT}\nVe={V_ex:.3f} Vmet-MC={V_mc:.3f}')
        ax.set_xlabel('x')
    

double_well = DoubleWell()