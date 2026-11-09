import torch as tr 


class Diffusion:
    def __init__(self, steps=1000):
        beta_start, beta_end = (0.0001, 0.02)
        self.beta = tr.linspace(beta_start, beta_end, steps)
        self.alpha = 1 - self.beta 
        self.alpha_prod = tr.cumprod(self.alpha, dim=0)

    def q_sample(self, x_start, t, noise=None):
        if noise is None: 
            noise = tr.randn_like(x_start)
        sqrt_alpha_prod = self.alpha_prod[t].sqrt()[:, None, None, None]
        sqrt_one_minus_alpha_prod = (1 - self.alpha_prod[t]).sqrt()[:, None, None, None]
        return sqrt_alpha_prod * x_start + sqrt_one_minus_alpha_prod * noise

dif = Diffusion(1000)

x0 = tr.randn([3, 1, 28, 28])

x10 = dif.q_sample(x0, [10])
x500 = dif.q_sample(x0, [500])

print(tr.abs(x0 - x10).sum())
print(tr.abs(x0 - x500).sum())

print(tr.abs(x0 - x10).max())
print(tr.abs(x0 - x500).max())