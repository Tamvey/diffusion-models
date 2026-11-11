import torch as tr


class Diffusion:

    def __init__(self, steps=1000, beta_start=1e-4, beta_end=0.02, device="cpu"):
        self.steps = steps
        self.device = tr.device(device)

        self.beta = tr.linspace(beta_start, beta_end, steps, device=self.device)
        self.alpha = 1 - self.beta
        self.alpha_prod = tr.cumprod(self.alpha, dim=0)

    def to(self, device):
        self.device = tr.device(device)
        self.beta = self.beta.to(self.device)
        self.alpha = self.alpha.to(self.device)
        self.alpha_prod = self.alpha_prod.to(self.device)
        return self

    @staticmethod
    def _extract(values, t, x):
        out = values[t]
        while out.ndim < x.ndim:
            out = out[:, None]
        return out

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = tr.randn_like(x_start)
        alpha_prod = self._extract(self.alpha_prod, t, x_start)
        sqrt_alpha_prod = alpha_prod.sqrt()
        sqrt_one_minus_alpha_prod = (1 - alpha_prod).sqrt()
        return sqrt_alpha_prod * x_start + sqrt_one_minus_alpha_prod * noise

    @tr.no_grad()
    def p_sample(self, model, x_t, t):
        beta_t = self._extract(self.beta, t, x_t)
        alpha_t = self._extract(self.alpha, t, x_t)
        alpha_prod_t = self._extract(self.alpha_prod, t, x_t)

        prev_t = (t - 1).clamp(min=0)
        alpha_prod_prev = self._extract(self.alpha_prod, prev_t, x_t)

        at_zero = (t == 0).float()
        while at_zero.ndim < x_t.ndim:
            at_zero = at_zero[:, None]
        alpha_prod_prev = at_zero * tr.ones_like(alpha_prod_prev) + (1 - at_zero) * alpha_prod_prev

        eps_pred = model(x_t, t)
        mean = (x_t - beta_t / (1 - alpha_prod_t).sqrt() * eps_pred) / alpha_t.sqrt()
        variance = beta_t * (1 - alpha_prod_prev) / (1 - alpha_prod_t)

        noise = tr.randn_like(x_t)
        return mean + variance.sqrt() * noise

    @tr.no_grad()
    def sample(self, model, shape, device=None):
        device = tr.device(device) if device is not None else self.device
        was_training = model.training
        model.eval()

        x = tr.randn(shape, device=device)
        for step in reversed(range(self.steps)):
            t = tr.full((shape[0],), step, device=device, dtype=tr.long)
            x = self.p_sample(model, x, t)

        if was_training:
            model.train()
        return x


if __name__ == "__main__":
    dif = Diffusion(1000)

    x0 = tr.randn([3, 1, 28, 28])

    x10 = dif.q_sample(x0, tr.full((3,), 10, dtype=tr.long))
    x500 = dif.q_sample(x0, tr.full((3,), 500, dtype=tr.long))

    print(tr.abs(x0 - x10).sum())
    print(tr.abs(x0 - x500).sum())

    print(tr.abs(x0 - x10).max())
    print(tr.abs(x0 - x500).max())
