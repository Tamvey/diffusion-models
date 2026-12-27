"""Формулы DDPM для слайда 5 (results/figs/ddpm_formulas.png)."""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["mathtext.fontset"] = "cm"


def main():
    rows = [
        ("Прямой процесс",
         r"$q(x_t \mid x_0) = \mathcal{N}\!\left(\sqrt{\bar{\alpha}_t}\,x_0,\; (1-\bar{\alpha}_t)\,\mathbf{I}\right)$"),
        ("Репараметризация",
         r"$x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1-\bar{\alpha}_t}\,\varepsilon,"
         r"\qquad \varepsilon \sim \mathcal{N}(0,\mathbf{I})$"),
        ("Обратный процесс",
         r"$p_\theta(x_{t-1}\mid x_t) = \mathcal{N}\!\left(\mu_\theta(x_t,t),\;"
         r" \Sigma_\theta(x_t,t)\right)$"),
        ("Обучение",
         r"$\mathcal{L} = \mathbb{E}_{x_0,t,\varepsilon}"
         r"\left\|\varepsilon - \varepsilon_\theta(x_t,t)\right\|^2$"),
    ]
    fig, ax = plt.subplots(figsize=(9.2, 3.0), dpi=220)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ys = [0.86, 0.62, 0.38, 0.14]
    for (label, formula), y in zip(rows, ys):
        ax.text(0.03, y, label, ha="left", va="center",
                fontsize=10, color="#666666")
        ax.text(0.28, y, formula, ha="left", va="center",
                fontsize=17, color="#222222")
        if y > 0.14:
            ax.plot([0.03, 0.97], [y - 0.115, y - 0.115],
                    color="#DDDDDD", lw=0.8)

    fig.tight_layout(pad=0.15)
    out = os.path.abspath(os.path.join(
        os.path.dirname(__file__), "results", "figs", "ddpm_formulas.png"))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, transparent=True)
    plt.close(fig)
    print("сохранено:", out)


if __name__ == "__main__":
    main()
