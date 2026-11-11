import math
import os
from contextlib import contextmanager

import torch as tr

from .unet import UNet
from .diffusion import Diffusion
from ..utils import RunResults


class Model:
    def __init__(self, arg, device=None):
        self.device = device or tr.device("cuda" if tr.cuda.is_available() else "cpu")
        self.arg = arg
        self.model = None
        self.diffusion = None
        self.optim = None
        self.loss = None
        self.train_loss = []
        self.val_loss = []

        self.ema_decay = getattr(arg, "ema_decay", 0.9999)
        self.ema = None
        self.ema_step = 0

    def try_load_prev_chkpt(self):
        try:
            ckpt = tr.load(self.arg.ckpt, map_location=self.device)
        except Exception:
            print(f"Checkpoint {self.arg.ckpt} not found. Start from beginning.")
            return 0, float("inf")

        cfg = ckpt["config"]
        same_config = (
            self.arg.in_ch == cfg["in_channels"]
            and self.arg.start_ch == cfg["start_channels"]
            and self.arg.depth == cfg["depth"]
            and self.arg.time_emb == cfg["time_emb"]
            and self.arg.transpose == cfg["transpose"]
            and self.arg.steps == cfg["steps"]
            and self.arg.image_size == cfg.get("image_size", self.arg.image_size)
        )
        if not same_config:
            raise ValueError("Params not the same as in checkpoint.")

        try:
            self.model.load_state_dict(ckpt["model"])
            self.optim.load_state_dict(ckpt["optimizer"])
        except RuntimeError as error:
            print("Checkpoint is incompatible with the current model:")
            print(f"  {error}")
            self.prepare_study()
            self.train_loss, self.val_loss = [], []
            return 0, float("inf")

        ema = ckpt.get("ema")
        self.ema = {name: value.to(self.device) for name, value in ema.items()}
        self.ema_step = ckpt.get("ema_step", 0)

        self.train_loss = ckpt.get("train_loss", [])
        self.val_loss = ckpt.get("val_loss", [])

        valid_losses = [loss for loss in self.val_loss if not math.isnan(loss)]
        best_loss = min(valid_losses) if valid_losses else float("inf")
        print(f"Loaded checkpoint: {self.arg.ckpt}")
        return ckpt["epoch"] + 1, best_loss

    def prepare_study(self):
        self.model = UNet(
            in_channels=self.arg.in_ch,
            out_channels=self.arg.in_ch,
            start_channels=self.arg.start_ch,
            depth=self.arg.depth,
            time_emb_dim=self.arg.time_emb,
            use_transpose=self.arg.transpose,
        ).to(self.device)
        self._init_ema()
        self.diffusion = Diffusion(steps=self.arg.steps, device=self.device)
        self.optim = tr.optim.AdamW(self.model.parameters(), lr=self.arg.lr)
        self.loss = tr.nn.MSELoss()

    def _init_ema(self):
        self.ema = {
            name: value.detach().clone()
            for name, value in self.model.state_dict().items()
        }
        self.ema_step = 0

    def _update_ema(self):
        if self.ema is None:
            self._init_ema()

        self.ema_step += 1

        # warm up first epoches
        decay = min(self.ema_decay, (1 + self.ema_step) / (10 + self.ema_step))

        with tr.no_grad():
            for name, value in self.model.state_dict().items():
                ema_value = self.ema[name]
                if value.is_floating_point():
                    ema_value.mul_(decay).add_(value.detach(), alpha=1 - decay)
                else:
                    ema_value.copy_(value)

    @contextmanager
    def _use_ema(self):
        """Подменяет веса модели на EMA на время генерации."""
        if self.ema is None:
            yield
            return

        backup = {
            name: value.detach().clone()
            for name, value in self.model.state_dict().items()
        }
        self.model.load_state_dict(self.ema)
        try:
            yield
        finally:
            self.model.load_state_dict(backup)

    def _noise_loss(self, x0):
        batch_size = x0.size(0)
        t = tr.randint(0, self.diffusion.steps, (batch_size,), device=self.device)
        noise = tr.randn_like(x0)
        x_t = self.diffusion.q_sample(x0, t, noise)
        noise_pred = self.model(x_t, t)
        return self.loss(noise_pred, noise)

    def evaluate(self, dl):
        self.model.eval()
        total_loss, total_samples = 0.0, 0
        with tr.no_grad():
            for x0 in dl:
                x0 = x0.to(self.device)
                err = self._noise_loss(x0)
                total_loss += err.item() * x0.size(0)
                total_samples += x0.size(0)
        return total_loss / total_samples if total_samples else float("nan")

    @tr.no_grad()
    def _estimate_x0(self, x_t, t):
        alpha_prod = Diffusion._extract(self.diffusion.alpha_prod, t, x_t)
        eps = self.model(x_t, t)
        return ((x_t - (1 - alpha_prod).sqrt() * eps) / alpha_prod.sqrt()).clamp(-1, 1)

    @tr.no_grad()
    def _reverse_deterministic(self, x_t, start_t):
        x = x_t
        for step in reversed(range(start_t + 1)):
            t = tr.full((x.size(0),), step, device=self.device, dtype=tr.long)
            beta_t = Diffusion._extract(self.diffusion.beta, t, x)
            alpha_t = Diffusion._extract(self.diffusion.alpha, t, x)
            alpha_prod_t = Diffusion._extract(self.diffusion.alpha_prod, t, x)
            eps = self.model(x, t)
            x = (x - beta_t / (1 - alpha_prod_t).sqrt() * eps) / alpha_t.sqrt()
        return x.clamp(-1, 1)

    @tr.no_grad()
    def reconstruct(self, x0, timestep):
        t = tr.full((x0.size(0),), timestep, device=self.device, dtype=tr.long)
        x_t = self.diffusion.q_sample(x0, t)

        with self._use_ema():
            self.model.eval()
            x0_hat = self._estimate_x0(x_t, t)
            recon = self._reverse_deterministic(x_t, timestep)

        return x_t, x0_hat, recon

    def test(self, examples_amount=16):
        with self._use_ema():
            samples = self.diffusion.sample(
                self.model,
                shape=(examples_amount, self.arg.in_ch, self.arg.image_size, self.arg.image_size),
                device=self.device,
            )
        return RunResults(
            loss=[],
            iou=[],
            examples=samples,
            path=self.arg.path,
            filename="ddpm_samples.png",
        )

    def train(self, dl_train, dl_val=None):
        start_epoch, best_loss = self.try_load_prev_chkpt()
        history = self.val_loss if dl_val is not None else self.train_loss

        for epoch in range(start_epoch, start_epoch + self.arg.epoches):
            self.model.train()
            total_loss, total_samples = 0.0, 0
            for x0 in dl_train:
                x0 = x0.to(self.device)
                self.optim.zero_grad()
                err = self._noise_loss(x0)
                err.backward()
                self.optim.step()
                self._update_ema()
                total_loss += err.item() * x0.size(0)
                total_samples += x0.size(0)

            train_avg = total_loss / total_samples if total_samples else float("nan")
            val_avg = self.evaluate(dl_val) if dl_val is not None else float("nan")

            self.train_loss.append(train_avg)
            self.val_loss.append(val_avg)

            print(f"Epoch {epoch}: train loss = {train_avg:.4f}, val loss = {val_avg:.4f}")

            monitor = val_avg if not math.isnan(val_avg) else train_avg
            if monitor < best_loss:
                best_loss = monitor
                self._save_checkpoint(epoch, "checkpoints/ddpm_best.pt")
                print(f"Best checkpoint saved (loss={monitor:.4f})")

            self._save_checkpoint(epoch, self.arg.ckpt)

            if self.arg.stop_threshold > 0 and len(history) > self.arg.stop_threshold:
                if history[-self.arg.stop_threshold - 1] <= history[-1]:
                    print("Early stopping: no improvement.")
                    break

        return RunResults(
            loss=history,
            iou=[],
            path=self.arg.path,
            filename="ddpm_loss.png",
        )

    def _save_checkpoint(self, epoch, filename):
        directory = os.path.dirname(filename)
        if directory:
            os.makedirs(directory, exist_ok=True)

        tr.save({
            "epoch": epoch,
            "model": self.model.state_dict(),
            "optimizer": self.optim.state_dict(),
            "train_loss": self.train_loss,
            "val_loss": self.val_loss,
            "ema": self.ema,
            "ema_step": self.ema_step,
            "config": {
                "in_channels": self.arg.in_ch,
                "out_channels": self.arg.in_ch,
                "start_channels": self.arg.start_ch,
                "depth": self.arg.depth,
                "time_emb": self.arg.time_emb,
                "transpose": self.arg.transpose,
                "steps": self.arg.steps,
                "image_size": self.arg.image_size,
            },
        }, filename)
