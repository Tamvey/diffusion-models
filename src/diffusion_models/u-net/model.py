from .unet import UNet
from .utils import RunResults

import torch as tr 
    
class Model:
    def __init__(self, arg, device=None):
        self.device = device or tr.device("cuda" if tr.cuda.is_available() else "cpu")
        self.arg = arg
        self.model = None
        self.optim = None
        self.loss = None
        self.val_loss, self.val_iou = [], []

    def try_load_prev_chkpt(self):
        try:
            ckpt = tr.load(self.arg.ckpt, map_location=self.device)
        except Exception:
            print(f"Checkpoint {self.arg.ckpt} not found. Start from beginning.")
            return 0, float("inf")
        
        cfg = ckpt["config"]
        if (self.arg.in_ch != cfg["in_channels"] or
            self.arg.out_ch != cfg["out_channels"] or
            self.arg.start_ch != cfg["start_channels"] or
            self.arg.depth != cfg["depth"] or
            self.arg.transpose != cfg["transpose"]):
            raise ValueError("Params not the same as in checkpoint.")
        
        self.model.load_state_dict(ckpt["model"])
        self.optim.load_state_dict(ckpt["optimizer"])
        self.val_loss = ckpt["loss"]
        self.val_iou = ckpt["iou"]

        print(f"Loaded checkpoint: {self.arg.ckpt}")
        return ckpt["epoch"] + 1, ckpt["loss"][-1]

    def prepare_study(self) -> None:
        self.model = UNet(
            in_channels=self.arg.in_ch,
            out_channels=self.arg.out_ch,
            start_channels=self.arg.start_ch,
            depth=self.arg.depth,
            use_transpose=self.arg.transpose,
        ).to(self.device)
        self.optim = tr.optim.AdamW(params=self.model.parameters())
        self.loss = tr.nn.CrossEntropyLoss()

    def test(self, dl, examples_amount=0):
        self.model.eval() 
        total_loss = 0.0
        total_samples = 0
        total_iou = 0
        examples = []
        with tr.no_grad():
            for x, y in dl:
                x = x.to(self.device)
                y = y.to(self.device)
                pred = self.model(x)
                err = self.loss(pred, y)

                batch_size = x.size(0)

                total_loss += err.item() * batch_size
                total_samples += batch_size

                total_iou += self.count_iou(pred, y) * batch_size

                preds = tr.unbind(pred, dim=0)
                ys = tr.unbind(y, dim=0)
                for pred, ys in zip(preds, ys):
                    if len(examples) < examples_amount:
                        examples.append((pred, ys))

        avg_loss = total_loss / total_samples
        avg_iou = total_iou / total_samples
        return RunResults(
            loss=avg_loss, 
            iou=avg_iou,
            examples=examples,
            path=self.arg.path,
            filename="examples.png"
        )
    
    def train(self, dl_train, dl_val) -> RunResults:
        start_epoch, best_loss = self.try_load_prev_chkpt() 

        for epoch in range(start_epoch, start_epoch + self.arg.epoches):
            self.model.train()
            total_loss = 0.0
            total_samples = 0
            for x, y in dl_train:
                x = x.to(self.device)
                y = y.to(self.device)
                self.optim.zero_grad()
                pred = self.model(x)
                err = self.loss(pred, y)
                err.backward()
                self.optim.step()
                total_loss += err.item() * x.size(0)
                total_samples += x.size(0)
            

            val_res = self.test(dl_val)
            avg_loss = val_res.loss
            avg_iou = val_res.iou
            print(f"Epoch {epoch}: avg loss = {avg_loss:.4f}, IoU: {avg_iou}\n")

            self.val_loss += [avg_loss]
            self.val_iou += [avg_iou]

            if self.arg.stop_threshold < len(self.val_loss) and self.val_loss[-self.arg.stop_threshold] < self.val_loss[-1]:
                break

            if avg_loss < best_loss:
                best_loss = avg_loss
                self._save_checkpoint(epoch)
                print(f"Checkpoint saved (loss={avg_loss:.4f})")
        return RunResults(
            loss=self.val_loss, 
            iou=self.val_iou,
            path=self.arg.path,
            filename="val_results.png"
        )

    def count_iou(self, pred, y, num_classes=3):
        pred_labels = tr.argmax(pred, dim=1)  # [N, H, W]
        
        ious = []
        for cls in range(num_classes):
            pred_mask = (pred_labels == cls)  
            true_mask = (y == cls)
            
            intersection = (pred_mask & true_mask).sum().item()  
            union = (pred_mask | true_mask).sum().item()          
            
            if union == 0:
                continue 
            ious.append(intersection / union)
        
        return sum(ious) / len(ious) if ious else 0.0

    def _save_checkpoint(self, epoch):
        import os
        os.makedirs("checkpoints", exist_ok=True)
        tr.save({
            "epoch": epoch,
            "model": self.model.state_dict(),
            "optimizer": self.optim.state_dict(),
            "loss": self.val_loss,
            "iou": self.val_iou,
            "config": {
                "in_channels": self.arg.in_ch,
                "out_channels": self.arg.out_ch,
                "start_channels": self.arg.start_ch,
                "depth": self.arg.depth,
                "transpose": self.arg.transpose,
            },
        }, "checkpoints/unet_last.pt")