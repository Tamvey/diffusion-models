import torch
import torch.nn as nn 
import math 


class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    # encoding number time via vector of sin and cos of self.dim size
    # using only time as scalar is useless beacause a nubmer of reasons
    def forward(self, time):
        half_dims = self.dim // 2
        # better to log to create high and low F
        max_num = math.log(1e4) 
        one_step = max_num / (half_dims - 1)
        arange = torch.exp(torch.arange(half_dims, device=time.device) * -one_step)
        tmp = time[:, None].float() * arange[None, :]
        return torch.concat((tmp.sin(), tmp.cos()), dim=1)

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, time_emb_dim):
        super().__init__()

        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels) 
        )
        groups = 2 if out_channels % 2 == 0 else 1

        self.convs = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(),
            nn.Conv2d(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(),
        )

    def forward(self, x, t_emb):
        h = self.convs[0](x)
        h = self.convs[1](h)
        h = self.convs[2](h)
        time_emb = self.time_mlp(t_emb)[:, :, None, None]
        h = h + time_emb
        h = self.convs[3](h)
        h = self.convs[4](h)
        h = self.convs[5](h)
        return h



class Down(nn.Module):
    def __init__(self, in_channels, out_channels, time_emb_dim):
        super().__init__()
    
        self.convs = DoubleConv(in_channels, out_channels, time_emb_dim)

        self.max_pooling = nn.MaxPool2d(kernel_size=2)

    def forward(self, x, t_emb):
        conv = self.convs(x, t_emb)
        max_pooling = self.max_pooling(conv)
        return [conv, max_pooling]


class Up(nn.Module):
    def __init__(self, in_channels, out_channels, time_emb_dim, use_transpose: bool = True):
        super().__init__()

        self.ops = nn.ModuleList()
        self.ops.append(
            nn.ConvTranspose2d(in_channels, in_channels, kernel_size=2, stride=2) if use_transpose else nn.Upsample(scale_factor=2, mode="nearest")
        )
        self.ops.append(DoubleConv(2 * in_channels, out_channels, time_emb_dim))

    def forward(self, x, input_tensor, t_emb):
        result = x
        for i, op in enumerate(self.ops):
            if i == 1:
                result = torch.cat([result, input_tensor], dim=1)
                result = op(result, t_emb) 
            else:
                result = op(result)
        return result



class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, start_channels=64, depth=2, time_emb_dim=128, use_transpose=False):
        super().__init__()

        self.start_channels = start_channels
        self.depth = depth 

        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU()
        )

        self.down = nn.ModuleList(
            Down(
                in_channels, 
                self.start_channels,
                time_emb_dim
            ) if i == 0 else 
            Down(
                self.start_channels * 2**(i - 1), 
                self.start_channels * 2**(i),
                time_emb_dim
            ) for i in range(depth)
        )

        self.double_conv =  DoubleConv(
            self.start_channels*2**(self.depth - 1), 
            self.start_channels*2**(self.depth - 1),
            time_emb_dim
        )

        self.up = nn.ModuleList()
        for i in range(depth - 1, -1, -1):
            if i != 0:
                self.up.append(Up(in_channels=self.start_channels*2**(i),
                    out_channels=self.start_channels*2**(i - 1),
                    time_emb_dim=time_emb_dim,
                    use_transpose=use_transpose)) 
            else:
                self.up.append(Up(in_channels=self.start_channels,
                    out_channels=self.start_channels,
                    time_emb_dim=time_emb_dim,
                    use_transpose=use_transpose))

        self.out_conv = nn.Conv2d(self.start_channels, out_channels, kernel_size=1)

    def forward(self, x, t):
        t_emb = self.time_mlp(t)

        results = [[None, x]]
        for down in self.down:
            results.append(
                down(results[-1][1], t_emb)
            )
        results.pop(0)

        to_return = self.double_conv(results[-1][1], t_emb)

        for i, up in enumerate(self.up):
            to_return = up(to_return, results[self.depth - 1 - i][0], t_emb)

        return self.out_conv(to_return)
