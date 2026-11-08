import torch
import torch.nn as nn 


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.convs = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.BatchNorm2d(num_features=out_channels),
            nn.Conv2d(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),
            nn.BatchNorm2d(num_features=out_channels)
        )

    def forward(self, x):
        return self.convs(x)


class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
    
        self.convs = DoubleConv(in_channels, out_channels)

        self.max_pooling = nn.MaxPool2d(kernel_size=2)

    def forward(self, x):
        conv = self.convs(x)
        max_pooling = self.max_pooling(conv)
        return [conv, max_pooling]


class Up(nn.Module):
    def __init__(self, in_channels, out_channels, use_transpose: bool = True):
        super().__init__()

        self.ops = nn.ModuleList()
        self.ops.append(
            nn.ConvTranspose2d(in_channels, in_channels, kernel_size=2, stride=2) if use_transpose else nn.Upsample(scale_factor=2, mode="nearest")
        )
        self.ops.append(DoubleConv(2 * in_channels, out_channels))

    def forward(self, x, input_tensor):
        result = x
        for i, op in enumerate(self.ops):
            if i == 1:
                result = torch.cat([result, input_tensor], dim=1)
            result = op(result)
        return result



class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=2, start_channels=64, depth=2, use_transpose=False):
        super().__init__()

        self.start_channels = start_channels
        self.depth = depth 

        self.down = nn.ModuleList(
            Down(
                in_channels, 
                self.start_channels
            ) if i == 0 else 
            Down(
                self.start_channels * 2**(i - 1), 
                self.start_channels * 2**(i)
            ) for i in range(depth)
        )

        self.double_conv =  DoubleConv(
            self.start_channels*2**(self.depth - 1), 
            self.start_channels*2**(self.depth - 1)
        )

        self.up = nn.ModuleList()
        for i in range(depth - 1, -1, -1):
            if i != 0:
                self.up.append(Up(in_channels=self.start_channels*2**(i),
                    out_channels=self.start_channels*2**(i - 1),
                    use_transpose=use_transpose)) 
            else:
                self.up.append(Up(in_channels=self.start_channels,
                    out_channels=out_channels,
                    use_transpose=use_transpose))

    def forward(self, x):
        results = [[None, x]]
        for down in self.down:
            results.append(
                down(results[-1][1])
            )
        results.pop(0)

        to_return = self.double_conv(results[-1][1])

        for i, up in enumerate(self.up):
            to_return = up(to_return, results[self.depth - 1 - i][0])

        return to_return