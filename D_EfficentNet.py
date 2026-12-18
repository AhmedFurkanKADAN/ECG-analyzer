import torch


class SEModule(torch.nn.Module):

  def __init__(self, in_channel, ratio=4):
    super(SEModule, self).__init__()
    hidden = max(8, in_channel // ratio)
    self.avepool = torch.nn.AdaptiveAvgPool1d(1)
    self.linear1 = torch.nn.Linear(in_channel, hidden)
    self.linear2 = torch.nn.Linear(hidden, in_channel)
    self.Hardsigmoid = torch.nn.Hardsigmoid(inplace=True)
    self.Relu = torch.nn.ReLU(inplace=True)

  def forward(self, input):
    b, c, _ = input.shape
    x = self.avepool(input).view(b, c)
    x = self.Relu(self.linear1(x))
    x = self.Hardsigmoid(self.linear2(x)).view(b, c, 1)
    return input * x


class MBConvBlock(torch.nn.Module):

  def __init__(
      self,
      in_channels,
      out_channels,
      expand_ratio,
      kernel_size,
      stride,
      se_ratio=4,
  ):
    super(MBConvBlock, self).__init__()
    expanded_channels = int(in_channels * expand_ratio)

    self.expand_conv = torch.nn.Conv1d(
        in_channels,
        expanded_channels,
        kernel_size=1,
        stride=1,
        padding=0,
        bias=False,
    )
    self.bn1 = torch.nn.BatchNorm1d(expanded_channels)

    self.depthwise_conv = torch.nn.Conv1d(
        expanded_channels,
        expanded_channels,
        kernel_size=kernel_size,
        stride=stride,
        padding=kernel_size // 2,
        groups=expanded_channels,
        bias=False,
    )
    self.bn2 = torch.nn.BatchNorm1d(expanded_channels)

    self.se = SEModule(expanded_channels, se_ratio)

    self.linear_bottleneck = torch.nn.Conv1d(
        expanded_channels,
        out_channels,
        kernel_size=1,
        stride=1,
        padding=0,
        bias=False,
    )
    self.bn3 = torch.nn.BatchNorm1d(out_channels)

    self.use_skip_connection = (stride == 1) and (in_channels == out_channels)
    self.leakyrelu = torch.nn.LeakyReLU(0.02, inplace=True)

  def forward(self, x):
    identity = x
    x = self.leakyrelu(self.bn1(self.expand_conv(x)))
    x = self.leakyrelu(self.bn2(self.depthwise_conv(x)))
    x = self.se(x)
    x = self.bn3(self.linear_bottleneck(x))

    if self.use_skip_connection:
      x = identity + x
    return x


class EfficientNetB0(torch.nn.Module):

  def __init__(self, in_channels=12, classes=11):
    super(EfficientNetB0, self).__init__()

    self.stem = torch.nn.Sequential(
        torch.nn.Conv1d(
            in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False
        ),
        torch.nn.BatchNorm1d(32),
        torch.nn.LeakyReLU(0.02, inplace=True),
    )

    self.blocks = torch.nn.Sequential(
        MBConvBlock(32, 16, 1, 3, 1),
        MBConvBlock(16, 24, 6, 3, 2),
        MBConvBlock(24, 24, 6, 3, 1),
        MBConvBlock(24, 40, 6, 5, 2),
        MBConvBlock(40, 40, 6, 5, 1),
        MBConvBlock(40, 80, 6, 3, 2),
        MBConvBlock(80, 80, 6, 3, 1),
        MBConvBlock(80, 80, 6, 3, 1),
        MBConvBlock(80, 112, 6, 5, 1),
        MBConvBlock(112, 112, 6, 5, 1),
        MBConvBlock(112, 112, 6, 5, 1),
        MBConvBlock(112, 192, 6, 5, 2),
        MBConvBlock(192, 192, 6, 5, 1),
        MBConvBlock(192, 192, 6, 5, 1),
        MBConvBlock(192, 192, 6, 5, 1),
        MBConvBlock(192, 320, 6, 3, 1),
    )

    self.head = torch.nn.Sequential(
        torch.nn.Conv1d(
            320, 1280, kernel_size=1, stride=1, padding=0, bias=False
        ),
        torch.nn.BatchNorm1d(1280),
        torch.nn.LeakyReLU(0.02, inplace=True),
    )

    self.avg_pool = torch.nn.AdaptiveAvgPool1d(1)
    self.dropout = torch.nn.Dropout(0.25)
    self.fc = torch.nn.Linear(1280, classes)

  def forward(self, x):
    x = self.stem(x)
    x = self.blocks(x)
    x = self.head(x)
    x = self.avg_pool(x)
    x = x.view(x.size(0), -1)
    x = self.dropout(x)
    return self.fc(x)


if __name__ == "__main__":
  model = EfficientNetB0(in_channels=12, classes=11)
  input_tensor = torch.randn(1, 12, 5000)
  output = model(input_tensor)
  print(f"Çıkış Boyutu: {output.shape}")