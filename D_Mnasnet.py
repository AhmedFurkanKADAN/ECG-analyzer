import torch


class SE_block(torch.nn.Module):

  def __init__(self, in_channel, ratio=4):
    super(SE_block, self).__init__()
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


class conv(torch.nn.Module):

  def __init__(
      self,
      in_channels,
      out_channels,
      keral,
      stride=1,
      groups=1,
      use_activation=True,
  ):
    super().__init__()
    self.use_activation = use_activation
    padding = keral // 2
    self.conv = torch.nn.Conv1d(
        in_channels,
        out_channels,
        keral,
        stride,
        padding,
        groups=groups,
        bias=False,
    )
    self.bn = torch.nn.BatchNorm1d(out_channels)
    self.activation = torch.nn.ReLU(inplace=True)

  def forward(self, x):
    x = self.bn(self.conv(x))
    if self.use_activation:
      x = self.activation(x)
    return x


class SepConv(torch.nn.Module):

  def __init__(self, in_channels, out_channels, stride):
    super().__init__()
    self.conv = conv(
        in_channels,
        in_channels,
        3,
        stride,
        groups=in_channels,
        use_activation=True,
    )
    self.conv1 = conv(in_channels, out_channels, 1, use_activation=False)

  def forward(self, x):
    return self.conv1(self.conv(x))


class MBConv(torch.nn.Module):

  def __init__(
      self, in_channels, out_channels, keral, stride, t=3, use_attention=False
  ):
    super().__init__()
    self.use_attention = use_attention
    expanded_channels = in_channels * t
    self.conv = conv(in_channels, expanded_channels, 1)
    self.conv1 = conv(
        expanded_channels,
        expanded_channels,
        keral,
        stride=stride,
        groups=expanded_channels,
    )
    self.attention = SE_block(expanded_channels) if use_attention else None
    self.conv2 = conv(expanded_channels, out_channels, 1, use_activation=False)

  def forward(self, x):
    x = self.conv1(self.conv(x))
    if self.attention is not None:
      x = self.attention(x)
    return self.conv2(x)


class MnasNetA1(torch.nn.Module):

  def __init__(self, in_channels=12, classes=11):
    super().__init__()
    self.features = torch.nn.Sequential(
        conv(in_channels, 32, 3, stride=2, use_activation=True),
        SepConv(32, 16, 1),
        MBConv(16, 24, 3, 2, 6),
        MBConv(24, 24, 3, 1, 6),
        MBConv(24, 40, 5, 2, 3, use_attention=True),
        MBConv(40, 40, 5, 1, 3, use_attention=True),
        MBConv(40, 80, 3, 2, 6),
        MBConv(80, 80, 3, 1, 6),
        MBConv(80, 80, 3, 1, 6),
        MBConv(80, 112, 3, 1, 6, use_attention=True),
        MBConv(112, 112, 3, 1, 6, use_attention=True),
        MBConv(112, 160, 5, 2, 6, use_attention=True),
        MBConv(160, 160, 5, 1, 6, use_attention=True),
        MBConv(160, 320, 3, 1, 6),
        torch.nn.AdaptiveAvgPool1d(1),
    )
    self.classifier = torch.nn.Sequential(
        torch.nn.Flatten(),
        torch.nn.Linear(320, 1024),
        torch.nn.ReLU(inplace=True),
        torch.nn.Dropout(0.25),
        torch.nn.Linear(1024, classes),
    )

  def forward(self, x):
    return self.classifier(self.features(x))


if __name__ == "__main__":
  model = MnasNetA1(in_channels=12, classes=11)
  input_tensor = torch.randn(1, 12, 5000)
  output = model(input_tensor)
  print(f"MnasNet Çıkış Boyutu: {output.size()}")