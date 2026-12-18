import torch


class conv(torch.nn.Module):

  def __init__(
      self, in_channels, out_channels, keral, stride=1, groups=1, activation=None
  ):
    super().__init__()
    padding = keral // 2
    self.use_activation = activation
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

    if self.use_activation == "Relu":
      self.activation = torch.nn.ReLU(inplace=True)
    elif self.use_activation == "H_swish":
      self.activation = torch.nn.Hardswish(inplace=True)

  def forward(self, x):
    x = self.bn(self.conv(x))
    if self.use_activation is not None:
      x = self.activation(x)
    return x


class SE_block(torch.nn.Module):

  def __init__(self, in_channel, ratio=4):
    super(SE_block, self).__init__()
    hidden = max(8, in_channel // ratio)
    self.avepool = torch.nn.AdaptiveAvgPool1d(1)
    self.fc = torch.nn.Sequential(
        torch.nn.Linear(in_channel, hidden),
        torch.nn.ReLU(inplace=True),
        torch.nn.Linear(hidden, in_channel),
        torch.nn.Hardsigmoid(inplace=True),
    )

  def forward(self, input):
    b, c, _ = input.shape
    x = self.avepool(input).view(b, c)
    x = self.fc(x).view(b, c, 1)
    return input * x


class bottleneck(torch.nn.Module):

  def __init__(
      self,
      in_channels,
      keral_size,
      expansion_size,
      out_channels,
      use_attention=False,
      activation="Relu",
      stride=1,
  ):
    super().__init__()
    self.stride = stride
    self.in_channels = in_channels
    self.out_channels = out_channels
    self.use_attention = use_attention

    self.conv = conv(in_channels, expansion_size, 1, activation=activation)
    self.conv1 = conv(
        expansion_size,
        expansion_size,
        keral_size,
        stride=stride,
        groups=expansion_size,
        activation=activation,
    )
    self.attention = SE_block(expansion_size) if use_attention else None
    self.conv2 = conv(expansion_size, out_channels, 1, activation=None)

  def forward(self, x):
    identity = x
    x1 = self.conv1(self.conv(x))
    if self.attention is not None:
      x1 = self.attention(x1)
    x1 = self.conv2(x1)

    if self.stride == 1 and self.in_channels == self.out_channels:
      x1 += identity
    return x1


class MobileNetV3_small(torch.nn.Module):

  def __init__(self, in_channels=12, classes=11):
    super().__init__()
    self.features = torch.nn.Sequential(
        conv(in_channels, 16, 3, 2, activation="H_swish"),
        bottleneck(16, 3, 16, 16, True, "Relu", 2),
        bottleneck(16, 3, 72, 24, False, "Relu", 2),
        bottleneck(24, 3, 88, 24, False, "Relu", 1),
        bottleneck(24, 5, 96, 40, True, "H_swish", 2),
        bottleneck(40, 5, 240, 40, True, "H_swish", 1),
        bottleneck(40, 5, 240, 40, True, "H_swish", 1),
        bottleneck(40, 5, 120, 48, True, "H_swish", 1),
        bottleneck(48, 5, 144, 48, True, "H_swish", 1),
        bottleneck(48, 5, 288, 96, True, "H_swish", 2),
        bottleneck(96, 5, 576, 96, True, "H_swish", 1),
        bottleneck(96, 5, 576, 96, True, "H_swish", 1),
        conv(96, 576, 1, 1, activation="H_swish"),
        torch.nn.AdaptiveAvgPool1d(1),
    )
    self.classifier = torch.nn.Sequential(
        torch.nn.Linear(576, 1024),
        torch.nn.Hardswish(inplace=True),
        torch.nn.Dropout(0.3),
        torch.nn.Linear(1024, classes),
    )

  def forward(self, x):
    x = self.features(x)
    x = x.view(x.size(0), -1)
    return self.classifier(x)


if __name__ == "__main__":
  model = MobileNetV3_small(in_channels=12, classes=11)
  sample_input = torch.randn(1, 12, 5000)
  print(model(sample_input).shape)