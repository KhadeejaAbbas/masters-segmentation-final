import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class ConvBlock(nn.Sequential):

    def __init__(self, in_channels, out_channels,
                 kernel_size=3, dilation=1):

        padding = dilation * (kernel_size - 1) // 2

        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                padding=padding,
                dilation=dilation,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )


class CBAM(nn.Module):

    def __init__(self, channels, reduction=16):
        super().__init__()

        hidden = max(channels // reduction, 1)

        self.channel_attention = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False)
        )

        self.spatial_attention = nn.Conv2d(
            2, 1, kernel_size=7, padding=3, bias=False
        )

    def forward(self, x):

        avg = F.adaptive_avg_pool2d(x, 1)
        maximum = F.adaptive_max_pool2d(x, 1)

        channel_weights = torch.sigmoid(
            self.channel_attention(avg)
            + self.channel_attention(maximum)
        )

        x = x * channel_weights

        avg = torch.mean(x, dim=1, keepdim=True)
        maximum = torch.amax(x, dim=1, keepdim=True)

        spatial_weights = torch.sigmoid(
            self.spatial_attention(
                torch.cat([avg, maximum], dim=1)
            )
        )

        return x * spatial_weights


class DenseASPP(nn.Module):

    def __init__(self, in_channels, branch_channels=128):
        super().__init__()

        self.branches = nn.ModuleList()

        for index, dilation in enumerate([3, 6, 12, 18]):

            channels = in_channels + index * branch_channels

            self.branches.append(
                nn.Sequential(
                    ConvBlock(channels, 256, kernel_size=1),
                    ConvBlock(
                        256,
                        branch_channels,
                        dilation=dilation
                    )
                )
            )

        self.project = ConvBlock(
            in_channels + 4 * branch_channels,
            256,
            kernel_size=1
        )

    def forward(self, x):

        features = [x]

        for branch in self.branches:
            combined = torch.cat(features, dim=1)
            features.append(branch(combined))

        return self.project(
            torch.cat(features, dim=1)
        )


class DCD(nn.Module):

    def __init__(self, num_classes=3, pretrained=False):
        super().__init__()

        self.encoder = timm.create_model(
            "legacy_xception",
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 4)
        )

        shallow_channels, deep_channels = (
            self.encoder.feature_info.channels()
        )

        self.cbam = CBAM(shallow_channels)

        self.shallow_projection = ConvBlock(
            shallow_channels, 48, kernel_size=1
        )

        self.dense_aspp = DenseASPP(deep_channels)

        self.decoder = nn.Sequential(
            ConvBlock(256 + 48, 256),
            ConvBlock(256, 256),
            nn.Conv2d(256, num_classes, kernel_size=1)
        )

    def forward(self, x):

        original_size = x.shape[-2:]

        shallow, deep = self.encoder(x)

        shallow = self.cbam(shallow)
        shallow = self.shallow_projection(shallow)

        deep = self.dense_aspp(deep)

        deep = F.interpolate(
            deep,
            size=shallow.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        combined = torch.cat(
            [shallow, deep], dim=1
        )

        logits = self.decoder(combined)

        return F.interpolate(
            logits,
            size=original_size,
            mode="bilinear",
            align_corners=False
        )