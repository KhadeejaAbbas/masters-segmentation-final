import torch.nn.functional as F
from unet import UNet


class UniMatchUNet(UNet):
    def forward(self, x, feature_perturbation=False):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        if feature_perturbation:
            x5 = F.dropout2d(x5, p=0.5, training=True)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)
