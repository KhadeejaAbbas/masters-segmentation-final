import sys
from pathlib import Path
import torch
from torch import nn

REPO = Path('external/FETUS-Challenge-ISBI2026/FETUS2026_Final_Baseline').resolve()
sys.path.insert(0, str(REPO))
from model.Echocare import SwinUNETR_Seg

class EchoCare(nn.Module):
    def __init__(self, pretrained=None):
        super().__init__()
        self.in_adapter = nn.Conv2d(1, 3, 1, bias=False)
        nn.init.ones_(self.in_adapter.weight)
        self.seg_net = SwinUNETR_Seg(3, ssl_checkpoint=pretrained)
        self.dropout = nn.Dropout2d(0.5)

    def forward(self, x, need_fp=False):
        features = self.seg_net.encode(self.in_adapter(x))
        if need_fp:
            features = [torch.cat([f, self.dropout(f)], dim=0) for f in features]
        logits = self.seg_net.decode(*features)
        return logits.chunk(2) if need_fp else logits
