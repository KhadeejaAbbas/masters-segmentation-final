import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet50


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                         nn.InstanceNorm2d(cout, affine=True), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                         nn.InstanceNorm2d(cout, affine=True), nn.ReLU(inplace=True))


class Up(nn.Module):
    def __init__(self, cin, skip, cout):
        super().__init__()
        self.up = nn.ConvTranspose2d(cin, cout, 2, stride=2)
        self.fuse = block(cout + skip, cout)

    def forward(self, x, skip):
        return self.fuse(torch.cat((self.up(x), skip), dim=1))


class Hybrid(nn.Module):
    def __init__(self, pretrained=None):
        super().__init__()
        self.adapter = nn.Conv2d(1, 3, 1, bias=False)
        nn.init.ones_(self.adapter.weight)
        self.encoder = resnet50(weights=None)
        if pretrained:
            self.encoder.load_state_dict(torch.load(pretrained, map_location='cpu', weights_only=True))
        self.encoder.fc = nn.Identity()
        self.full = block(3, 32)
        self.up4 = Up(2048, 1024, 512)
        self.up3 = Up(512, 512, 256)
        self.up2 = Up(256, 256, 128)
        self.up1 = Up(128, 64, 64)
        self.boundary = nn.Sequential(nn.Conv2d(64,32,3,padding=1), nn.ReLU(), nn.Conv2d(32,1,1))
        self.up0 = Up(65,32,32)
        self.head = nn.Conv2d(32,3,1)
        self.aux = nn.ModuleList(nn.Conv2d(c,3,1) for c in (64,128,256,512))

    def encode(self, x):
        x = self.adapter(x)
        e = self.encoder
        a = self.full(x)
        b = e.relu(e.bn1(e.conv1(x)))
        c = e.layer1(e.maxpool(b))
        d = e.layer2(c)
        f = e.layer3(d)
        g = e.layer4(f)
        return a,b,c,d,f,g

    def decode(self, features, auxiliary=False):
        a,b,c,d,f,g = features
        h4 = self.up4(g,f)
        h3 = self.up3(h4,d)
        h2 = self.up2(h3,c)
        h1 = self.up1(h2,b)
        edge = self.boundary(h1)
        logits = self.head(self.up0(torch.cat((h1,edge.sigmoid()),1),a))
        if auxiliary:
            return logits, [head(h) for head,h in zip(self.aux,(h1,h2,h3,h4))], edge
        return logits

    def forward(self,x,need_fp=False,auxiliary=False):
        features = self.encode(x)
        if need_fp:
            return self.decode(features), self.decode(tuple(F.dropout2d(f,.5,training=True) for f in features))
        return self.decode(features,auxiliary)
