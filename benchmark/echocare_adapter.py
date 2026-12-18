import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from benchmark.echocare_model import EchoCare
from inference.adapters.base import Adapter

class EchoCareAdapter(Adapter):
    def __init__(self, config, device):
        self.device=device
        self.model=EchoCare().to(device)
        self.model.load_state_dict(torch.load(config['checkpoint'],map_location='cpu',weights_only=True))
        self.model.eval()
    def prepare(self,path):
        im=Image.open(path).convert('L')
        w,h=im.size
        x=torch.from_numpy(np.array(im.resize((256,256),Image.Resampling.BILINEAR),dtype=np.float32))[None,None]/255
        return x.to(self.device),h,w
    def forward(self,prepared):
        return self.model(prepared[0])
    def finish(self,output,prepared):
        return F.interpolate(output,size=prepared[1:],mode='bilinear',align_corners=False).argmax(1)[0].cpu().numpy().astype(np.uint8)
    def metadata(self):
        return {'parameters':sum(p.numel() for p in self.model.parameters()),'trainable_parameters':sum(p.numel() for p in self.model.parameters() if p.requires_grad),'image_size':256,'precision':'float32','batch_size':1}
