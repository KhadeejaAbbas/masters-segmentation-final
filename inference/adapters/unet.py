import numpy as np
from PIL import Image
import torch
from unet import UNet
from inference.unet_inference import load_checkpoint, model_parameter_count
from .base import Adapter

class UNetAdapter(Adapter):
    def __init__(self, config, device):
        self.device = device
        self.scale = float(config.get('scale', .5))
        self.bilinear = config.get('bilinear', False)
        if not 0 < self.scale <= 1: raise ValueError('Invalid scale')
        self.model = UNet(n_channels=3,n_classes=3,bilinear=self.bilinear).to(device)
        state,_ = load_checkpoint(config['checkpoint'],device)
        self.model.load_state_dict(state)
        self.model.eval()
    def prepare(self,path):
        with Image.open(path) as im: image=im.convert('RGB')
        w,h=image.size; sw,sh=max(1,int(w*self.scale)),max(1,int(h*self.scale))
        x=np.asarray(image.resize((sw,sh),Image.Resampling.BILINEAR),dtype=np.float32).transpose(2,0,1)/255
        x=np.pad(x,((0,0),(0,(-sh)%16),(0,(-sw)%16)))
        return torch.from_numpy(x).unsqueeze(0).to(self.device),(sh,sw),(w,h)
    def forward(self,prepared): return self.model(prepared[0])
    def finish(self,output,prepared):
        _,shape,size=prepared
        mask=output[...,:shape[0],:shape[1]].argmax(1)[0].cpu().numpy().astype(np.uint8)
        return np.asarray(Image.fromarray(mask).resize(size,Image.Resampling.NEAREST))
    def metadata(self):
        total,trainable=model_parameter_count(self.model)
        return dict(total_parameters=total,trainable_parameters=trainable,scale=self.scale,bilinear=self.bilinear,precision='float32',batch_size=1)
