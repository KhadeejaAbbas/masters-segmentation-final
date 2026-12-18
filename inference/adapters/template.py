from .base import Adapter

class NewModelAdapter(Adapter):
    def __init__(self, config, device):
        raise NotImplementedError('Load model/checkpoint and set evaluation mode')
    def prepare(self,path):
        raise NotImplementedError('Decode image and apply model-specific preprocessing')
    def forward(self,prepared):
        raise NotImplementedError('Run model')
    def finish(self,output,prepared):
        raise NotImplementedError('Return original-size integer mask with canonical labels 0,1,2')
