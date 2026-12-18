import numpy as np
from PIL import Image
from pathlib import Path
from inference.adapters.base import Adapter
from benchmark.nnunet import environment
class NNUNetAdapter(Adapter):
    def __init__(self,c,device):
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        env=environment(c)
        folder=Path(env['nnUNet_results'])/c['dataset']/(c.get('trainer','nnUNetTrainer')+'__nnUNetPlans__2d')
        self.p=nnUNetPredictor(device=device,perform_everything_on_device=device.type=='cuda',use_mirroring=False,verbose=False,allow_tqdm=False)
        self.p.initialize_from_trained_model_folder(str(folder),use_folds=(0,),checkpoint_name=c.get('checkpoint_name','checkpoint_best.pth'))
    def prepare(self,path):
        x=np.asarray(Image.open(path).convert('RGB'),dtype=np.float32).transpose(2,0,1)[:,None,:,:]
        return x, {'spacing':[999.,1.,1.]}
    def forward(self,p):
        return self.p.predict_single_npy_array(p[0],p[1],None,None,False)
    def finish(self,out,p): return np.asarray(out).reshape(p[0].shape[-2:]).astype(np.uint8)
    def metadata(self): return {'total_parameters':sum(x.numel() for x in self.p.network.parameters()),'forward_scope':'native predict_single_npy_array includes internal preprocessing/postprocessing'}
