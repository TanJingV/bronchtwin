"""Latest-frame-only U-Net worker using the standalone visual servo's recipe."""
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import threading
import time
import cv2
import numpy as np


@dataclass
class SegmentationObservation:
    sequence: int
    captured_at: float
    image: np.ndarray
    mask: np.ndarray
    centers: np.ndarray


def opening_centroids(probability):
    mask=np.uint8(np.asarray(probability)>.05)*255
    count,_,stats,centers=cv2.connectedComponentsWithStats(mask,connectivity=8)
    keep=[i for i in range(1,count) if stats[i,cv2.CC_STAT_AREA]>=20]
    h,w=mask.shape
    return mask,np.asarray(centers[keep],float).reshape(-1,2)/[w,h]


class EndoscopeSegmenter(threading.Thread):
    def __init__(self,camera):
        super().__init__(daemon=True,name='sync-endoscope-segmentation')
        self.camera=camera; self.stop_event=threading.Event(); self.latest=None; self.error=None
        self.status='正在加载内窥镜分割模型'

    def run(self):
        try:
            import torch
            from torchvision import transforms
            from PIL import Image
            root=Path(__file__).resolve().parents[1]
            spec=importlib.util.spec_from_file_location('sync_legacy_unet',root/'legacy_segmentation/unet.py')
            module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
            device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model=module.Unet(3,1)
            model.load_state_dict(torch.load(root/'models/legacy_unet/1205weights_49.pth',map_location=device,weights_only=True))
            model.to(device).eval()
            transform=transforms.Compose([transforms.ToTensor(),transforms.Resize((400,400)),
                                           transforms.Normalize([.5]*3,[.5]*3)])
            previous=None; self.status='内窥镜分割已启动'
            while not self.stop_event.is_set():
                started=time.monotonic(); sample=self.camera.latest
                if sample is None or sample[0]==previous:
                    self.stop_event.wait(.01); continue
                sequence,captured,image=sample; previous=sequence
                tensor=transform(Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))).unsqueeze(0).to(device)
                with torch.inference_mode():
                    probability=torch.sigmoid(model(tensor))[0,0].cpu().numpy()
                mask,centers=opening_centroids(probability)
                self.latest=SegmentationObservation(sequence,captured,image,mask,centers)
                self.stop_event.wait(max(0.,.05-(time.monotonic()-started)))
        except Exception as exc:
            self.error=f'内窥镜分割失败：{exc}'

    def close(self):
        self.stop_event.set()
        if self.ident is not None:
            self.join(timeout=1.)
