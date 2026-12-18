import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image
from benchmark.dcd import DCD
from inference.adapters.base import Adapter


class DCDAdapter(Adapter):

    def __init__(self, c, device):

        self.device = device
        self.size = c.get("image_size", 512)

        self.model = DCD(
            num_classes=3,
            pretrained=False
        ).to(device)

        checkpoint = torch.load(
            c["checkpoint"],
            map_location=device,
            weights_only=True
        )

        self.model.load_state_dict(checkpoint)
        self.model.eval()

    def prepare(self, path):

        image = Image.open(path).convert("RGB")

        width, height = image.size

        image = image.resize(
            (self.size, self.size),
            Image.Resampling.BILINEAR
        )

        image = np.array(
            image, dtype=np.float32
        ) / 255.0

        tensor = torch.from_numpy(
            image.transpose(2, 0, 1)
        ).unsqueeze(0).to(self.device)

        return tensor, (height, width)

    @torch.inference_mode()
    def forward(self, prepared):

        tensor, _ = prepared

        return self.model(tensor)

    def finish(self, output, prepared):

        _, original_size = prepared

        output = F.interpolate(
            output,
            size=original_size,
            mode="bilinear",
            align_corners=False
        )

        return (
            output.argmax(dim=1)[0]
            .cpu()
            .numpy()
            .astype(np.uint8)
        )

    def metadata(self):

        return {
            "total_parameters": sum(
                p.numel()
                for p in self.model.parameters()
            ),
            "image_size": self.size,
            "backbone": "legacy_xception",
            "implementation": "DCD paper-based adaptation"
        }