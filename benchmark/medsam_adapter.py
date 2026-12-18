import json
import numpy as np
import torch

from PIL import Image
from inference.adapters.base import Adapter


class MedSAMAdapter(Adapter):

    def __init__(self, c, device):
        from segment_anything import sam_model_registry

        self.model = sam_model_registry["vit_b"](
            checkpoint=c["checkpoint"]
        ).to(device).eval()

        self.device = device

        with open(c["prompts"]) as file:
            self.boxes = json.load(file)

        self.source = c["prompt_source"]

        if self.source not in [
            "manual_image_only",
            "automatic_image_only"
        ]:
            raise ValueError(
                "Use independent image-only prompts; no test ground truth"
            )

    def prepare(self, path):
        im = Image.open(path).convert("RGB")
        w, h = im.size

        x = np.asarray(
            im.resize((1024, 1024), Image.Resampling.BICUBIC),
            dtype=np.float32
        )

        x = (x - x.min()) / max(x.max() - x.min(), 1e-8)

        boxes = self.boxes[path.name]
        result = []

        for key in ["cardiac", "thorax"]:

            # Handle missing bounding boxes
            if boxes[key] is None:
                result.append(None)
                continue

            b = np.asarray(boxes[key], dtype=np.float32)

            if b.shape != (4,) or not (
                0 <= b[0] < b[2] <= w
                and 0 <= b[1] < b[3] <= h
            ):
                raise ValueError("Invalid box " + path.name)

            scaled_box = b / np.array([w, h, w, h]) * 1024

            box_tensor = torch.as_tensor(
                scaled_box,
                device=self.device,
                dtype=torch.float32
            )[None, None, :]

            result.append(box_tensor)

        image_tensor = torch.from_numpy(
            x.transpose(2, 0, 1)
        ).unsqueeze(0).to(self.device)

        return image_tensor, result, (h, w)

    @torch.inference_mode()
    def forward(self, p):
        x, boxes, _ = p

        if all(box is None for box in boxes):
            return [None, None]

        emb = self.model.image_encoder(x)
        masks = []

        for box in boxes:

            if box is None:
                masks.append(None)
                continue

            sparse, dense = self.model.prompt_encoder(
                points=None,
                boxes=box,
                masks=None
            )

            low, _ = self.model.mask_decoder(
                image_embeddings=emb,
                image_pe=self.model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=dense,
                multimask_output=False
            )

            masks.append(low)

        return masks

    def finish(self, out, p):
        height, width = p[2]
        masks = []

        for x in out:

            if x is None:
                masks.append(
                    np.zeros((height, width), dtype=bool)
                )
                continue

            mask = torch.nn.functional.interpolate(
                x.sigmoid(),
                size=(height, width),
                mode="bilinear",
                align_corners=False
            )[0, 0].detach().cpu().numpy() > 0.5

            masks.append(mask)

        pred = np.zeros((height, width), dtype=np.uint8)

        pred[masks[1]] = 2
        pred[masks[0]] = 1

        return pred

    def metadata(self):
        return {
            "total_parameters": sum(
                p.numel() for p in self.model.parameters()
            ),
            "prompt_source": self.source,
            "overlap_policy": "cardiac priority",
            "missing_prompt_policy": "empty segmentation",
            "prompt_acquisition_in_timing": False
        }