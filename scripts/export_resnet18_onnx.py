from pathlib import Path
import numpy as np
import torch
from torchvision import models

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "models" / "resnet18_features.onnx"


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval()

    dummy = torch.randn(2, 3, 224, 224, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(OUT_PATH),
        input_names=["images"],
        output_names=["embeddings"],
        dynamic_axes={"images": {0: "batch"}, "embeddings": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    print(f"Exported ONNX model to {OUT_PATH} ({OUT_PATH.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
