from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vptnet_model import load_vptnet_checkpoint


def main():
    checkpoint = ROOT / "models" / "mymod_e6_7641.pt"
    model = load_vptnet_checkpoint(checkpoint)
    params = sum(p.numel() for p in model.parameters())
    sample = torch.zeros(1, 15, 120, 640)
    with torch.no_grad():
        output = model(sample)
    print(f"Loaded VPT-Net checkpoint: {checkpoint}")
    print(f"Parameters: {params}")
    print(f"Smoke output shape: {tuple(output.shape)}")
    assert tuple(output.shape) == (1, 88)


if __name__ == "__main__":
    main()
