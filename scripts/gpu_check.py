"""Validate the restored runtime without loading model weights."""

import json
import sys
from importlib.metadata import version


EXPECTED = {
    "torch": "2.8.0+cu128",
    "torchvision": "0.23.0+cu128",
    "transformers": "4.57.3",
    "tokenizers": "0.22.1",
    "accelerate": "1.11.0",
    "safetensors": "0.8.0",
    "huggingface-hub": "0.34.4",
    "numpy": "2.2.6",
    "scipy": "1.15.3",
    "pillow": "12.3.0",
}


def validate(installed, cuda, python_version, available):
    if installed != EXPECTED or cuda != "12.8" or python_version != (3, 10, 12) or not available:
        raise ValueError("GPU environment differs from the pinned release")


def main():
    import torch
    import torchvision
    import transformers

    if not all(hasattr(transformers, k) for k in ("AutoProcessor", "Qwen3VLForConditionalGeneration")):
        raise ValueError("Required Qwen3-VL interfaces unavailable")
    installed = {k: version(k) for k in EXPECTED}
    installed.update(torch=str(torch.__version__), torchvision=str(torchvision.__version__))
    validate(installed, torch.version.cuda, sys.version_info[:3], torch.cuda.is_available())
    print(
        json.dumps(
            dict(
                python=sys.version.split()[0],
                cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0),
                packages=installed,
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
