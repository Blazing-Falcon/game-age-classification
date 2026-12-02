"""Frozen feature paths with LoRA adapters and a warm-started linear head."""
import hashlib
import os

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dl.models import BACKBONES  # Importing dl sets TORCH_HOME and HF_HOME to cache/.
from lora.common import DIMS, PE_MODELS


def feature_net(backbone, pretrained=True):
    """The frozen feature path of dl/embed.py: CNN conv base, or the PE-Core vision tower without its text tower."""
    if backbone in PE_MODELS:
        os.environ["HF_HUB_OFFLINE"] = "1"
        import open_clip

        return open_clip.create_model(PE_MODELS[backbone][0], pretrained="meta" if pretrained else None).visual
    from torchvision import models

    model = getattr(models, backbone)(weights=BACKBONES[backbone][0] if pretrained else None)
    return nn.Sequential(*list(model.children())[:-2]) if backbone == "resnet50" else model.features


def head_hash(head):
    return hashlib.sha256(b"".join(np.ascontiguousarray(head[k], dtype=np.float64).tobytes()
                                   for k in ("mean", "scale", "weight", "bias"))).hexdigest()


def load_head(path):
    with np.load(path) as stored:
        return {k: stored[k] for k in ("mean", "scale", "weight", "bias")}


class LoraNet(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        self.pe = backbone in PE_MODELS
        self.backbone = feature_net(backbone)
        dims = DIMS[backbone]
        assert head["mean"].shape == head["scale"].shape == (dims,) and head["weight"].shape == (3, dims)
        self.register_buffer("mean", torch.tensor(head["mean"], dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(head["scale"], dtype=torch.float32))
        self.linear = nn.Linear(dims, 3)
        with torch.no_grad():
            self.linear.weight.copy_(torch.tensor(head["weight"]))
            self.linear.bias.copy_(torch.tensor(head["bias"]))

    def features(self, x):
        if self.pe:
            return F.normalize(self.backbone(x).float(), dim=-1)
        return self.backbone(x).float().mean((2, 3))

    def forward(self, x):
        return self.linear((self.features(x) - self.mean) / self.scale)


def add_lora(model, cfg):
    """Injects LoRA into exactly cfg["target_modules"]; only LoRA A, B and the head's linear layer train."""
    from peft import LoraConfig, inject_adapter_in_model

    targets = list(cfg["target_modules"])
    config = LoraConfig(r=cfg["r"], lora_alpha=cfg["alpha"], lora_dropout=cfg["lora_dropout"],
                        target_modules=targets, bias="none")
    model = inject_adapter_in_model(config, model)
    model.linear.requires_grad_(True)
    wrapped = sorted(n for n, m in model.named_modules() if hasattr(m, "lora_A") and hasattr(m, "base_layer"))
    assert wrapped == sorted(targets), "wrapped modules differ from the target list"
    expected = {f"{t}.lora_{s}.default.weight" for t in targets for s in "AB"} | {"linear.weight", "linear.bias"}
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == expected, f"unexpected trainable parameters: {sorted(trainable ^ expected)[:5]}"
    modules = dict(model.named_modules())
    assert all(float(modules[t].lora_B["default"].weight.detach().abs().max()) == 0 for t in targets), \
        "LoRA B is not zero"
    for name, module in model.named_modules():
        if isinstance(module, nn.Dropout) and ".lora_dropout." not in name:
            assert module.p == 0, f"dropout outside LoRA: {name}"
    return model


def parameter_counts(model):
    lora = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and ".lora_" in n)
    head = sum(p.numel() for p in model.linear.parameters())
    base = sum(p.numel() for n, p in model.backbone.named_parameters() if ".lora_" not in n)
    return {"lora_params": lora, "head_params": head, "trainable_params": lora + head, "backbone_params": base,
            "trainable_share": (lora + head) / base}


def train_mode(model):
    """LoRA dropout trains; BatchNorm keeps its frozen running statistics."""
    model.train()
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def trainable_state(model):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def load_trainable(model, state):
    parameters = dict(model.named_parameters())
    assert set(state) == {n for n, p in parameters.items() if p.requires_grad}, "trainable state keys differ"
    with torch.no_grad():
        for name, value in state.items():
            parameters[name].copy_(value)
