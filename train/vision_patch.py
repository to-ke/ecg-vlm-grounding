"""Evaluate frozen, nonoverlapping Qwen vision patches as a linear projection."""
from types import MethodType

import torch
import torch.nn.functional as F

def optimize_vision(model,*,allow_other_projection=False):
    patches = [module for name,module in model.named_modules() if name.endswith('.visual.patch_embed')]
    if len(patches) != 1:
        raise ValueError('Expected one visual patch embedding')
    patch = patches[0]
    conv = patch.proj
    if not isinstance(conv,torch.nn.Conv3d):
        if allow_other_projection:
            return
        raise ValueError('Expected a Conv3d vision projection')
    if (conv.kernel_size != conv.stride or conv.padding != (0,0,0)
            or conv.dilation != (1,1,1) or conv.groups != 1 or conv.weight.requires_grad):
        raise ValueError('Incompatible vision patch projection')
    original = patch.forward
    checked = False

    def forward(self,hidden_states):
        nonlocal checked
        weight = self.proj.weight.flatten(1)
        x = hidden_states.reshape(-1,weight.shape[1]).to(weight.dtype)
        if not checked:
            with torch.no_grad():
                reference = original(x[:128]).float()
                linear = F.linear(x[:128],weight,self.proj.bias).float()
                if reference.shape != linear.shape:
                    raise ValueError('Projection shapes differ')
                error = (reference-linear).norm() / reference.norm().clamp_min(1e-8)
                cosine = F.cosine_similarity(reference.flatten(),linear.flatten(),dim=0)
                if not (error.item() < 0.01 and cosine.item() > 0.999):
                    raise ValueError(f"Projection check failed: error={error}, cosine={cosine}")
            checked = True
        return F.linear(x,weight,self.proj.bias)

    patch.forward = MethodType(forward,patch)
