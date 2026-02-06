import torch
import types
import sys

print("🛠️ Applying PyTorch 2.6 compatibility patch...")

# Store original torch.load
_original_torch_load = torch.load

def _patched_torch_load(*args, **kwargs):
    """Patched torch.load that defaults to weights_only=False for compatibility"""
    # Always use weights_only=False for all checkpoints
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    
    # Log what we're loading
    if len(args) > 0:
        path = args[0]
        if isinstance(path, str):
            print(f"  Loading checkpoint: {path}")
    
    return _original_torch_load(*args, **kwargs)

# Apply the patch
torch.load = _patched_torch_load

# Also patch torch.serialization.load if it exists
if hasattr(torch.serialization, 'load'):
    torch.serialization.load = types.MethodType(
        lambda self, *args, **kwargs: _patched_torch_load(*args, **kwargs),
        torch.serialization
    )

print("✓ PyTorch 2.6 compatibility patch applied")