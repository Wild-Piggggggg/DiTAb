import torch

from ._base import register_transform
from ...modules.common.so3 import random_uniform_so3, so3vec_to_rotation


@register_transform('random_rotation')
class RandomRotation(object):
    """
    Random rotation augmentation for protein structures.

    Rotates coordinates about a chosen center to diversify training data.
    Origin-centered rotation fits data that are already centered.

    Args:
        enabled: Whether to apply random rotation (default True).
        center_at_origin: If True, rotate about the origin; if False, rotate about the structure centroid.
    """
    
    def __init__(self, enabled=True, center_at_origin=True):
        super().__init__()
        self.enabled = enabled
        self.center_at_origin = center_at_origin
    
    def __call__(self, data):
        """
        Args:
            data: Dict containing ``pos_heavyatom`` with shape (L, A, 3).

        Returns:
            Dict with rotated ``pos_heavyatom``.
        """
        if not self.enabled:
            return data
        
        pos_heavyatom = data['pos_heavyatom']  # (L, A, 3)
        mask_heavyatom = data.get('mask_heavyatom', None)  # (L, A)
        
        if self.center_at_origin:
            center = torch.zeros(3, dtype=pos_heavyatom.dtype, device=pos_heavyatom.device)
        else:
            from ...utils.protein.constants import BBHeavyAtom
            if mask_heavyatom is not None:
                ca_mask = mask_heavyatom[:, BBHeavyAtom.CA]  # (L,)
                if ca_mask.any():
                    ca_pos = pos_heavyatom[:, BBHeavyAtom.CA, :]  # (L, 3)
                    center = ca_pos[ca_mask].mean(dim=0)  # (3,)
                else:
                    valid_mask = mask_heavyatom.any(dim=-1)  # (L,)
                    if valid_mask.any():
                        valid_pos = pos_heavyatom[valid_mask]  # (N_valid, A, 3)
                        valid_atom_mask = mask_heavyatom[valid_mask]  # (N_valid, A)
                        valid_pos_flat = valid_pos.reshape(-1, 3)  # (N_valid * A, 3)
                        valid_atom_mask_flat = valid_atom_mask.reshape(-1)  # (N_valid * A,)
                        if valid_atom_mask_flat.any():
                            center = valid_pos_flat[valid_atom_mask_flat].mean(dim=0)  # (3,)
                        else:
                            center = torch.zeros(3, dtype=pos_heavyatom.dtype, device=pos_heavyatom.device)
                    else:
                        center = torch.zeros(3, dtype=pos_heavyatom.dtype, device=pos_heavyatom.device)
            else:
                from ...utils.protein.constants import BBHeavyAtom
                ca_pos = pos_heavyatom[:, BBHeavyAtom.CA, :]  # (L, 3)
                center = ca_pos.mean(dim=0)  # (3,)
        
        # SO(3) sample -> rotation matrix
        so3_vec = random_uniform_so3(size=(), device=pos_heavyatom.device)  # (3,)
        R = so3vec_to_rotation(so3_vec)  # (3, 3)
        
        pos_centered = pos_heavyatom - center  # (L, A, 3)
        
        L, A, _ = pos_centered.shape
        pos_centered_flat = pos_centered.reshape(-1, 3)  # (L*A, 3)
        pos_rotated_flat = torch.matmul(pos_centered_flat, R.T)  # (L*A, 3)
        pos_rotated = pos_rotated_flat.reshape(L, A, 3)  # (L, A, 3)
        
        pos_rotated = pos_rotated + center
        
        if mask_heavyatom is not None:
            pos_rotated = pos_rotated * mask_heavyatom.unsqueeze(-1)
        
        data = data.copy()
        data['pos_heavyatom'] = pos_rotated
        
        return data
