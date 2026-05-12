import torch
import torch.nn as nn
import torch.nn.functional as F

from diffab.modules.common.geometry import construct_3d_basis, global_to_local, get_backbone_dihedral_angles
from diffab.modules.common.layers import AngularEncoding
from diffab.utils.protein.constants import BBHeavyAtom, AA


def compute_local_environment(pos_atoms, mask_atoms, R, k=5):
    """
    计算每个残基的k近邻环境特征，并投影到局部坐标系以保证旋转不变性 (SE(3) Invariance)。
    
    Args:
        pos_atoms: (N, L, A, 3) 全局原子坐标
        mask_atoms: (N, L, A) 原子掩码
        R: (N, L, 3, 3) 每个残基的局部坐标系旋转矩阵 (Global -> Local)
        k: 近邻数量
    
    Returns:
        rel_pos: (N, L, k, 3) 局部坐标系下的相对位置
        rel_dist: (N, L, k) 相对距离
    """
    N, L = pos_atoms.shape[:2]
    ca_pos = pos_atoms[:, :, BBHeavyAtom.CA]  # (N, L, 3)
    ca_mask = mask_atoms[:, :, BBHeavyAtom.CA]  # (N, L)
    
    # 1. 计算距离矩阵 (N, L, L)
    dist = torch.cdist(ca_pos, ca_pos)
    
    # Mask掉无效残基
    mask_pair = ca_mask[:, :, None] * ca_mask[:, None, :]
    dist = torch.where(mask_pair > 0, dist, torch.full_like(dist, float('inf')))
    
    # 2. 找到k近邻 (排除自己)
    max_k = min(k + 1, L)
    _, knn_idx = dist.topk(max_k, dim=-1, largest=False) # (N, L, max_k)
    knn_idx = knn_idx[:, :, 1:] # (N, L, k_actual)
    
    # Padding处理 (如果L < k)
    actual_k = knn_idx.shape[-1]
    if actual_k < k:
        pad_size = k - actual_k
        knn_idx = F.pad(knn_idx, (0, pad_size), value=0)
    
    # 3. 提取邻居坐标
    # 扩展索引以便 gather: (N, L, k, 3)
    knn_idx_expanded = knn_idx.unsqueeze(-1).expand(N, L, k, 3)
    ca_pos_expanded = ca_pos.unsqueeze(2).expand(N, L, L, 3)
    
    knn_pos = torch.gather(ca_pos_expanded, dim=2, index=knn_idx_expanded) # (N, L, k, 3)
    
    # 4. 计算全局相对向量
    global_rel_vec = knn_pos - ca_pos[:, :, None, :] # (N, L, k, 3)
    
    # 5. 【关键修复】投影到局部坐标系
    # R: (N, L, 3, 3). 我们需要计算 v_local = v_global @ R
    # 也就是将每个邻居向量投影到该残基的 (x, y, z) 轴上
    # global_rel_vec: (..., k, 3), R: (..., 3, 3)
    # 使用 unsqueeze 匹配维度: R -> (N, L, 1, 3, 3)
    R_expanded = R.unsqueeze(2)
    # einsum: b=Batch, l=Length, k=Neighbors, i=GlobalXYZ, j=LocalXYZ
    rel_pos = torch.einsum('nlki, nlkij -> nlkj', global_rel_vec, R_expanded)
    
    # 6. 计算距离 (旋转不变量，无需投影)
    rel_dist = torch.norm(global_rel_vec, dim=-1) # (N, L, k)
    
    # Mask无效邻居
    dist_gathered = torch.gather(dist, dim=2, index=knn_idx)
    valid_mask = dist_gathered < float('inf')
    
    rel_pos = torch.where(valid_mask[:, :, :, None], rel_pos, torch.zeros_like(rel_pos))
    rel_dist = torch.where(valid_mask, rel_dist, torch.zeros_like(rel_dist))
    
    return rel_pos, rel_dist


class ImprovedResidueEmbedding(nn.Module):
    """
    改进的残基编码 (修复版)
    1. 修复了 SE(3) 旋转不变性问题。
    2. 移除了导致信息丢失的中间层投影。
    3. 使用 Concatenation 替代 Sum Gating 以稳定训练。
    """

    def __init__(self, feat_dim, max_num_atoms, max_aa_types=22, k_neighbors=16):
        super().__init__()
        self.max_num_atoms = max_num_atoms
        self.max_aa_types = max_aa_types
        self.k_neighbors = k_neighbors
        
        # --- 基础特征 ---
        self.aatype_embed = nn.Embedding(self.max_aa_types, feat_dim)
        self.dihed_embed = AngularEncoding()
        self.type_embed = nn.Embedding(10, feat_dim, padding_idx=0)
        
        # --- 局部环境编码 (Context) ---
        self.env_encoder = nn.Sequential(
            nn.Linear(3 + 1, feat_dim),  # Local Pos(3) + Dist(1)
            nn.ReLU(),
            nn.Linear(feat_dim, feat_dim),
            nn.ReLU()
        )
        # 用 Max Pooling 聚合邻居信息往往比 Mean Pooling 更能捕捉关键特征
        # 也可以保留 env_pool 结构，这里为了对齐原意保持投影
        self.env_proj = nn.Linear(feat_dim, feat_dim)

        # --- 输入维度计算 ---
        # 1. AA Type (feat_dim)
        # 2. Coord Raw (max_aa * max_atoms * 3) -> 【关键】保留高维特征
        coord_raw_dim = self.max_aa_types * max_num_atoms * 3
        # 3. Dihedral Raw (dihed_dim)
        dihed_raw_dim = self.dihed_embed.get_out_dim(3)
        # 4. Env Feat (feat_dim)
        # 5. Fragment Type (feat_dim)
        
        infeat_dim = feat_dim + coord_raw_dim + dihed_raw_dim + feat_dim + feat_dim
        
        # --- 融合 MLP ---
        self.mlp = nn.Sequential(
            nn.Linear(infeat_dim, feat_dim * 2), 
            nn.ReLU(),
            nn.Linear(feat_dim * 2, feat_dim), 
            nn.ReLU(),
            nn.Linear(feat_dim, feat_dim), 
            nn.ReLU(),
            nn.Linear(feat_dim, feat_dim)
        )

    def forward(self, aa, res_nb, chain_nb, pos_atoms, mask_atoms, fragment_type, structure_mask=None, sequence_mask=None):
        N, L = aa.size()
        mask_residue = mask_atoms[:, :, BBHeavyAtom.CA] # (N, L)

        # Remove other atoms
        pos_atoms = pos_atoms[:, :, :self.max_num_atoms]
        mask_atoms = mask_atoms[:, :, :self.max_num_atoms]

        # 1. Amino acid identity
        if sequence_mask is not None:
            aa = torch.where(sequence_mask, aa, torch.full_like(aa, fill_value=AA.UNK))
        aa_feat = self.aatype_embed(aa) # (N, L, feat)

        # 2. Coordinate features & Basis Construction
        # 构建局部坐标系 R: (N, L, 3, 3)
        R = construct_3d_basis(
            pos_atoms[:, :, BBHeavyAtom.CA], 
            pos_atoms[:, :, BBHeavyAtom.C], 
            pos_atoms[:, :, BBHeavyAtom.N]
        )
        t = pos_atoms[:, :, BBHeavyAtom.CA]
        
        # 计算残基自身的原子局部坐标 (Raw Features)
        crd = global_to_local(R, t, pos_atoms)    # (N, L, A, 3)
        crd_mask = mask_atoms[:, :, :, None].expand_as(crd)
        crd = torch.where(crd_mask, crd, torch.zeros_like(crd))

        # Flatten & Expand logic (保持原版逻辑)
        aa_expand  = aa[:, :, None, None, None].expand(N, L, self.max_aa_types, self.max_num_atoms, 3)
        rng_expand = torch.arange(0, self.max_aa_types, device=aa.device)[None, None, :, None, None].expand(N, L, self.max_aa_types, self.max_num_atoms, 3)
        place_mask = (aa_expand == rng_expand)
        crd_expand = crd[:, :, None, :, :].expand(N, L, self.max_aa_types, self.max_num_atoms, 3)
        crd_expand = torch.where(place_mask, crd_expand, torch.zeros_like(crd_expand))
        crd_feat = crd_expand.reshape(N, L, self.max_aa_types*self.max_num_atoms*3)
        
        if structure_mask is not None:
            crd_feat = crd_feat * structure_mask[:, :, None]

        # 3. Backbone dihedral features
        bb_dihedral, mask_bb_dihed = get_backbone_dihedral_angles(pos_atoms, chain_nb=chain_nb, res_nb=res_nb, mask=mask_residue)
        dihed_feat = self.dihed_embed(bb_dihedral[:, :, :, None]) * mask_bb_dihed[:, :, :, None]
        dihed_feat = dihed_feat.reshape(N, L, -1)
        if structure_mask is not None:
             # Anti-leakage logic
            dihed_mask = torch.logical_and(
                structure_mask,
                torch.logical_and(
                    torch.roll(structure_mask, shifts=+1, dims=1), 
                    torch.roll(structure_mask, shifts=-1, dims=1)
                ),
            )
            dihed_feat = dihed_feat * dihed_mask[:, :, None]

        # 4. Local environment features (Improved & Fixed)
        # 传入 R 进行局部投影
        rel_pos, rel_dist = compute_local_environment(pos_atoms, mask_atoms, R, k=self.k_neighbors)
        
        env_input = torch.cat([rel_pos, rel_dist.unsqueeze(-1)], dim=-1) # (N, L, k, 4)
        env_feat_k = self.env_encoder(env_input) # (N, L, k, feat_dim)
        
        # 聚合 k 个邻居的信息 (Max Pooling 通常比 Mean 更鲁棒)
        env_feat, _ = torch.max(env_feat_k, dim=2) # (N, L, feat_dim)
        env_feat = self.env_proj(env_feat)
        
        if structure_mask is not None:
            env_feat = env_feat * structure_mask[:, :, None]

        # 5. Type feature
        type_feat = self.type_embed(fragment_type)

        # 6. Fusion (Concatenation)
        # 直接拼接所有特征，不进行降维投影，保留全部信息量
        feat_all = torch.cat([aa_feat, crd_feat, dihed_feat, env_feat, type_feat], dim=-1)
        
        out_feat = self.mlp(feat_all)
        out_feat = out_feat * mask_residue[:, :, None]
        
        return out_feat