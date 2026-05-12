import torch
import torch.nn as nn
import torch.nn.functional as F

from diffab.modules.common.geometry import angstrom_to_nm, pairwise_dihedrals, construct_3d_basis, global_to_local
from diffab.modules.common.layers import AngularEncoding
from diffab.utils.protein.constants import BBHeavyAtom, AA
from torch.utils.checkpoint import checkpoint # 引入checkpoint


class RBFDistanceEncoding(nn.Module):
    """
    使用径向基函数（RBF）编码距离
    """
    def __init__(self, feat_dim, num_rbf=16, rbf_min=0.0, rbf_max=20.0):
        super().__init__()
        self.num_rbf = num_rbf
        self.register_buffer('rbf_centers', torch.linspace(rbf_min, rbf_max, num_rbf))
        # 初始宽度设为间距，使其覆盖均匀
        width = (rbf_max - rbf_min) / num_rbf
        self.rbf_widths = nn.Parameter(torch.full((num_rbf,), width))
        self.out_proj = nn.Linear(num_rbf, feat_dim)
        
    def forward(self, dist):
        """
        Args:
            dist: (..., D) 任意维度的距离张量
        Returns:
            (..., D, feat_dim)
        """
        # dist_expand: (..., D, 1)
        dist_expand = dist.unsqueeze(-1)
        # centers: (1, ..., 1, num_rbf)
        centers = self.rbf_centers.view(*([1] * dist.ndim), -1)
        widths = F.softplus(self.rbf_widths).view(*([1] * dist.ndim), -1)
        
        # Gaussian RBF: exp(-0.5 * ((x - mu) / sigma)^2)
        rbf_feat = torch.exp(-0.5 * ((dist_expand - centers) / widths) ** 2)
        
        return self.out_proj(rbf_feat)


def compute_local_direction_vectors(pos_atoms, mask_atoms, R):
    """
    计算残基 j 相对于残基 i 的方向向量，并投影到 i 的局部坐标系中。
    
    Args:
        pos_atoms: (N, L, A, 3)
        mask_atoms: (N, L, A)
        R: (N, L, 3, 3) 残基局部坐标系
    
    Returns:
        direction_unit: (N, L, L, 3) 归一化的局部方向向量
        direction_dist: (N, L, L, 1) 距离特征 (用于补充)
    """
    N, L = pos_atoms.shape[:2]
    ca_pos = pos_atoms[:, :, BBHeavyAtom.CA]  # (N, L, 3)
    ca_mask = mask_atoms[:, :, BBHeavyAtom.CA]  # (N, L)
    
    # 1. 计算全局方向向量 (j - i)
    # shape: (N, L_i, L_j, 3)
    diff = ca_pos[:, None, :, :] - ca_pos[:, :, None, :] 
    
    # 2. 计算距离并归一化
    dist = torch.norm(diff, dim=-1, keepdim=True) + 1e-8
    direction_unit_global = diff / dist  # (N, L, L, 3)
    
    # 3. 【关键】投影到局部坐标系 (Projection to Local Frame)
    # 我们需要将 j 相对于 i 的向量，投影到 i 的坐标系 R_i 上
    # R_i: (N, L, 3, 3) -> 扩维成 (N, L, 1, 3, 3) 对应 L_i 维度
    R_i = R.unsqueeze(2) 
    
    # einsum: b=Batch, i=Res_i, j=Res_j, k=GlobalXYZ, m=LocalXYZ
    # vector (bik) @ Matrix (bikm) -> vector (bim)
    # 实际上是: local_vec = global_vec @ R_i
    direction_unit_local = torch.einsum('bijk, bijkm -> bijm', direction_unit_global, R_i)
    
    # Mask无效对
    mask_pair = ca_mask[:, :, None] * ca_mask[:, None, :]  # (N, L, L)
    mask_pair = mask_pair.unsqueeze(-1) # (N, L, L, 1)
    
    direction_unit_local = direction_unit_local * mask_pair
    
    return direction_unit_local


class MemoryEfficientPairEmbedding(nn.Module):
    def __init__(self, feat_dim, max_num_atoms, max_aa_types=22, max_relpos=32, num_rbf=16):
        super().__init__()
        self.max_num_atoms = max_num_atoms
        self.max_aa_types = max_aa_types
        self.max_relpos = max_relpos
        
        # 定义关键原子索引: N, CA, C, O, CB (如果存在)
        # 假设 constants 中: N=0, CA=1, C=2, O=3, CB=4 (需根据实际constants调整)
        self.key_atoms = [BBHeavyAtom.N, BBHeavyAtom.CA, BBHeavyAtom.C, BBHeavyAtom.O, BBHeavyAtom.CB]
        self.num_key_atoms = len(self.key_atoms)
        
        # 1. AA Pair
        self.aa_pair_embed = nn.Embedding(self.max_aa_types*self.max_aa_types, feat_dim)
        
        # 2. RelPos
        self.seq_relpos_embed = nn.Embedding(2*max_relpos+1, feat_dim)

        # 3. RBF Distance (只针对关键原子对)
        # 输入维度: num_key_atoms * num_key_atoms * num_rbf
        self.rbf_dist_encoder = RBFDistanceEncoding(feat_dim=16, num_rbf=num_rbf)
        
        # 融合关键原子对的距离信息
        self.dist_fusion = nn.Sequential(
            nn.Linear(self.num_key_atoms * self.num_key_atoms * 16, feat_dim),
            nn.ReLU(),
            nn.Linear(feat_dim, feat_dim)
        )

        # 4. Direction & Dihedral
        self.direction_encoder = nn.Sequential(
            nn.Linear(3, feat_dim // 2), nn.ReLU(),
            nn.Linear(feat_dim // 2, feat_dim // 2)
        )
        self.dihedral_embed = AngularEncoding()
        feat_dihed_dim = self.dihedral_embed.get_out_dim(2)

        # Output MLP
        infeat_dim = feat_dim + feat_dim + feat_dim + feat_dim // 2 + feat_dihed_dim
        self.out_mlp = nn.Sequential(
            nn.Linear(infeat_dim, feat_dim), nn.ReLU(),
            nn.Linear(feat_dim, feat_dim), nn.ReLU(),
            nn.Linear(feat_dim, feat_dim),
        )

    def _forward_impl(self, aa, res_nb, chain_nb, pos_atoms, mask_atoms, structure_mask, sequence_mask):
        """
        内部实现函数，用于配合 checkpoint 使用
        """
        N, L = aa.size()
        
        # 提取关键原子 (N, L, 5, 3)
        # 注意：需要确保 max_num_atoms 足够涵盖这些索引
        key_pos_atoms = pos_atoms[:, :, self.key_atoms] 
        key_mask_atoms = mask_atoms[:, :, self.key_atoms]
        
        mask_residue = mask_atoms[:, :, BBHeavyAtom.CA]
        mask_pair = mask_residue[:, :, None] * mask_residue[:, None, :]
        pair_structure_mask = structure_mask[:, :, None] * structure_mask[:, None, :] if structure_mask is not None else None

        # --- 1. Pair Identities ---
        if sequence_mask is not None:
            aa = torch.where(sequence_mask, aa, torch.full_like(aa, fill_value=AA.UNK))
        aa_pair = aa[:,:,None]*self.max_aa_types + aa[:,None,:] 
        feat_aapair = self.aa_pair_embed(aa_pair)
        
        # --- 2. RelPos ---
        same_chain = (chain_nb[:, :, None] == chain_nb[:, None, :])
        seq_relpos = torch.clamp(res_nb[:,:,None] - res_nb[:,None,:], min=-self.max_relpos, max=self.max_relpos)
        feat_relpos = self.seq_relpos_embed(seq_relpos + self.max_relpos) * same_chain[:,:,:,None]

        # --- 3. Optimized RBF Distance (关键原子对) ---
        # (N, L, 1, K, 1, 3) - (N, 1, L, 1, K, 3) -> (N, L, L, K, K, 3)
        # K = 5
        diff = key_pos_atoms[:, :, None, :, None, :] - key_pos_atoms[:, None, :, None, :, :]
        d_mat = torch.norm(diff, dim=-1) # (N, L, L, 5, 5)
        d_mat_nm = angstrom_to_nm(d_mat)
        
        rbf_feat = self.rbf_dist_encoder(d_mat_nm) # (N, L, L, 5, 5, 16)
        rbf_feat = rbf_feat.reshape(N, L, L, -1)   # (N, L, L, 5*5*16) = (N, L, L, 400) -> 比原来的 3000+ 小很多
        
        # Mask invalid pairs
        mask_key_pair = (key_mask_atoms[:,:,None,:,None] * key_mask_atoms[:,None,:,None,:]).reshape(N, L, L, -1)
        rbf_feat = rbf_feat * mask_key_pair.repeat_interleave(16, dim=-1)
        
        feat_dist = self.dist_fusion(rbf_feat)
        if pair_structure_mask is not None:
            feat_dist = feat_dist * pair_structure_mask[:, :, :, None]

        # --- 4. Direction & Dihedral ---
        # 这里的 construct_3d_basis 开销不大
        R = construct_3d_basis(pos_atoms[:, :, BBHeavyAtom.CA], pos_atoms[:, :, BBHeavyAtom.C], pos_atoms[:, :, BBHeavyAtom.N])
        local_dir = compute_local_direction_vectors(pos_atoms, mask_atoms, R)
        feat_dir = self.direction_encoder(local_dir)
        
        dihed = pairwise_dihedrals(pos_atoms)
        feat_dihed = self.dihedral_embed(dihed)
        
        if pair_structure_mask is not None:
            feat_dir = feat_dir * pair_structure_mask[:, :, :, None]
            feat_dihed = feat_dihed * pair_structure_mask[:, :, :, None]

        # Fusion
        feat_all = torch.cat([feat_aapair, feat_relpos, feat_dist, feat_dir, feat_dihed], dim=-1)
        feat_all = self.out_mlp(feat_all)
        feat_all = feat_all * mask_pair[:, :, :, None]
        
        return feat_all

    def forward(self, aa, res_nb, chain_nb, pos_atoms, mask_atoms, structure_mask=None, sequence_mask=None):
        # 启用 Gradient Checkpointing 以节省显存
        # 注意：inputs 必须有 requires_grad=True 才能生效。
        # 通常 pos_atoms 会有梯度，如果没有（例如作为 condition），checkpoint 可能会报错或不生效。
        # 为了安全起见，这里做一个简单的判断，或者直接调用 impl
        if self.training and pos_atoms.requires_grad:
             return checkpoint(self._forward_impl, aa, res_nb, chain_nb, pos_atoms, mask_atoms, structure_mask, sequence_mask, use_reentrant=False)
        else:
             return self._forward_impl(aa, res_nb, chain_nb, pos_atoms, mask_atoms, structure_mask, sequence_mask)


class ImprovedPairEmbedding(nn.Module):
    def __init__(self, feat_dim, max_num_atoms, max_aa_types=22, max_relpos=32, num_rbf=16):
        super().__init__()
        self.max_num_atoms = max_num_atoms
        self.max_aa_types = max_aa_types
        self.max_relpos = max_relpos
        
        # 1. AA Pair Identity
        self.aa_pair_embed = nn.Embedding(self.max_aa_types*self.max_aa_types, feat_dim)
        
        # 2. Sequential Relative Position
        self.seq_relpos_embed = nn.Embedding(2*max_relpos+1, feat_dim)

        # 3. RBF Distance Encoding (针对所有原子对)
        # 输入维度是 max_num_atoms * max_num_atoms (所有原子对距离)
        # 我们对每个距离使用 RBF 编码，然后通过 Linear 融合
        self.rbf_dist_encoder = RBFDistanceEncoding(feat_dim=16, num_rbf=num_rbf) # 每个pair编码成很小的维度
        
        # 融合所有原子对的距离特征
        # input: (A*A) * 16 -> output: feat_dim
        self.dist_fusion = nn.Sequential(
            nn.Linear(max_num_atoms * max_num_atoms * 16, feat_dim),
            nn.ReLU(),
            nn.Linear(feat_dim, feat_dim)
        )

        # 4. Local Direction Encoding (3D vector)
        self.direction_encoder = nn.Sequential(
            nn.Linear(3, feat_dim // 2), 
            nn.ReLU(),
            nn.Linear(feat_dim // 2, feat_dim // 2)
        )

        # 5. Dihedral Encoding
        self.dihedral_embed = AngularEncoding()
        feat_dihed_dim = self.dihedral_embed.get_out_dim(2) # Phi and Psi

        # 计算总维度
        # AA_Pair(feat_dim) + RelPos(feat_dim) + Dist(feat_dim) + Dir(feat_dim//2) + Dihed(feat_dihed_dim)
        infeat_dim = feat_dim + feat_dim + feat_dim + feat_dim // 2 + feat_dihed_dim
        
        self.out_mlp = nn.Sequential(
            nn.Linear(infeat_dim, feat_dim), nn.ReLU(),
            nn.Linear(feat_dim, feat_dim), nn.ReLU(),
            nn.Linear(feat_dim, feat_dim),
        )

    def forward(self, aa, res_nb, chain_nb, pos_atoms, mask_atoms, structure_mask=None, sequence_mask=None):
        N, L = aa.size()

        # Crop atoms
        pos_atoms = pos_atoms[:, :, :self.max_num_atoms]
        mask_atoms = mask_atoms[:, :, :self.max_num_atoms]

        mask_residue = mask_atoms[:, :, BBHeavyAtom.CA] 
        mask_pair = mask_residue[:, :, None] * mask_residue[:, None, :]
        pair_structure_mask = structure_mask[:, :, None] * structure_mask[:, None, :] if structure_mask is not None else None

        # --- 1. Pair Identities ---
        if sequence_mask is not None:
            aa = torch.where(sequence_mask, aa, torch.full_like(aa, fill_value=AA.UNK))
        aa_pair = aa[:,:,None]*self.max_aa_types + aa[:,None,:] 
        feat_aapair = self.aa_pair_embed(aa_pair)
    
        # --- 2. Sequential Relative Positions ---
        same_chain = (chain_nb[:, :, None] == chain_nb[:, None, :])
        seq_relpos = torch.clamp(
            res_nb[:,:,None] - res_nb[:,None,:], 
            min=-self.max_relpos, max=self.max_relpos,
        )
        feat_relpos = self.seq_relpos_embed(seq_relpos + self.max_relpos) * same_chain[:,:,:,None]

        # --- 3. RBF Distance Features (All Atom Pairs) ---
        # 计算所有原子对距离 (N, L, L, A*A)
        d_mat = torch.linalg.norm(
            pos_atoms[:,:,None,:,None] - pos_atoms[:,None,:,None,:],
            dim = -1
        ).reshape(N, L, L, -1)
        
        d_mat_nm = angstrom_to_nm(d_mat)
        
        # 应用 RBF 编码: (N, L, L, A*A, 16)
        rbf_feat = self.rbf_dist_encoder(d_mat_nm)
        
        # Flatten: (N, L, L, A*A*16)
        rbf_feat = rbf_feat.reshape(N, L, L, -1)
        
        # Mask无效原子对
        mask_atom_pair = (mask_atoms[:,:,None,:,None] * mask_atoms[:,None,:,None,:]).reshape(N, L, L, -1)
        # 为了简单起见，这里我们在融合前或者融合后mask都可以。
        # 更加严谨的做法是把mask作为一个特征或者在融合前置零
        # 这里我们在输入到Linear之前把无效距离特征置零
        rbf_feat = rbf_feat * mask_atom_pair.repeat_interleave(16, dim=-1)
        
        feat_dist = self.dist_fusion(rbf_feat)
        
        if pair_structure_mask is not None:
            feat_dist = feat_dist * pair_structure_mask[:, :, :, None]

        # --- 4. Local Direction Vectors (修复版) ---
        # 首先需要构建局部坐标系 R
        R = construct_3d_basis(
            pos_atoms[:, :, BBHeavyAtom.CA], 
            pos_atoms[:, :, BBHeavyAtom.C], 
            pos_atoms[:, :, BBHeavyAtom.N]
        )
        local_dir = compute_local_direction_vectors(pos_atoms, mask_atoms, R) # (N, L, L, 3)
        feat_dir = self.direction_encoder(local_dir)
        
        if pair_structure_mask is not None:
            feat_dir = feat_dir * pair_structure_mask[:, :, :, None]

        # --- 5. Orientations ---
        dihed = pairwise_dihedrals(pos_atoms)   # (N, L, L, 2)
        feat_dihed = self.dihedral_embed(dihed)
        if pair_structure_mask is not None:
            feat_dihed = feat_dihed * pair_structure_mask[:, :, :, None]

        # --- Fusion ---
        feat_all = torch.cat([feat_aapair, feat_relpos, feat_dist, feat_dir, feat_dihed], dim=-1)
        feat_all = self.out_mlp(feat_all)
        feat_all = feat_all * mask_pair[:, :, :, None]

        return feat_all