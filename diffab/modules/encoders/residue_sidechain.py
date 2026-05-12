import torch
import torch.nn as nn
import torch.nn.functional as F

# 从您的项目中导入所需的常量
from diffab.modules.common.geometry import construct_3d_basis, global_to_local, get_backbone_dihedral_angles
from diffab.modules.common.layers import AngularEncoding
# 假设您的 constants.py 路径可以被正确引用
from diffab.utils.protein.constants import BBHeavyAtom, AA, restype_to_heavyatom_names

# =================================================================================
# 步骤 1: 定义计算 Chi 角度所需的原子 (与之前相同)
# =================================================================================

CHI_DEFINITIONS = {
    'ARG': [ (1, 'N', 'CA', 'CB', 'CG'), (2, 'CA', 'CB', 'CG', 'CD'), (3, 'CB', 'CG', 'CD', 'NE'), (4, 'CG', 'CD', 'NE', 'CZ') ],
    'ASN': [ (1, 'N', 'CA', 'CB', 'CG'), (2, 'CA', 'CB', 'CG', 'OD1') ],
    'ASP': [ (1, 'N', 'CA', 'CB', 'CG'), (2, 'CA', 'CB', 'CG', 'OD1') ],
    'CYS': [ (1, 'N', 'CA', 'CB', 'SG') ],
    'GLN': [ (1, 'N', 'CA', 'CB', 'CG'), (2, 'CA', 'CB', 'CG', 'CD'), (3, 'CB', 'CG', 'CD', 'OE1') ],
    'GLU': [ (1, 'N', 'CA', 'CB', 'CG'), (2, 'CA', 'CB', 'CG', 'CD'), (3, 'CB', 'CG', 'CD', 'OE1') ],
    'HIS': [ (1, 'N', 'CA', 'CB', 'CG'), (2, 'CA', 'CB', 'CG', 'ND1') ],
    'ILE': [ (1, 'N', 'CA', 'CB', 'CG1'), (2, 'CA', 'CB', 'CG1', 'CD1') ],
    'LEU': [ (1, 'N', 'CA', 'CB', 'CG'), (2, 'CA', 'CB', 'CG', 'CD1') ],
    'LYS': [ (1, 'N', 'CA', 'CB', 'CG'), (2, 'CA', 'CB', 'CG', 'CD'), (3, 'CB', 'CG', 'CD', 'CE'), (4, 'CG', 'CD', 'CE', 'NZ') ],
    'MET': [ (1, 'N', 'CA', 'CB', 'CG'), (2, 'CA', 'CB', 'CG', 'SD'), (3, 'CB', 'CG', 'SD', 'CE') ],
    'PHE': [ (1, 'N', 'CA', 'CB', 'CG'), (2, 'CA', 'CB', 'CG', 'CD1') ],
    'PRO': [ (1, 'N', 'CA', 'CB', 'CG'), (2, 'CA', 'CB', 'CG', 'CD') ],
    'SER': [ (1, 'N', 'CA', 'CB', 'OG') ],
    'THR': [ (1, 'N', 'CA', 'CB', 'OG1') ],
    'TRP': [ (1, 'N', 'CA', 'CB', 'CG'), (2, 'CA', 'CB', 'CG', 'CD1') ],
    'TYR': [ (1, 'N', 'CA', 'CB', 'CG'), (2, 'CA', 'CB', 'CG', 'CD1') ],
    'VAL': [ (1, 'N', 'CA', 'CB', 'CG1') ],
}

# =================================================================================
# 步骤 2: 动态构建原子索引查找表
# 核心适配点：利用 restype_to_heavyatom_names 来查找原子索引
# =================================================================================

# 创建一个从 (AA枚举, 原子名) -> 原子索引 的映射
_atom_name_to_idx_map = {}
for aa_enum, atom_names in restype_to_heavyatom_names.items():
    for i, name in enumerate(atom_names):
        if name: # 跳过空字符串
            _atom_name_to_idx_map[(aa_enum, name)] = i

# 基于上面的映射，构建最终的 Chi 角原子索引定义
CHI_ATOMS_INDEX = {}
for aa_name, chi_defs in CHI_DEFINITIONS.items():
    aa_enum = AA[aa_name]
    CHI_ATOMS_INDEX[aa_enum.value] = []
    for chi_idx, a1, a2, a3, a4 in chi_defs:
        try:
            # Chi index is 1-based, we use 0-based index for embedding
            indices = (
                chi_idx - 1,
                _atom_name_to_idx_map[(aa_enum, a1)],
                _atom_name_to_idx_map[(aa_enum, a2)],
                _atom_name_to_idx_map[(aa_enum, a3)],
                _atom_name_to_idx_map[(aa_enum, a4)],
            )
            CHI_ATOMS_INDEX[aa_enum.value].append(indices)
        except KeyError as e:
            # print(f"Warning: Atom {e} not found for {aa_name} in chi definitions. Skipping.")
            pass # 某些原子可能不在您的restype_to_heavyatom_names定义中，跳过即可

# =================================================================================
# 步骤 3: 实现计算二面角的辅助函数和主函数 (与之前基本相同)
# =================================================================================

def _calculate_dihedral(p1, p2, p3, p4, mask):
    """
    计算给定四点定义的二面角, 支持批量计算。
    【健壮版本：增加了数值稳定性处理，防止 nan】
    """
    # 添加一个极小值 epsilon，防止除以零
    eps = 1e-7

    v1 = p2 - p1
    v2 = p3 - p2
    v3 = p4 - p3

    # 计算法向量
    n1 = torch.cross(v1, v2, dim=-1)
    n2 = torch.cross(v2, v3, dim=-1)

    # ### 修改点 1：为 normalize 增加 epsilon ###
    # F.normalize(x) 等价于 x / norm(x)。通过 clamp(min=eps) 避免 norm(x) 为 0。
    n1_norm = torch.linalg.norm(n1, dim=-1, keepdim=True)
    n2_norm = torch.linalg.norm(n2, dim=-1, keepdim=True)
    n1 = n1 / n1_norm.clamp(min=eps)
    n2 = n2 / n2_norm.clamp(min=eps)
    
    # 计算角度的余弦值
    cos_angle = (n1 * n2).sum(dim=-1)
    
    # ### 修改点 2：限制 cos_angle 的范围 ###
    # 由于浮点数精度问题，cos_angle 可能略微超出 [-1, 1]，需要 clamp
    cos_angle = torch.clamp(cos_angle, -1.0, 1.0)

    # 计算角度的正弦值 (通过三重积)
    # v2 也需要归一化以保证符号判断的尺度一致性
    v2_norm = torch.linalg.norm(v2, dim=-1, keepdim=True)
    v2_normalized = v2 / v2_norm.clamp(min=eps)
    sign = (v1 * n2).sum(dim=-1)
    
    # 使用 clamp 后的 cos_angle 计算 sin_angle，避免对负数开方
    sin_angle = torch.sqrt(1 - cos_angle.pow(2)) * torch.sign(sign)
    
    angle = torch.atan2(sin_angle, cos_angle)
    
    # 确保掩码外的区域为0
    # 并且过滤掉最终结果中可能残余的 nan 或 inf 值
    final_angle = torch.where(mask, angle, torch.zeros_like(angle))
    final_angle = torch.nan_to_num(final_angle) # 最后再加一道保险

    return final_angle


def get_sidechain_dihedral_angles(pos_atoms, mask_atoms, aa, max_chi=4):
    """
    计算蛋白质中每个残基的侧链二面角 (Chi angles)。
    【修正版：全程保持 (N, L) 维度，避免索引错误】
    """
    N, L, A, _ = pos_atoms.shape
    device = pos_atoms.device

    sc_dihedrals = torch.zeros(N, L, max_chi, device=device)
    mask_sc_dihed = torch.zeros(N, L, max_chi, dtype=torch.bool, device=device)

    # 遍历所有定义了Chi角的氨基酸类型
    for aa_idx, chi_defs in CHI_ATOMS_INDEX.items():
        # 找到当前批次中所有该类型的氨基酸的掩码
        aa_mask = (aa == aa_idx)  # 形状: (N, L)
        if not aa_mask.any():
            continue

        # 遍历该氨基酸的所有 Chi 角定义
        for chi_i, a1_idx, a2_idx, a3_idx, a4_idx in chi_defs:
            if chi_i >= max_chi:
                continue

            # 直接在原始 (N, L, A, 3) 张量上按原子索引切片，保持 (N, L) 维度
            p1 = pos_atoms[:, :, a1_idx, :]  # 形状: (N, L, 3)
            p2 = pos_atoms[:, :, a2_idx, :]
            p3 = pos_atoms[:, :, a3_idx, :]
            p4 = pos_atoms[:, :, a4_idx, :]

            # 同样地提取原子掩码，保持 (N, L) 维度
            m1 = mask_atoms[:, :, a1_idx]    # 形状: (N, L)
            m2 = mask_atoms[:, :, a2_idx]
            m3 = mask_atoms[:, :, a3_idx]
            m4 = mask_atoms[:, :, a4_idx]
            
            # 只有当四个原子都存在，且是当前氨基酸类型时，计算才有效
            # final_mask 的形状也是 (N, L)
            final_mask = aa_mask & m1 & m2 & m3 & m4
            
            # 计算二面角，angles 的形状将是 (N, L)
            angles = _calculate_dihedral(p1, p2, p3, p4, final_mask)

            # 使用 final_mask (形状 N, L) 来安全地更新 sc_dihedrals 的对应切片
            # 这里只更新 final_mask 为 True 的位置
            sc_dihedrals[:, :, chi_i][final_mask] = angles[final_mask]
            mask_sc_dihed[:, :, chi_i][final_mask] = True

    return sc_dihedrals, mask_sc_dihed.float()


# =================================================================================
# 步骤 4: 更新 ResidueEmbedding 类 (与之前相同)
# =================================================================================

# ... (前面的常量定义和 get_sidechain_dihedral_angles 等函数保持不变)
# ... (CHI_DEFINITIONS, CHI_ATOMS_INDEX, _calculate_dihedral, get_sidechain_dihedral_angles)

class ResidueEmbedding(nn.Module):

    def __init__(self, feat_dim, max_num_atoms, include_sidechain_dihedrals=True, max_aa_types=22):
        """
        初始化残基嵌入模块。
        
        Args:
            feat_dim (int): 特征维度。
            max_num_atoms (int): 每个残基的最大原子数。
            include_sidechain_dihedrals (bool): 是否包含侧链二面角作为特征。
            max_aa_types (int): 最大氨基酸类型数。
        """
        super().__init__()
        self.max_num_atoms = max_num_atoms
        self.max_aa_types = max_aa_types
        self.max_chi_angles = 4
        
        # ### 新增之处 ###
        # 保存开关状态
        self.include_sidechain_dihedrals = include_sidechain_dihedrals

        self.aatype_embed = nn.Embedding(self.max_aa_types, feat_dim)
        self.dihed_embed = AngularEncoding()
        self.type_embed = nn.Embedding(10, feat_dim, padding_idx=0)

        # ### 修改之处 ###
        # 根据开关动态计算二面角特征的维度
        if self.include_sidechain_dihedrals:
            num_dihedrals = 3 + self.max_chi_angles  # 骨架 + 侧链
        else:
            num_dihedrals = 3  # 仅骨架
        
        dihed_feat_dim = self.dihed_embed.get_out_dim(num_dihedrals)
        infeat_dim = feat_dim + (self.max_aa_types*max_num_atoms*3) + dihed_feat_dim + feat_dim
        
        self.mlp = nn.Sequential(
            nn.Linear(infeat_dim, feat_dim * 2), nn.ReLU(),
            nn.Linear(feat_dim * 2, feat_dim), nn.ReLU(),
            nn.Linear(feat_dim, feat_dim), nn.ReLU(),
            nn.Linear(feat_dim, feat_dim)
        )

    def forward(self, aa, res_nb, chain_nb, pos_atoms, mask_atoms, fragment_type, structure_mask=None, sequence_mask=None):
        N, L = aa.size()
        mask_residue = mask_atoms[:, :, BBHeavyAtom.CA]

        pos_atoms = pos_atoms[:, :, :self.max_num_atoms]
        mask_atoms = mask_atoms[:, :, :self.max_num_atoms]

        if sequence_mask is not None:
            aa = torch.where(sequence_mask, aa, torch.full_like(aa, fill_value=AA.UNK))
        aa_feat = self.aatype_embed(aa)

        R = construct_3d_basis(
            pos_atoms[:, :, BBHeavyAtom.CA], 
            pos_atoms[:, :, BBHeavyAtom.C], 
            pos_atoms[:, :, BBHeavyAtom.N]
        )
        t = pos_atoms[:, :, BBHeavyAtom.CA]
        crd = global_to_local(R, t, pos_atoms)
        crd_mask = mask_atoms[:, :, :, None].expand_as(crd)
        crd = torch.where(crd_mask, crd, torch.zeros_like(crd))

        aa_expand  = aa[:, :, None, None, None].expand(N, L, self.max_aa_types, self.max_num_atoms, 3)
        rng_expand = torch.arange(0, self.max_aa_types, device=aa.device)[None, None, :, None, None].expand(N, L, self.max_aa_types, self.max_num_atoms, 3)
        place_mask = (aa_expand == rng_expand)
        crd_expand = crd[:, :, None, :, :].expand(N, L, self.max_aa_types, self.max_num_atoms, 3)
        crd_expand = torch.where(place_mask, crd_expand, torch.zeros_like(crd_expand))
        crd_feat = crd_expand.reshape(N, L, self.max_aa_types*self.max_num_atoms*3)
        if structure_mask is not None:
            crd_feat = crd_feat * structure_mask[:, :, None]

        # ### 修改之处 ###
        # 骨架二面角总是需要计算的
        bb_dihedral, mask_bb_dihed = get_backbone_dihedral_angles(pos_atoms, chain_nb=chain_nb, res_nb=res_nb, mask=mask_residue)

        # 根据开关决定是否计算和拼接侧链二面角
        if self.include_sidechain_dihedrals:
            sc_dihedral, mask_sc_dihed = get_sidechain_dihedral_angles(pos_atoms, mask_atoms, aa, max_chi=self.max_chi_angles)
            all_dihedrals = torch.cat([bb_dihedral, sc_dihedral], dim=-1)
            mask_all_dihed = torch.cat([mask_bb_dihed, mask_sc_dihed], dim=-1)
        else:
            all_dihedrals = bb_dihedral
            mask_all_dihed = mask_bb_dihed

        # 后续处理流程保持不变，可以同时兼容两种情况
        dihed_feat = self.dihed_embed(all_dihedrals[..., None]) * mask_all_dihed[..., None]
        dihed_feat = dihed_feat.reshape(N, L, -1)
        # ### 修改结束 ###

        if structure_mask is not None:
            leakage_mask = torch.logical_and(
                structure_mask,
                torch.logical_and(
                    torch.roll(structure_mask, shifts=+1, dims=1), 
                    torch.roll(structure_mask, shifts=-1, dims=1)
                ),
            )
            dihed_feat = dihed_feat * leakage_mask[:, :, None]

        type_feat = self.type_embed(fragment_type)

        out_feat = self.mlp(torch.cat([aa_feat, crd_feat, dihed_feat, type_feat], dim=-1))
        out_feat = out_feat * mask_residue[:, :, None]
        return out_feat