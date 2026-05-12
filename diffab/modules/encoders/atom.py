import torch
import torch.nn as nn
from typing import Optional, Tuple
from abc import ABCMeta, abstractmethod
from torch_geometric.nn import MessagePassing
from torch_scatter import scatter

from diffab.modules.common.layers import (
    Distance,
    Sphere, 
    ExpNormalSmearing,
    NeighborEmbedding,
    EdgeEmbedding,
    VecLayerNorm,
    CosineCutoff,
    act_class_mapping
)

class ViS_MP(MessagePassing):
    """
    Vector-Scalar Message Passing Layer (Modified PaiNN Block)
    
    Warning: This architecture assumes vectors are in Cartesian coordinates (l=1).
    It does not support higher-order spherical harmonics (l>1) correctly due to the 
    way invariant scalars are computed via dot products.
    """
    def __init__(
        self,
        num_heads,
        hidden_channels,
        cutoff,
        vecnorm_type,
        trainable_vecnorm,
        last_layer=False,
    ):
        super(ViS_MP, self).__init__(aggr="add", node_dim=0)
        assert hidden_channels % num_heads == 0, "Hidden channels must be divisible by num_heads"

        self.num_heads = num_heads
        self.hidden_channels = hidden_channels
        self.head_dim = hidden_channels // num_heads
        self.last_layer = last_layer

        self.layernorm = nn.LayerNorm(hidden_channels)
        self.vec_layernorm = VecLayerNorm(hidden_channels, trainable=trainable_vecnorm, norm_type=vecnorm_type)
        
        self.act = nn.SiLU()
        self.attn_activation = nn.SiLU()
        
        self.cutoff = CosineCutoff(cutoff)

        # 向量投影：生成 V, U, W 三个向量分量
        self.vec_proj = nn.Linear(hidden_channels, hidden_channels * 3, bias=False)
        
        # 标量特征的 Attention Projections
        self.q_proj = nn.Linear(hidden_channels, hidden_channels)
        self.k_proj = nn.Linear(hidden_channels, hidden_channels)
        self.v_proj = nn.Linear(hidden_channels, hidden_channels)
        
        # 边缘特征到 Attention 的映射
        self.dk_proj = nn.Linear(hidden_channels, hidden_channels)
        self.dv_proj = nn.Linear(hidden_channels, hidden_channels)
        
        # 向量混合门控
        self.s_proj = nn.Linear(hidden_channels, hidden_channels * 2)
        
        if not self.last_layer:
            self.f_proj = nn.Linear(hidden_channels, hidden_channels)
            self.w_src_proj = nn.Linear(hidden_channels, hidden_channels, bias=False)
            self.w_trg_proj = nn.Linear(hidden_channels, hidden_channels, bias=False)

        self.o_proj = nn.Linear(hidden_channels, hidden_channels * 3)
        
        self.reset_parameters()
        
    @staticmethod
    def vector_rejection(vec, d_ij):
        """
        计算向量 vec 在方向 d_ij 上的拒绝向量 (Rejection)。
        v_rej = v - proj_d(v) = v - (v . d) * d
        Assumes d_ij is unit norm.
        """
        # vec: (E, 3, C), d_ij: (E, 3) -> unsqueeze -> (E, 3, 1)
        # dot: (vec * d_ij).sum(1) -> (E, C)
        vec_proj = (vec * d_ij.unsqueeze(2)).sum(dim=1, keepdim=True)
        return vec - vec_proj * d_ij.unsqueeze(2)

    def reset_parameters(self):
        self.layernorm.reset_parameters()
        self.vec_layernorm.reset_parameters()
        
        gain = 0.1
        nn.init.xavier_uniform_(self.q_proj.weight, gain)
        self.q_proj.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.k_proj.weight, gain)
        self.k_proj.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.v_proj.weight, gain)
        self.v_proj.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.o_proj.weight, gain)
        self.o_proj.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.s_proj.weight, gain)
        self.s_proj.bias.data.fill_(0)
        
        if not self.last_layer:
            nn.init.xavier_uniform_(self.f_proj.weight, gain)
            self.f_proj.bias.data.fill_(0)
            nn.init.xavier_uniform_(self.w_src_proj.weight, gain)
            nn.init.xavier_uniform_(self.w_trg_proj.weight, gain)

        nn.init.xavier_uniform_(self.vec_proj.weight, gain)
        nn.init.xavier_uniform_(self.dk_proj.weight, gain)
        self.dk_proj.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.dv_proj.weight, gain)
        self.dv_proj.bias.data.fill_(0)

        
    def forward(self, x, vec, edge_index, r_ij, f_ij, d_ij):
        # x: (N, C), vec: (N, 3, C)
        x = self.layernorm(x)
        vec = self.vec_layernorm(vec)
        
        q = self.q_proj(x).reshape(-1, self.num_heads, self.head_dim)
        k = self.k_proj(x).reshape(-1, self.num_heads, self.head_dim)
        v = self.v_proj(x).reshape(-1, self.num_heads, self.head_dim)
        dk = self.act(self.dk_proj(f_ij)).reshape(-1, self.num_heads, self.head_dim)
        dv = self.act(self.dv_proj(f_ij)).reshape(-1, self.num_heads, self.head_dim)
        
        # Vec update logic (PaiNN)
        vec1, vec2, vec3 = torch.split(self.vec_proj(vec), self.hidden_channels, dim=-1)
        
        # 计算旋转不变量 (Dot product invariant)
        # vec1, vec2: (N, 3, C). Sum over dim 1 (spatial/SH dim) -> (N, C)
        vec_dot = (vec1 * vec2).sum(dim=1) 
        
        x, vec_out = self.propagate(
            edge_index,
            q=q, k=k, v=v, dk=dk, dv=dv,
            vec=vec,
            r_ij=r_ij, d_ij=d_ij,
            size=None,
        )
        
        # Gated update
        o1, o2, o3 = torch.split(self.o_proj(x), self.hidden_channels, dim=1)
        
        # Scalar update: mixing existing scalar info with vector invariants
        dx = vec_dot * o2 + o3
        
        # Vector update: residual + scaled original + aggregated neighbors
        dvec = vec3 * o1.unsqueeze(1) + vec_out
        
        if not self.last_layer:
            df_ij = self.edge_updater(edge_index, vec=vec, d_ij=d_ij, f_ij=f_ij)
            return dx, dvec, df_ij
        else:
            return dx, dvec, None

    def message(self, q_i, k_j, v_j, vec_j, dk, dv, r_ij, d_ij):
        # Scalar Attention
        attn = (q_i * k_j * dk).sum(dim=-1)
        attn = self.attn_activation(attn) * self.cutoff(r_ij).unsqueeze(1)
        
        v_j = v_j * dv
        v_j = (v_j * attn.unsqueeze(2)).view(-1, self.hidden_channels)

        # Vector Mixing (PaiNN's core geometric update)
        # 将邻居的向量特征 vec_j 与边缘方向 d_ij 进行混合
        s1, s2 = torch.split(self.act(self.s_proj(v_j)), self.hidden_channels, dim=1)
        
        # vec_j: (E, 3, C)
        # d_ij: (E, 3) -> (E, 3, 1)
        # s1, s2: (E, C) -> (E, 1, C)
        vec_j = vec_j * s1.unsqueeze(1) + d_ij.unsqueeze(2) * s2.unsqueeze(1)
    
        return v_j, vec_j
    
    def edge_update(self, vec_i, vec_j, d_ij, f_ij):
        # 更新边缘特征 (invariant)
        w1 = self.vector_rejection(self.w_trg_proj(vec_i), d_ij)
        w2 = self.vector_rejection(self.w_src_proj(vec_j), -d_ij)
        w_dot = (w1 * w2).sum(dim=1) # Dot product
        df_ij = self.act(self.f_proj(f_ij)) * w_dot
        return df_ij

    def aggregate(self, features: Tuple[torch.Tensor, torch.Tensor], index: torch.Tensor, ptr: Optional[torch.Tensor], dim_size: Optional[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        x, vec = features
        x = scatter(x, index, dim=self.node_dim, dim_size=dim_size, reduce=self.aggr)
        vec = scatter(vec, index, dim=self.node_dim, dim_size=dim_size, reduce=self.aggr)
        return x, vec

    def update(self, inputs: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        return inputs
    
    
class AtomEmbedding(nn.Module):
    def __init__(self, 
                 feat_dim,
                 max_num_atoms,
                 max_aaa_types=6, 
                 max_num_neighbors=16,
                 lmax=1,  # 【Fixed】Force lmax=1 for PaiNN architecture
                 cutoff=5.0,
                 num_layers=6,
                 num_rbf=32,
                 trainable_rbf=False,
                 ):
        super().__init__()
        
        # 【Zegao】PaiNN 架构仅支持 lmax=1 (Cartesian vectors)
        # 强行使用 lmax>1 会导致数学错误（点积不是不变量）
        if lmax != 1:
            print(f"Warning: ViS_MP (PaiNN) architecture requires lmax=1 to be equivariant. Resetting lmax from {lmax} to 1.")
            lmax = 1
            
        self.lmax = lmax
        self.hidden_channels = feat_dim
        self.max_aaa_types = max_aaa_types
        self.cutoff = cutoff
        self.max_num_atoms = min(max_num_atoms, 5) # Backbone atoms usually
        self.max_num_neighbors = max_num_neighbors
        
        # Embeddings
        self.embedding = nn.Embedding(self.max_aaa_types + 1, feat_dim)
        
        # Geometry modules
        self.distance = Distance(cutoff, max_num_neighbors=self.max_num_neighbors)
        self.sphere = Sphere(l=lmax) # Returns (E, 3) for l=1
        self.distance_expansion = ExpNormalSmearing(cutoff, num_rbf, trainable_rbf)
        
        # Initial embeddings
        self.neighbor_embedding = NeighborEmbedding(feat_dim, num_rbf, cutoff, self.max_aaa_types).jittable()
        self.edge_embedding = EdgeEmbedding(num_rbf, feat_dim).jittable()
        
        # Layers
        self.vis_mp_layers = nn.ModuleList()
        vis_mp_kwargs = dict(
            num_heads=8, 
            hidden_channels=feat_dim, 
            cutoff=cutoff, 
            vecnorm_type='none', 
            trainable_vecnorm=False
        )
        for i in range(num_layers):
            is_last = (i == num_layers - 1)
            self.vis_mp_layers.append(ViS_MP(last_layer=is_last, **vis_mp_kwargs).jittable())

        self.out_norm = nn.LayerNorm(feat_dim)
        self.vec_out_norm = VecLayerNorm(feat_dim, trainable=False, norm_type='none')
        
        self.reset_parameters()
        
    def reset_parameters(self):
        self.embedding.reset_parameters()
        self.distance_expansion.reset_parameters()
        self.neighbor_embedding.reset_parameters()
        self.edge_embedding.reset_parameters()
        for layer in self.vis_mp_layers:
            layer.reset_parameters()
        self.out_norm.reset_parameters()
        self.vec_out_norm.reset_parameters()
        
    def forward(self, aa, res_nb, chain_nb, pos_atoms, mask_atoms, fragment_type, structure_mask=None, sequence_mask=None):
        """
        Input Shapes:
            pos_atoms: (N, L, A, 3)
            mask_atoms: (N, L, A)
        """
        
        # 1. Crop atoms
        pos_atoms = pos_atoms[:, :, :self.max_num_atoms]
        mask_atoms = mask_atoms[:, :, :self.max_num_atoms]
        
        # 2. Build Atom Types
        heavy_atoms = torch.arange(mask_atoms.size(-1), device=mask_atoms.device)
        aaa = torch.where(
            mask_atoms,
            heavy_atoms[None, None, :],
            torch.full(mask_atoms.shape, fill_value=self.max_aaa_types - 1, dtype=torch.long, device=mask_atoms.device)
        )
        
        if sequence_mask is not None:
            # Mask out unknown amino acids
            aaa = torch.where(
                (sequence_mask[:, :, None]) | (aaa == self.max_aaa_types - 1),
                aaa,
                torch.full(mask_atoms.shape, fill_value=self.max_aaa_types, dtype=torch.long, device=mask_atoms.device)
            )

        N, L, A = aaa.size()
        aaa_flat = aaa.view(N * L * A)
        aaa_flat = torch.clamp(aaa_flat, max=self.max_aaa_types)
        
        aaa_feat = self.embedding(aaa_flat) 
        
        # Zero out invalid atoms
        valid_atom_mask = (aaa != (self.max_aaa_types - 1)).reshape(N*L*A, 1)
        aaa_feat = torch.where(valid_atom_mask, aaa_feat, torch.zeros_like(aaa_feat))
        
        # 3. Build Graph
        # self.distance likely handles (N, L, A, 3) input correctly or needs flattening
        # Assuming typical implementation, it handles batching implicitly or explicit index offset
        edge_index, edge_weight, edge_vec = self.distance(pos_atoms, mask_atoms)
        
        if edge_index.size(1) == 0:
            # Return zeros if no edges
            vec = torch.zeros(aaa_feat.size(0), 3, aaa_feat.size(1), device=mask_atoms.device)
            return {'aaa_feat': aaa_feat, 'vec': vec, 'mask_atoms': mask_atoms}
        
        # 4. Apply Structure Mask (Anti-Leakage)
        if structure_mask is not None:
            # 计算扁平索引对应的残基索引
            # edge_index is global index [0, N*L*A)
            atom_idx_global = edge_index
            
            # Map global atom index to (Batch, Residue)
            # 假设平铺结构是 Batch-major
            atoms_per_sample = L * A
            b_idx = atom_idx_global // atoms_per_sample
            r_idx = (atom_idx_global % atoms_per_sample) // A
            
            # Clamp to safe range (handles potential padding/out-of-bound in obscure cases)
            b_idx = torch.clamp(b_idx, 0, N - 1)
            r_idx = torch.clamp(r_idx, 0, L - 1)
            
            # Only keep edges where BOTH residues are in the structure mask (Known <-> Known)
            # This effectively isolates Unknown residues, preventing leakage from Ground Truth.
            mask_src = structure_mask[b_idx[0], r_idx[0]]
            mask_trg = structure_mask[b_idx[1], r_idx[1]]
            valid_edges = mask_src & mask_trg
            
            edge_index = edge_index[:, valid_edges]
            edge_weight = edge_weight[valid_edges]
            edge_vec = edge_vec[valid_edges]
            
            if edge_index.size(1) == 0:
                vec = torch.zeros(aaa_feat.size(0), 3, aaa_feat.size(1), device=mask_atoms.device)
                return {'aaa_feat': aaa_feat, 'vec': vec, 'mask_atoms': mask_atoms}

        # 5. Precompute Edge Features
        edge_attr = self.distance_expansion(edge_weight)
        
        # Normalize and Compute Spherical Harmonics
        # For l=1, Sphere(vec) should return vec itself (normalized)
        norm = torch.norm(edge_vec, dim=1, keepdim=True).clamp(min=1e-8)
        edge_vec = edge_vec / norm
        edge_vec = self.sphere(edge_vec) # shape: (E, 3) since lmax=1
        
        # 6. Initialize Features
        aaa_feat = self.neighbor_embedding(aaa_flat, aaa_feat, edge_index, edge_weight, edge_attr)
        edge_attr = self.edge_embedding(edge_index, edge_attr, aaa_feat)
        
        # Init Vectors (N_nodes, 3, C)
        vec = torch.zeros(aaa_feat.size(0), 3, aaa_feat.size(1), device=mask_atoms.device)

        # 7. Message Passing
        for layer in self.vis_mp_layers:
            dx, dvec, dedge_attr = layer(aaa_feat, vec, edge_index, edge_weight, edge_attr, edge_vec)
            aaa_feat = aaa_feat + dx
            vec = vec + dvec
            if dedge_attr is not None:
                edge_attr = edge_attr + dedge_attr
        
        # 8. Output Norm
        aaa_feat = self.out_norm(aaa_feat)
        vec = self.vec_out_norm(vec)
        
        return {
            'aaa_feat': aaa_feat,
            'vec': vec,
            'mask_atoms': mask_atoms,
        }