import torch
import torch.nn as nn
import torch.nn.functional as F
import functools
from tqdm.auto import tqdm
import math

from diffab.modules.common.geometry import apply_rotation_to_vector, quaternion_1ijk_to_rotation_matrix
from diffab.modules.common.so3 import so3vec_to_rotation, rotation_to_so3vec, random_uniform_so3
from diffab.modules.encoders.dit import GeometricDiTBlock, RotaryEmbedding
# from diffab.modules.diffusion.dit_eps_net import DiTEpsilonNet, DiTEpsilonNetWithCrossAttention
from .transition import RotationTransition, PositionTransition, AminoacidCategoricalTransition
from diffab.utils.adaln_trace import AdaLNTraceRecorder


def rotation_matrix_cosine_loss(R_pred, R_true):
    """
    Args:
        R_pred: (*, 3, 3).
        R_true: (*, 3, 3).
    Returns:
        Per-matrix losses, (*, ).
    """
    size = list(R_pred.shape[:-2])
    ncol = R_pred.numel() // 3

    RT_pred = R_pred.transpose(-2, -1).reshape(ncol, 3) # (ncol, 3)
    RT_true = R_true.transpose(-2, -1).reshape(ncol, 3) # (ncol, 3)

    ones = torch.ones([ncol, ], dtype=torch.long, device=R_pred.device)
    loss = F.cosine_embedding_loss(RT_pred, RT_true, ones, reduction='none')  # (ncol*3, )
    loss = loss.reshape(size + [3]).sum(dim=-1)    # (*, )
    return loss

# Maps diffusion timestep beta to a high-dimensional embedding.
class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_dim, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_dim, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        # Standard sinusoidal timestep embedding
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        return self.mlp(t_freq)
    

class EpsilonNetGeometricDiT(nn.Module):
    def __init__(
        self,
        res_feat_dim,
        pair_feat_dim,
        num_layers,
        hidden_dim=256,
        block_opts=None,
        use_final_adaln=True,
        use_diffusion_time_in_heads=False,
        # RoPE options (disabled by default for backward compatibility)
        use_rope=False,
        rope_base=10000.0,
        rope_chain_offset=1024,
    ):
        super().__init__()
        block_opts = dict(block_opts or {})
        # Ablation: match FullDPM/EpsilonNet by appending [beta, sin(beta), cos(beta)] at output heads;
        # requires block AdaLN and final AdaLN to be off.
        self.use_diffusion_time_in_heads = use_diffusion_time_in_heads
        self.use_final_adaln = use_final_adaln
        if self.use_diffusion_time_in_heads and self.use_final_adaln:
            raise ValueError('use_diffusion_time_in_heads and use_final_adaln cannot both be True')

        use_adaln_blocks = block_opts.get('use_adaln', True)
        self._needs_timestep_embedder = bool(use_adaln_blocks or self.use_final_adaln)

        # RoPE: rotate Q/K once; shared (cos, sin) cache for all blocks.
        # rope_chain_offset: positions = chain_nb * offset + res_nb so chains are far apart in RoPE space
        # (consistent with same_chain semantics in pair features).
        self.use_rope = bool(use_rope)
        self.rope_chain_offset = int(rope_chain_offset)
        if self.use_rope:
            qk_dim = block_opts.get('query_key_dim', 32)
            self.rope = RotaryEmbedding(qk_dim, base=rope_base)
        else:
            self.rope = None

        # Input: fuse context residue features with current sequence embedding
        self.current_sequence_embedding = nn.Embedding(25, res_feat_dim)
        self.res_feat_mixer = nn.Sequential(
            nn.Linear(res_feat_dim * 2, res_feat_dim), nn.ReLU(),
            nn.Linear(res_feat_dim, res_feat_dim),
        )
        self.input_proj = nn.Linear(res_feat_dim, hidden_dim)
        
        # Geometric DiT transformer stack
        if self._needs_timestep_embedder:
            self.t_embedder = TimestepEmbedder(hidden_dim)
        else:
            self.t_embedder = None
        self.transformer_blocks = nn.ModuleList([
            GeometricDiTBlock(hidden_dim, pair_feat_dim, **block_opts) for _ in range(num_layers)
        ])
        
        # Output heads and optional final AdaLN
        if self.use_final_adaln:
            self.final_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
            self.final_adaLN_modulation = nn.Sequential(
                nn.SiLU(), nn.Linear(hidden_dim, 2 * hidden_dim)
            )
        else:
            self.final_norm = None
            self.final_adaLN_modulation = None

        head_in = hidden_dim + (3 if self.use_diffusion_time_in_heads else 0)
        # Output heads: when diffusion time is concatenated, matches dpm_full.EpsilonNet
        self.eps_crd_net = nn.Sequential(
            nn.Linear(head_in, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 3)
        )
        self.eps_rot_net = nn.Sequential(
            nn.Linear(head_in, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 3)
        )
        self.eps_seq_net = nn.Sequential(
            nn.Linear(head_in, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 20), nn.Softmax(dim=-1)
        )

    def forward(
        self,
        v_t,
        p_t,
        s_t,
        res_feat,
        pair_feat,
        beta,
        mask_generate,
        mask_res,
        *,
        adaln_recorder=None,
        timestep=None,
        # Positions for RoPE from batch['res_nb'] / batch['chain_nb']
        res_nb=None,
        chain_nb=None,
    ):
        N, L = mask_res.size()
        
        R = so3vec_to_rotation(v_t)
        
        # Mix residue and sequence embeddings
        res_feat_mixed = self.res_feat_mixer(torch.cat([res_feat, self.current_sequence_embedding(s_t)], dim=-1))
        x = self.input_proj(res_feat_mixed)
        if self.t_embedder is not None:
            t_emb = self.t_embedder(beta)
        else:
            t_emb = None

        # Shared RoPE cos/sin cache for all blocks
        rope_cache = None
        if self.use_rope and self.rope is not None:
            if res_nb is None:
                positions = torch.arange(L, device=mask_res.device, dtype=torch.long)
                positions = positions.unsqueeze(0).expand(N, L)
            else:
                positions = res_nb.long()
                if chain_nb is not None:
                    positions = positions + chain_nb.long() * self.rope_chain_offset
            rope_cache = self.rope(positions)
        
        # GeometricDiT blocks
        for i, block in enumerate(self.transformer_blocks):
            # R and p_t map to internal variable t in the block
            x = block(
                x,
                t_emb,
                R,
                p_t,
                pair_feat,
                mask_res,
                adaln_recorder=adaln_recorder,
                timestep=timestep,
                block_idx=i,
                rope_cache=rope_cache,
            )
            
        if self.use_final_adaln:
            shift, scale = self.final_adaLN_modulation(t_emb).chunk(2, dim=1)
            out_feat = self.final_norm(x) * (1 + scale[:, None, :]) + shift[:, None, :]
            if adaln_recorder is not None:
                t_int = None
                if timestep is not None:
                    try:
                        t_int = int(timestep[0].detach().item())
                    except Exception:
                        t_int = None
                beta_f = None
                try:
                    beta_f = float(beta[0].detach().item())
                except Exception:
                    beta_f = None
                adaln_recorder.log(
                    t=t_int,
                    beta=beta_f,
                    layer="final",
                    kind="final",
                    shift=shift[:, None, :],
                    scale=scale[:, None, :],
                    gate=None,
                )
        else:
            out_feat = x

        if self.use_diffusion_time_in_heads:
            t_embed = torch.stack([beta, torch.sin(beta), torch.cos(beta)], dim=-1)[:, None, :].expand(N, L, 3)
            in_feat = torch.cat([out_feat, t_embed], dim=-1)
        else:
            in_feat = out_feat

        eps_crd = self.eps_crd_net(in_feat)
        eps_pos = apply_rotation_to_vector(R, eps_crd)
        eps_pos = torch.where(mask_generate[..., None], eps_pos, 0.)

        eps_rot = self.eps_rot_net(in_feat)
        U = quaternion_1ijk_to_rotation_matrix(eps_rot)
        R_next = R @ U
        v_next = rotation_to_so3vec(R_next)
        v_next = torch.where(mask_generate[..., None], v_next, v_t)

        c_denoised = self.eps_seq_net(in_feat)

        return v_next, R_next, eps_pos, c_denoised

class DiTFullDPM(nn.Module):
    """Full DiT-based Diffusion Process Model"""
    
    def __init__(self, res_feat_dim, pair_feat_dim, num_steps=100, eps_net_opt={}, 
                 use_cross_attention=False, position_mean=[0.0, 0.0, 0.0], position_scale=[10.0],):
        super().__init__()
        self.res_feat_dim = res_feat_dim
        self.pair_feat_dim = pair_feat_dim
        self.num_steps = num_steps
        
        # Choose EpsilonNet variant
        num_layers = eps_net_opt.get('num_layers', 6)
        hidden_dim = eps_net_opt.get('hidden_dim', 256)
        block_opts = eps_net_opt.get('block_opts', {})
        use_final_adaln = eps_net_opt.get('use_final_adaln', True)
        use_diffusion_time_in_heads = eps_net_opt.get('use_diffusion_time_in_heads', False)
        # RoPE hyperparameters (off by default)
        use_rope = eps_net_opt.get('use_rope', False)
        rope_base = eps_net_opt.get('rope_base', 10000.0)
        rope_chain_offset = eps_net_opt.get('rope_chain_offset', 1024)
        # use_cross_attention kept for YAML compatibility; same epsilon net as the default branch
        self.eps_net = EpsilonNetGeometricDiT(
            res_feat_dim,
            pair_feat_dim,
            num_layers=num_layers,
            hidden_dim=hidden_dim,
            block_opts=block_opts,
            use_final_adaln=use_final_adaln,
            use_diffusion_time_in_heads=use_diffusion_time_in_heads,
            use_rope=use_rope,
            rope_base=rope_base,
            rope_chain_offset=rope_chain_offset,
        )
        
        # Transition modules
        self.trans_rot = RotationTransition(num_steps)
        self.trans_pos = PositionTransition(num_steps)
        self.trans_seq = AminoacidCategoricalTransition(num_steps, num_classes=20)  # 22 amino acid types (0-21, including UNK)
        
        # Dummy tensor for device management
        self.register_buffer('position_mean', torch.FloatTensor(position_mean).view(1, 1, -1))
        self.register_buffer('position_scale', torch.FloatTensor(position_scale).view(1, 1, -1))
        self.register_buffer('_dummy', torch.empty([0, ]))

        
    def _normalize_position(self, p):
        p_norm = (p - self.position_mean) / self.position_scale
        return p_norm
    
    def _unnormalize_position(self, p_norm):
        p = p_norm * self.position_scale + self.position_mean
        return p
    
    def forward(self, v_0, p_0, s_0, res_feat, pair_feat, mask_generate, mask_res,
                denoise_structure=True, denoise_sequence=True,
                # res_nb / chain_nb for RoPE
                res_nb=None, chain_nb=None):
        """
        Training forward pass
        """
        N, L = res_feat.shape[:2]
        p_0 = self._normalize_position(p_0)
        
        # Sample random timestep
        t = torch.randint(0, self.num_steps, [N, ], dtype=torch.long, device=self._dummy.device)
        
        
        if denoise_structure:
            # Add noise to rotation
            R_0 = so3vec_to_rotation(v_0)
            v_noisy, _ = self.trans_rot.add_noise(v_0, mask_generate, t)
            # Add noise to positions
            p_noisy, eps_p = self.trans_pos.add_noise(p_0, mask_generate, t)
        else:
            R_0 = so3vec_to_rotation(v_0)
            v_noisy = v_0.clone()
            p_noisy = p_0.clone()
            eps_p = torch.zeros_like(p_noisy)

        if denoise_sequence:
            # Add noise to sequence
            _, s_noisy = self.trans_seq.add_noise(s_0, mask_generate, t)
        else:
            s_noisy = s_0.clone()

        beta = self.trans_pos.var_sched.betas[t]
        v_pred, R_pred, eps_p_pred, c_denoised = self.eps_net(
            v_noisy, p_noisy, s_noisy, res_feat, pair_feat, beta, mask_generate, mask_res,
            res_nb=res_nb, chain_nb=chain_nb,
        )   # (N, L, 3), (N, L, 3, 3), (N, L, 3), (N, L, 20), (N, L)

        loss_dict = {}

        # Rotation loss
        loss_rot = rotation_matrix_cosine_loss(R_pred, R_0) # (N, L)
        loss_rot = (loss_rot * mask_generate).sum() / (mask_generate.sum().float() + 1e-8)
        loss_dict['rot'] = loss_rot

        # Position loss
        loss_pos = F.mse_loss(eps_p_pred, eps_p, reduction='none').sum(dim=-1)  # (N, L)
        loss_pos = (loss_pos * mask_generate).sum() / (mask_generate.sum().float() + 1e-8)
        loss_dict['pos'] = loss_pos

        # Sequence categorical loss
        post_true = self.trans_seq.posterior(s_noisy, s_0, t)
        log_post_pred = torch.log(self.trans_seq.posterior(s_noisy, c_denoised, t) + 1e-8)
        kldiv = F.kl_div(
            input=log_post_pred, 
            target=post_true, 
            reduction='none',
            log_target=False
        ).sum(dim=-1)    # (N, L)
        loss_seq = (kldiv * mask_generate).sum() / (mask_generate.sum().float() + 1e-8)
        loss_dict['seq'] = loss_seq

        return loss_dict
    
    @torch.no_grad()
    def sample(self, v, p, s, res_feat, pair_feat, mask_generate, mask_res, 
               sample_structure=True, sample_sequence=True, pbar=False,
               # res_nb / chain_nb for RoPE
               res_nb=None, chain_nb=None,
               **kwargs):
        """
        Sampling process
        """
        N, L = v.shape[:2]
        p = self._normalize_position(p)
        
        # Initialize with random values for residues to be generated
        if sample_structure:
            v_rand = random_uniform_so3([N, L], device=self._dummy.device)
            p_rand = torch.randn_like(p)
            v_init = torch.where(mask_generate[:, :, None].expand_as(v), v_rand, v)
            p_init = torch.where(mask_generate[:, :, None].expand_as(p), p_rand, p)
        else:
            v_init, p_init = v, p
            
        if sample_sequence:
            s_rand = torch.randint_like(s, low=0, high=19)  
            s_init = torch.where(mask_generate, s_rand, s)
        else:
            s_init = s
        
        # Initialize trajectory
        traj = {self.num_steps: (v_init, self._unnormalize_position(p_init), s_init)}
        
        # Setup progress bar
        if pbar:
            pbar = functools.partial(tqdm, total=self.num_steps, desc='Sampling')
        else:
            pbar = lambda x: x
        
        # Denoising loop
        adaln_trace_path = kwargs.get("adaln_trace_path", None)
        adaln_recorder = AdaLNTraceRecorder() if adaln_trace_path else None
        for t in pbar(range(self.num_steps, 0, -1)):
            v_t, p_t, s_t = traj[t]
            p_t = self._normalize_position(p_t)
            
            # Get beta for current timestep
            beta = self.trans_pos.var_sched.betas[t].expand([N, ])
            t_tensor = torch.full([N, ], fill_value=t, dtype=torch.long, device=self._dummy.device)
            
            # Predict noise
            v_next, R_next, eps_p, c_denoised = self.eps_net(
                v_t,
                p_t,
                s_t,
                res_feat,
                pair_feat,
                beta,
                mask_generate,
                mask_res,
                adaln_recorder=adaln_recorder,
                timestep=t_tensor,
                res_nb=res_nb,
                chain_nb=chain_nb,
            )
            
            # Apply denoising
            v_next = self.trans_rot.denoise(v_t, v_next, mask_generate, t_tensor)
            p_next = self.trans_pos.denoise(p_t, eps_p, mask_generate, t_tensor)
            _, s_next = self.trans_seq.denoise(s_t, c_denoised, mask_generate, t_tensor)
            
            # Apply sampling flags
            if not sample_structure:
                v_next, p_next = v_t, p_t
            if not sample_sequence:
                s_next = s_t
            
            # Update trajectory
            traj[t-1] = (v_next, self._unnormalize_position(p_next), s_next)
            traj[t] = tuple(x.cpu() for x in traj[t])  # Move to CPU to save memory

        # After sampling, write AdaLN trace CSV if requested
        if adaln_recorder is not None and adaln_trace_path:
            adaln_recorder.to_csv(adaln_trace_path)
        return traj
    
    @torch.no_grad()
    def optimize(self, v, p, s, opt_step, res_feat, pair_feat, mask_generate, mask_res,
                 sample_structure=True, sample_sequence=True, pbar=False,
                 # res_nb / chain_nb for RoPE
                 res_nb=None, chain_nb=None,
                 **kwargs):
        """
        Optimization process (add noise then denoise)
        """
        N, L = v.shape[:2]
        p = self._normalize_position(p)
        t = torch.full([N, ], fill_value=opt_step, dtype=torch.long, device=self._dummy.device)
        
        # Add noise to residues to be optimized
        if sample_structure:
            v_noisy, _ = self.trans_rot.add_noise(v, mask_generate, t)
            p_noisy, _ = self.trans_pos.add_noise(p, mask_generate, t)
            v_init = torch.where(mask_generate[:, :, None].expand_as(v), v_noisy, v)
            p_init = torch.where(mask_generate[:, :, None].expand_as(p), p_noisy, p)
        else:
            v_init, p_init = v, p
            
        if sample_sequence:
            _, s_noisy = self.trans_seq.add_noise(s, mask_generate, t)
            s_init = torch.where(mask_generate, s_noisy, s)
        else:
            s_init = s
        
        # Initialize trajectory
        traj = {opt_step: (v_init, self._unnormalize_position(p_init), s_init)}
        
        # Setup progress bar
        if pbar:
            pbar = functools.partial(tqdm, total=opt_step, desc='Optimizing')
        else:
            pbar = lambda x: x
        
        # Denoising loop
        adaln_trace_path = kwargs.get("adaln_trace_path", None)
        adaln_recorder = AdaLNTraceRecorder() if adaln_trace_path else None
        for t in pbar(range(opt_step, 0, -1)):
            v_t, p_t, s_t = traj[t]
            p_t = self._normalize_position(p_t)
            
            # Get beta for current timestep
            beta = self.trans_pos.var_sched.betas[t].expand([N, ])
            t_tensor = torch.full([N, ], fill_value=t, dtype=torch.long, device=self._dummy.device)
            
            # Predict noise
            v_next, R_next, eps_p, c_denoised = self.eps_net(
                v_t,
                p_t,
                s_t,
                res_feat,
                pair_feat,
                beta,
                mask_generate,
                mask_res,
                adaln_recorder=adaln_recorder,
                timestep=t_tensor,
                res_nb=res_nb,
                chain_nb=chain_nb,
            )
            
            # Apply denoising
            v_next = self.trans_rot.denoise(v_t, v_next, mask_generate, t_tensor)
            p_next = self.trans_pos.denoise(p_t, eps_p, mask_generate, t_tensor)
            _, s_next = self.trans_seq.denoise(s_t, c_denoised, mask_generate, t_tensor)
            
            # Apply sampling flags
            if not sample_structure:
                v_next, p_next = v_t, p_t
            if not sample_sequence:
                s_next = s_t
            
            # Update trajectory
            traj[t-1] = (v_next, self._unnormalize_position(p_next), s_next)
            traj[t] = tuple(x.cpu() for x in traj[t])  # Move to CPU to save memory

        # After optimize, write AdaLN trace CSV if requested
        if adaln_recorder is not None and adaln_trace_path:
            adaln_recorder.to_csv(adaln_trace_path)
        return traj 