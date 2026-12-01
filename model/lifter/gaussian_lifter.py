import torch, torch.nn as nn
from mmseg.registry import MODELS
from .base_lifter import BaseLifter
from ..utils.safe_ops import safe_inverse_sigmoid, safe_sigmoid


@MODELS.register_module()
class GaussianLifter(BaseLifter):
    def __init__(
        self,
        num_anchor,
        embed_dims,
        anchor_grad=True,
        feat_grad=True,
        semantics=False,
        semantic_dim=None,
        include_opa=True,
        pts_init=False,
        xyz_activation="sigmoid",
        scale_activation="sigmoid",
        center_init="learned",
        pc_range=None,
        **kwargs,
    ):
        super().__init__()
        self.embed_dims = embed_dims
        self.pts_init = pts_init
        self.xyz_act = xyz_activation
        self.scale_act = scale_activation
        assert not (pts_init and anchor_grad)
        if center_init not in ("learned", "pseudo_lidar", "hybrid", "lidar"):
            raise ValueError(f"Unsupported center initialization: {center_init}")
        if pts_init and center_init != "learned":
            raise ValueError("Choose either pts_init or center_init")
        if center_init != "learned" and xyz_activation != "sigmoid":
            raise ValueError("Study point initialization requires Cartesian sigmoid XYZ")
        if center_init == "hybrid" and num_anchor % 2:
            raise ValueError("Hybrid requires an even Gaussian count")
        self.center_init = center_init
        self.pc_range = pc_range
        
        xyz = torch.rand(num_anchor, 3, dtype=torch.float)
        if xyz_activation == "sigmoid":
            xyz = safe_inverse_sigmoid(xyz)
            
        scale = torch.rand_like(xyz)
        if scale_activation == "sigmoid":
            scale = safe_inverse_sigmoid(scale)

        rots = torch.zeros(num_anchor, 4, dtype=torch.float)
        rots[:, 0] = 1

        if include_opa:
            opacity = safe_inverse_sigmoid(0.5 * torch.ones((num_anchor, 1), dtype=torch.float))
        else:
            opacity = torch.ones((num_anchor, 0), dtype=torch.float)

        if semantics:
            assert semantic_dim is not None
        else:
            semantic_dim = 0
        semantic = torch.randn(num_anchor, semantic_dim, dtype=torch.float)

        anchor = torch.cat([xyz, scale, rots, opacity, semantic], dim=-1)

        self.num_anchor = num_anchor
        self.anchor = nn.Parameter(
            anchor.clone(),
            requires_grad=anchor_grad,
        )
        self.anchor_init = anchor
        self.instance_feature = nn.Parameter(
            torch.zeros([self.anchor.shape[0], self.embed_dims]),
            requires_grad=feat_grad,
        )

    @torch.no_grad()
    def init_weights(self):
        self.anchor.copy_(self.anchor_init)
        if self.instance_feature.requires_grad:
            torch.nn.init.xavier_uniform_(self.instance_feature, gain=1)

    def forward(self, ms_img_feats, metas, center_diagnostics=False, **kwargs):
        batch_size = ms_img_feats[0].shape[0]
        instance_feature = torch.tile(
            self.instance_feature[None], (batch_size, 1, 1)
        )
        if self.pts_init or self.center_init != "learned":
            anchor = self.anchor[None].expand(batch_size, -1, -1)
            point_count = self.num_anchor // 2 if self.center_init == "hybrid" else self.num_anchor
            points = metas['anchor_points']
            if points.shape != (batch_size, point_count, 3) or points.dtype != torch.float32:
                raise ValueError(f"anchor_points must be float32 [B,{point_count},3]")
            xyz = safe_inverse_sigmoid(points) if self.xyz_act == "sigmoid" else points
            first = self.num_anchor - point_count
            replaced = torch.cat([xyz, anchor[:, first:, 3:]], dim=-1)
            anchor = torch.cat([anchor[:, :first], replaced], dim=1) if first else replaced
        else:
            anchor = torch.tile(self.anchor[None], (batch_size, 1, 1))

        outputs = {
            'rep_features': instance_feature,
            'representation': anchor,
            'anchor_init': self.anchor.clone()
        }
        if center_diagnostics:
            if self.pc_range is None:
                raise ValueError("Initial Cartesian center diagnostics require pc_range")
            bounds = anchor.new_tensor(self.pc_range)
            outputs['initial_means'] = safe_sigmoid(anchor[..., :3]) * (bounds[3:] - bounds[:3]) + bounds[:3]
        return outputs
