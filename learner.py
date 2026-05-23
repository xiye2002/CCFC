import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import math
from torch.nn.init import trunc_normal_
from detectron2.layers import Conv2d, get_norm
import fvcore.nn.weight_init as weight_init


class _DASPPConvBranch(nn.Module):
    """
    ConvNet block for building DenseASPP.
    """

    def __init__(self, in_channel, out_channel, inter_channel=None, dilation_rate=1, norm='BN'):
        super().__init__()

        if not inter_channel:
            inter_channel = in_channel // 2

        use_bias = norm == ""
        self.conv1 = Conv2d(
            in_channel,
            inter_channel,
            kernel_size=1,
            bias=use_bias,
            norm=get_norm(norm, inter_channel),
            activation=F.relu,
        )
        weight_init.c2_xavier_fill(self.conv1)

        self.conv2 = Conv2d(
            inter_channel,
            out_channel,
            kernel_size=3,
            stride=1,
            dilation=dilation_rate,
            padding=dilation_rate,
            bias=use_bias,
            norm=get_norm(norm, out_channel),
            activation=F.relu,
        )
        weight_init.c2_xavier_fill(self.conv2)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class DASPPBlock(nn.Module):
    def __init__(self):
        super(DASPPBlock, self).__init__()

        enc_last_channel = 512
        adap_channel = 512
        self.adap_layer = Conv2d(
            enc_last_channel,
            adap_channel,
            kernel_size=1,
            bias=False,
            norm=get_norm('BN', adap_channel),
            activation=F.relu,
        )
        weight_init.c2_xavier_fill(self.adap_layer)

        dilations = [2, 4, 8]
        self.convlayers = len(dilations)

        # must be divisible by 32 because of the group norm
        dil_branch_ch = math.ceil(adap_channel / self.convlayers / 32) * 32

        self.DASPP_Conv_Branches = []
        for idx, dilation in enumerate(dilations):
            this_conv_branch = _DASPPConvBranch(
                adap_channel + idx * dil_branch_ch,
                dil_branch_ch,
                inter_channel=adap_channel // 2,
                dilation_rate=dilation,
                norm="BN",
            )
            self.add_module("conv_brach_{}".format(idx + 1), this_conv_branch)
            self.DASPP_Conv_Branches.append(this_conv_branch)

        self.after_daspp = Conv2d(
            adap_channel + dil_branch_ch * self.convlayers,
            adap_channel,
            kernel_size=1,
            bias=False,
            norm=get_norm("BN", adap_channel),
            activation=F.relu,
        )
        weight_init.c2_xavier_fill(self.after_daspp)

    def forward(self, fea):
        fea = self.adap_layer(fea)

        out_fea = fea
        for idx, layer in enumerate(self.DASPP_Conv_Branches):
            dil_conv_fea = layer(out_fea)
            out_fea = torch.cat([dil_conv_fea, out_fea], dim=1)

        after_daspp_fea = self.after_daspp(out_fea)

        return after_daspp_fea


class CrossAttentionBlock(nn.Module):
    def __init__(self, embed_dim, use_layernorm=True):
        super(CrossAttentionBlock, self).__init__()
        self.q_proj = nn.Conv2d(embed_dim, embed_dim, kernel_size=1)
        self.k_proj = nn.Conv2d(embed_dim, embed_dim, kernel_size=1)
        self.v_proj = nn.Conv2d(embed_dim, embed_dim, kernel_size=1)
        self.out_proj = nn.Conv2d(embed_dim, embed_dim, kernel_size=1)
        self.use_layernorm = use_layernorm
        if use_layernorm:
            self.norm = nn.LayerNorm(embed_dim)

    def forward(self, A, B):
        """
        A: (N, C, H, W)   → token 特征，作 K/V
        B: (N, C, H, W) → 图像特征，作 Q
        """
        N, C, H, W = B.shape

        # 1. Q from B
        q = self.q_proj(B)  # (N, C, H, W)
        q = q.flatten(2).transpose(1, 2)  # (N, H*W, C)

        # 2. K, V from A
        k = self.k_proj(A)  # (N, C, H, W)
        k = k.flatten(2).transpose(1, 2)  # (N, H*W, C)
        v = self.v_proj(A)  # (N, C, H, W)
        v = v.flatten(2).transpose(1, 2)  # (N, H*W, C)

        # 3. Attention
        attn = torch.matmul(q, k.transpose(-1, -2))  # (N, H*W, H*W)
        attn = attn / math.sqrt(C)
        attn = F.softmax(attn, dim=-1)

        out = torch.matmul(attn, v)  # (N, H*W, C)
        if self.use_layernorm:
            out = self.norm(out)

        # 4. Reshape back to (N, C, H, W)
        out = out.transpose(1, 2).reshape(N, C, H, W)

        # 5. Output projection + residual
        out = self.out_proj(out) + B  # 残差连接
        return out


class SCM(nn.Module):
    """
    Salient Co-object Mining (SCM) Module

    This module mines salient co-objects from group images by:
    1. Using DASPP to extract multi-scale contextual features
    2. Computing spatial attention to locate the most salient regions
    3. Generating channel-wise attention weights based on salient features
    """

    def __init__(self, input_channels=512):
        super().__init__()
        self.query_transform = nn.Conv2d(input_channels, input_channels, kernel_size=1, stride=1, padding=0)
        self.scale = 1.0 / (input_channels ** 0.5)
        self.conv = nn.Conv2d(input_channels, input_channels, kernel_size=1, stride=1, padding=0)

        self.channel_weight_layer = nn.Conv2d(input_channels, input_channels, kernel_size=1)
        self.adap_layer = Conv2d(512, 512, kernel_size=1)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.cross_attention = CrossAttentionBlock(embed_dim=512)
        self.daspp_block = DASPPBlock()
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(1024, 512, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )
        self.conv4 = nn.Conv2d(1024, 512, kernel_size=1)

    def forward(self, x5, imgs, co_gts=None):
        """
        Args:
            x5: High-level features from encoder [B, C, H, W]
            imgs: Input images [B, 3, H_img, W_img]
            co_gts: Ground truth masks (optional) [B, 1, H_img, W_img]

        Returns:
            F_a: Salient co-object features [B, C, H, W]
        """
        x5 = self.conv(x5) + x5
        B, C, H5, W5 = x5.size()
        fea = self.adap_layer(x5)
        x5_pool = self.global_pool(fea).expand_as(fea)
        x_query = torch.transpose(x5_pool, 1, 2).contiguous().view(-1, C)

        # Multi-scale contextual features via DASPP
        daspp_fea = self.daspp_block(x5)
        x_permuted = daspp_fea.permute(1, 0, 2, 3)
        x_key = x_permuted.contiguous().view(x_permuted.size(0), -1)
        F1_cross_F2 = self.cross_attention(daspp_fea, x5_pool)
        # Spatial attention computation
        x_w1 = torch.matmul(x_query, x_key) * self.scale
        x_w = x_w1.view(B * H5 * W5, B, H5 * W5)
        x_w = torch.max(x_w, -1).values
        x_w = x_w.mean(-1)
        x_w = x_w.view(B, -1)
        P = x_w.view(B, H5, W5)
        P = x_w.view(B, H5, W5).unsqueeze(1)

        # Locate most salient positions
        _, indices = P.view(B, -1).max(dim=1)
        indices_h = indices // W5
        indices_w = indices % W5

        # Feature fusion
        F_cat = torch.cat([daspp_fea, x5_pool], dim=1)
        F_final1 = self.fusion_conv(F_cat)
        F_final2 = F_final1 * F1_cross_F2

        # Extract salient features and generate channel weights
        selected_features = F_final2[torch.arange(B, device=F_final2.device), :, indices_h, indices_w]
        e_ap_hat = torch.mean(selected_features, dim=0, keepdim=True)
        e_ap_hat = e_ap_hat.unsqueeze(-1).unsqueeze(-1)
        w = self.channel_weight_layer(e_ap_hat)
        w1 = torch.sigmoid(w)
        w_cat = torch.cat((e_ap_hat, w1), dim=1)
        w_cat = self.conv4(w_cat)

        # Apply channel attention
        F_a = w_cat * F_final2

        return F_a


# Backward compatibility
HPNLearner = SCM

