import math
import torch
import torch.nn as nn
from torch.nn import functional as F

from learner import SCM
from Decoder import Decoder
from pvtv2 import pvt_v2_b5_


class CrossAttentionBlock(nn.Module):
    """Cross-attention block for feature refinement"""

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
        A: (N, C, H, W) → Key/Value features
        B: (N, C, H, W) → Query features
        """
        N, C, H, W = B.shape

        # Q from B
        q = self.q_proj(B)
        q = q.flatten(2).transpose(1, 2)

        # K, V from A
        k = self.k_proj(A)
        k = k.flatten(2).transpose(1, 2)
        v = self.v_proj(A)
        v = v.flatten(2).transpose(1, 2)

        # Attention
        attn = torch.matmul(q, k.transpose(-1, -2))
        attn = attn / math.sqrt(C)
        attn = F.softmax(attn, dim=-1)

        out = torch.matmul(attn, v)
        if self.use_layernorm:
            out = self.norm(out)

        # Reshape back
        out = out.transpose(1, 2).reshape(N, C, H, W)
        out = self.out_proj(out) + B
        return out


class FeatureProcessor(nn.Module):
    """Process features to target channels"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class CFI(nn.Module):
    """
    Cross-scale Feature Integration (CFI) Module

    Integrates salient co-object features with multi-scale encoder features
    through channel attention, spatial modulation, and cross-attention refinement.
    """

    def __init__(self):
        super().__init__()
        self.processor_x4 = FeatureProcessor(in_channels=512, out_channels=320)
        self.processor_x3 = FeatureProcessor(in_channels=512, out_channels=128)
        self.processor_x2 = FeatureProcessor(in_channels=512, out_channels=64)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Cross-attention blocks for feature refinement
        self.cross_model4 = CrossAttentionBlock(embed_dim=320)
        self.cross_model3 = CrossAttentionBlock(embed_dim=128)
        self.cross_model2 = CrossAttentionBlock(embed_dim=64)

    def forward(self, F_a, x4, x3, x2):
        """
        Args:
            F_a: Salient co-object features [B, 512, H, W]
            x4, x3, x2: Multi-scale encoder features

        Returns:
            F_4, F_3, F_2: Enhanced multi-scale features
        """
        # Upsample F_a to match encoder feature sizes
        F_a_x4 = F.interpolate(F_a, size=x4.shape[2:], mode='bilinear', align_corners=False)
        F_a_x3 = F.interpolate(F_a, size=x3.shape[2:], mode='bilinear', align_corners=False)
        F_a_x2 = F.interpolate(F_a, size=x2.shape[2:], mode='bilinear', align_corners=False)

        # Process to target channels
        processed_x4 = self.processor_x4(F_a_x4)
        processed_x3 = self.processor_x3(F_a_x3)
        processed_x2 = self.processor_x2(F_a_x2)

        # Generate channel attention weights
        w_x4 = self.global_pool(processed_x4)
        w_x3 = self.global_pool(processed_x3)
        w_x2 = self.global_pool(processed_x2)

        # Apply channel attention to encoder features
        F_4 = w_x4 * x4
        F_3 = w_x3 * x3
        F_2 = w_x2 * x2

        # Cross-attention refinement
        F_4_final = self.cross_model4(processed_x4, F_4)
        F_3_final = self.cross_model3(processed_x3, F_3)
        F_2_final = self.cross_model2(processed_x2, F_2)

        return F_4_final, F_3_final, F_2_final


class SimpleDecoder(nn.Module):
    """Simple decoder for middle prediction"""

    def __init__(self):
        super(SimpleDecoder, self).__init__()
        self.decoder = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, kernel_size=1, stride=1, padding=0)
        )

    def forward(self, x, H, W):
        x = self.decoder(x)
        x = F.interpolate(x, size=(H, W), mode='bilinear', align_corners=False)
        return [x]


class CoSODNet(nn.Module):
    """
    Co-Salient Object Detection Network

    Architecture:
    1. PVTv2-B5 Encoder: Extract multi-scale features
    2. SCM (Salient Co-object Mining): Mine salient co-objects from group images
    3. CFI (Cross-scale Feature Integration): Integrate salient features with encoder features
    4. Decoder: Generate final predictions
    """

    def __init__(self, cfg, mode='train'):
        super().__init__()
        self.mode = mode
        self.last_fea_name = cfg.MODEL.ENCODER.NAME[-1]
        self.gr_fea_name = cfg.MODEL.GROUP_ATTENTION.NAME[0]

        # Encoder
        self.encoder = pvt_v2_b5_(pretrained='/app/ssdb/liz/xjs/DMT/checkpoint/pvt_v2_b5.pth')

        # SCM: Salient Co-object Mining Module
        self.scm = SCM()

        # CFI: Cross-scale Feature Integration Module
        self.cfi = CFI()

        # Decoders
        self.decoder = Decoder()
        self.simple_decoder = SimpleDecoder()

    def featextract(self, imgs):
        """Extract multi-scale features from encoder"""
        pvt = self.encoder(imgs)
        x2 = pvt[0]
        x3 = pvt[1]
        x4 = pvt[2]
        x5 = pvt[3]
        return x5, x4, x3, x2

    def forward(self, imgs, co_gts=None, descriptions=None, text_features=None):
        """
        Args:
            imgs: Input images [B, 3, H, W]
            co_gts: Ground truth masks (optional) [B, 1, H, W]
            descriptions: Text descriptions (optional)
            text_features: Text features (optional)

        Returns:
            Dictionary containing:
                - final_pred: Final prediction [B, 1, H, W]
                - middle_pred: Middle prediction [B, 1, H, W]
                - F_a: Salient co-object features
                - Fea3, Fea2, Fea1: Multi-scale decoder features
        """
        NI, CI, H, W = imgs.size()

        # Step 1: Extract multi-scale features
        x5, x4, x3, x2 = self.featextract(imgs)

        # Step 2: SCM - Semantic Consensus Mining module
        F_a = self.scm(x5, imgs, co_gts)


        # Step 3: CFI - Consensus-driven Feature Interaction module
        F_4, F_3, F_2 = self.cfi(F_a, x4, x3, x2)

        # Step 4: Generate predictions
        preds1 = self.simple_decoder(F_a, H, W)
        middle_pred = preds1[-1]

        preds = self.decoder(F_a, F_4, F_3, F_2, H, W)
        final_pred = preds[-1]

        return {
            "final_pred": final_pred,
            "middle_pred": middle_pred,
            "F_a": F_a
        }
