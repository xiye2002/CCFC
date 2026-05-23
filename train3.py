class LocalMutualInformation:
    def __init__(self, window_sizes=[3, 5, 7], stride=3, epsilon=1e-10, temperature=0.1):
        super().__init__()
        self.window_sizes = window_sizes
        self.stride = stride
        self.epsilon = epsilon
        self.temperature = temperature

        # 为不同尺度的互信息添加可学习权重
        self.scale_weights = nn.Parameter(torch.ones(len(window_sizes)))

        # 添加通道注意力
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(1, 1, 1),
            nn.Sigmoid()
        )

    def extract_patches(self, feature, window_size):
        """
        从特征图中提取patches
        feature: [C, H, W]
        return: [C, window_size*window_size, L]
        """
        C, H, W = feature.shape
        feature = feature.unsqueeze(0)  # [1, C, H, W]

        # 使用unfold提取patches
        patches = F.unfold(
            feature,
            kernel_size=(window_size, window_size),
            stride=self.stride
        )  # [1, C*window_size*window_size, L]

        # 调整形状
        patches = patches.squeeze(0)  # [C*window_size*window_size, L]
        patches = patches.view(C, window_size * window_size, -1)  # [C, window_size*window_size, L]

        return patches

    def compute_local_mutual_information(self, features_group):
        """
        计算多尺度局部互信息
        features_group: [BN, C, H, W]
        """
        BN, C, H, W = features_group.shape
        multi_scale_mi_maps = []

        # 特征标准化
        features_mean = features_group.mean(dim=(2, 3), keepdim=True)
        features_std = features_group.std(dim=(2, 3), keepdim=True) + self.epsilon
        features_group = (features_group - features_mean) / features_std

        # 对每个尺度计算互信息
        for window_size in self.window_sizes:
            mi_maps = []
            for i in range(BN):
                feature = features_group[i]  # [C, H, W]
                mi_map = self.compute_single_scale_mi(feature, window_size)
                mi_maps.append(mi_map)
            mi_maps = torch.stack(mi_maps)  # [BN, C, H, W]
            multi_scale_mi_maps.append(mi_maps)

        # 加权融合不同尺度的互信息图
        scale_weights = F.softmax(self.scale_weights, dim=0)
        fused_mi_maps = sum(w * mi for w, mi in zip(scale_weights, multi_scale_mi_maps))

        return fused_mi_maps

    def compute_single_scale_mi(self, feature, window_size):
        """
        改进的单尺度互信息计算
        feature: [C, H, W]
        """
        C, H, W = feature.shape

        # 提取patches并添加位置编码
        patches = self.extract_patches(feature, window_size)  # [C, window_size*window_size, L]
        position_embedding = self.get_position_embedding(patches)
        patches = patches + position_embedding

        # 计算patch间的互信息
        L = patches.size(2)
        mi_values = []

        # 使用滑动窗口计算局部区域的互信息
        for l in range(L):
            # 获取当前patch及其邻域
            center_patch = patches[:, :, l]  # [C, window_size*window_size]
            neighbor_indices = self.get_neighbor_indices(l, L, window_size)
            neighbor_patches = patches[:, :, neighbor_indices]  # [C, window_size*window_size, N]

            # 计算中心patch与邻域patches的互信息
            mi = self.compute_mutual_information_with_neighbors(
                center_patch,
                neighbor_patches
            )
            mi_values.append(mi)

        mi_values = torch.stack(mi_values)  # [L]

        # 重建互信息图并应用空间注意力
        mi_map = self.reconstruct_mi_map(mi_values, C, H, W)
        mi_map = self.apply_spatial_attention(mi_map)

        return mi_map

    def get_position_embedding(self, patches):
        """
        添加位置编码
        """
        _, N, L = patches.shape
        position_ids = torch.arange(L, device=patches.device).unsqueeze(0)
        position_embeddings = nn.Embedding(L, N)(position_ids)
        return position_embeddings.permute(0, 2, 1)

    def get_neighbor_indices(self, index, total_length, window_size):
        """
        获取邻域patch的索引
        """
        radius = window_size // 2
        start = max(0, index - radius)
        end = min(total_length, index + radius + 1)
        indices = torch.arange(start, end, device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
        indices = indices[indices != index]  # 排除中心patch
        return indices

    def compute_mutual_information_with_neighbors(self, center, neighbors):
        """
        计算中心patch与邻域patches的互信息
        center: [C, N]
        neighbors: [C, N, K]
        """
        # 特征归一化
        center = F.normalize(center, dim=0)
        neighbors = F.normalize(neighbors, dim=0)

        # 计算相似度
        similarity = torch.mm(center.T, neighbors.view(-1, neighbors.size(-1))) / self.temperature

        # 计算概率分布
        p = F.softmax(similarity, dim=1)
        q = F.softmax(similarity, dim=0)

        # 计算互信息
        cross_entropy = -torch.mean(torch.sum(p * F.log_softmax(similarity, dim=1), dim=1))
        kl_div = F.kl_div(F.log_softmax(similarity, dim=1), q, reduction='batchmean')
        mi = cross_entropy - kl_div

        return torch.clamp(mi, -5, 5)

    def reconstruct_mi_map(self, mi_values, C, H, W):
        """
        重建互信息图
        mi_values: [L]
        """
        mi_map = torch.zeros((C, H, W), device=mi_values.device)
        count_map = torch.zeros((C, H, W), device=mi_values.device)

        idx = 0
        for h in range(0, H - self.window_sizes[0] + 1, self.stride):
            for w in range(0, W - self.window_sizes[0] + 1, self.stride):
                if idx >= len(mi_values):
                    break
                mi_val = mi_values[idx]
                mi_map[:, h:h + self.window_sizes[0], w:w + self.window_sizes[0]] += mi_val
                count_map[:, h:h + self.window_sizes[0], w:w + self.window_sizes[0]] += 1
                idx += 1

        # 平均重叠区域
        count_map = count_map.clamp(min=1)
        mi_map = mi_map / count_map

        return mi_map

    def apply_spatial_attention(self, mi_map):
        """
        应用空间注意力机制
        """
        # 计算空间注意力权重
        spatial_weights = self.channel_attention(mi_map.unsqueeze(1))

        # 应用注意力
        mi_map = mi_map * spatial_weights.squeeze(1)
        return mi_map