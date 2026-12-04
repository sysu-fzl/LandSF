import math
import torch
from torch import nn
from torchinfo import summary
import numpy as np



class TimeEmbedding(nn.Module):
    """time embedding module"""
    def __init__(self, dim: int, scale: float=30.0, embed_method: str='Gaussian'):
        super().__init__()
        self.dim = dim
        self.embed_method = embed_method
        inv_freq = torch.exp(
            torch.arange(0, dim, 2, dtype=torch.float32) *
            (-math.log(10000) / dim)
        )
        self.register_buffer("inv_freq", inv_freq)
        self.register_buffer("W", torch.randn(dim // 2) * scale)

    def forward(self, input):
        if self.embed_method == 'Gaussian':
            # Gaussian Random Fourier Features
            freq_proj = input[:, None] * self.W[None, :] * 2 * math.pi
            time_emb = torch.cat([torch.sin(freq_proj), torch.cos(freq_proj)], dim=-1)
        elif self.embed_method == 'Sinusoidal':
            # Sinusoidal Positional Encoding (Transformer-style)
            freq_proj = input[:, None].float() * self.inv_freq[None, :]
            time_emb = torch.cat([torch.sin(freq_proj), torch.cos(freq_proj)], dim=-1)
        else:
            raise ValueError(f"Unknown embed_method: {self.embed_method}. Choose 'Gaussian' or 'Sinusoidal'.")
        return time_emb


class Upsample(nn.Module):
    """Upsample features module"""
    def __init__(self, dim: int):
        super().__init__()
        self.conv = nn.ConvTranspose2d(dim, dim, kernel_size=4, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Downsample(nn.Module):
    """Downsample features module"""
    def __init__(self, dim: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels=dim,
                              out_channels=dim,
                              kernel_size=3,
                              stride=2,
                              padding=1)

    def forward(self, x):
        return self.conv(x)


class Block(nn.Module):
    """Basic component of ResNet block"""
    def __init__(self,
                 dim: int,
                 dim_out: int,
                 groups: int = 32,
                 dropout: float = 0):
        super().__init__()
        self.block = nn.Sequential(nn.GroupNorm(num_groups=groups, num_channels=dim),
                                   nn.SiLU(),
                                   nn.Dropout2d(dropout) if dropout != 0 else nn.Identity(),
                                   nn.Conv2d(in_channels=dim, out_channels=dim_out, kernel_size=3, padding=1))

    def forward(self, x):
        return self.block(x)


class ResNetBlock(nn.Module):
    """ResNet block with time embedding"""
    def __init__(self,
                 dim: int,
                 dim_out: int,
                 time_dim: int,
                 groups: int = 32,
                 dropout: float = 0):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, dim_out*2)
        )
        self.block1 = Block(dim, dim_out, groups=groups, dropout=dropout)
        self.block2 = Block(dim_out, dim_out, groups=groups)
        self.res_conv = nn.Conv2d(in_channels=dim, out_channels=dim_out, kernel_size=1) \
            if dim != dim_out else nn.Identity()

    def forward(self, x, time_embed=None):
        h = self.block1(x)
        if time_embed is not None:
            gamma, beta = self.mlp(time_embed).view(time_embed.shape[0], -1, 1, 1).chunk(2, dim=1)
            h = (1 + gamma) * h + beta
        h = self.block2(h)
        return h + self.res_conv(x)


class SelfAttention(nn.Module):
    """Self-attention module"""
    def __init__(self,
                 in_channel: int,
                 n_head: int = 1,
                 groups: int = 32):
        super().__init__()
        self.n_head = n_head
        self.norm = nn.GroupNorm(groups, in_channel)
        self.qkv = nn.Conv2d(in_channels=in_channel, out_channels=3*in_channel, kernel_size=1, bias=False)
        self.out = nn.Conv2d(in_channels=in_channel, out_channels=in_channel, kernel_size=1)

    def forward(self, x):
        batch_size, channel, height, width = x.shape
        head_dim = channel // self.n_head

        norm = self.norm(x)
        qkv = self.qkv(norm).view(batch_size, self.n_head, head_dim * 3, height, width)
        query, key, value = qkv.chunk(3, dim=2)

        attn = torch.einsum("bnchw, bncyx -> bnhwyx", query, key).contiguous() / math.sqrt(channel)
        attn = attn.view(batch_size, self.n_head, height, width, -1)
        attn = torch.softmax(attn, -1)
        attn = attn.view(batch_size, self.n_head, height, width, height, width)

        out = torch.einsum("bnhwyx, bncyx -> bnchw", attn, value).contiguous()
        out = self.out(out.view(batch_size, channel, height, width))
        return out + x


class ResNetAttnBlock(nn.Module):
    """ResNet plus self-attention block"""
    def __init__(self,
                 dim: int,
                 dim_out: int,
                 time_dim: int,
                 groups: int = 32,
                 dropout: float = 0,
                 with_attn: bool = False):
        super().__init__()
        self.with_attn = with_attn
        self.res_block = ResNetBlock(dim, dim_out, time_dim, groups, dropout)
        self.attn = None if not with_attn else SelfAttention(dim_out, groups=groups)

    def forward(self, x, time_embed=None):
        x = self.res_block(x, time_embed)
        if self.with_attn:
            x = self.attn(x)
        return x


class UNet(nn.Module):
    """U-Net denoiser

    A U-Net architecture used as the denoising backbone in diffusion models.
    The network consists of a downsampling path, middle bottleneck blocks,
    and an upsampling path with skip connections. It supports temporal
    conditioning via time embeddings and optional spatial self-attention.

    Args:
        img_size (int):
            The initial input height (and width, assuming square input) of the feature map.
            Used to determine which layers include attention and to compute resolution changes
            during downsampling and upsampling.

        in_channel (int):
            Number of input channels (e.g., 3 for RGB images, or 6 if concatenating conditions).

        out_channel (int):
            Number of output channels of the final convolution layer (usually same as input).

        embed_dim (int):
            Dimensionality of the time embedding vector, which conditions each block
            on the diffusion timestep or other temporal variable.

        norm_groups (int):
            Number of groups used in Group Normalization inside each block.

        dropout (float):
            Dropout rate applied within residual blocks to prevent overfitting.

        channel_mults (tuple):
            Channel expansion multipliers for each downsampling stage.
            For example, `(1, 2, 4, 8)` means that channels are scaled by these factors
            relative to `embed_dim` at each level.

        num_blocks (int):
            Number of residual-attention blocks (`ResNetAttnBlock`) per resolution level.
    """

    def __init__(
            self,
            img_size: int,
            in_channel: int,
            out_channel: int,
            embed_dim: int,
            norm_groups: int,
            dropout: float,
            channel_mults: tuple,
            num_blocks: int,
            embed_method: str = 'Gaussian',
    ):
        super().__init__()

        # MLP for time embedding
        self.time_mlp = nn.Sequential(
            TimeEmbedding(embed_dim, embed_method=embed_method),
            nn.Linear(embed_dim, embed_dim * 4),
            nn.SiLU(),
            nn.Linear(embed_dim * 4, embed_dim)
        )

        # hyperparameters for UNet
        num_mults = len(channel_mults)
        pre_channel = embed_dim
        feat_channel = [pre_channel]
        with_attn_height = [int(embed_dim/4), int(embed_dim/8)] # TODO: by own choice

        # Downsampling layers
        down = [nn.Conv2d(in_channel, embed_dim, kernel_size=3, padding=1)]
        for ind in range(num_mults):
            aft_channel = channel_mults[ind] * embed_dim
            use_attn = (img_size in with_attn_height)

            for _ in range(num_blocks):
                down.append(ResNetAttnBlock(pre_channel,
                                            aft_channel,
                                            embed_dim,
                                            norm_groups,
                                            dropout,
                                            with_attn=use_attn))
                feat_channel.append(aft_channel)
                pre_channel = aft_channel

            if ind != num_mults - 1:
                down.append(Downsample(pre_channel))
                feat_channel.append(pre_channel)
                img_size = img_size // 2
        self.down = nn.ModuleList(down)

        # Middle layers
        self.mid = nn.ModuleList([
            ResNetAttnBlock(pre_channel,
                            pre_channel,
                            embed_dim,
                            norm_groups,
                            dropout,
                            with_attn=True),
            ResNetAttnBlock(pre_channel,
                            pre_channel,
                            embed_dim,
                            norm_groups,
                            dropout,
                            with_attn=False)
            ])

        # Upsampling layers
        up = []
        for ind in reversed(range(num_mults)):
            aft_channel = channel_mults[ind] * embed_dim
            use_attn = (img_size in with_attn_height)

            for _ in range(0, num_blocks + 1):
                up.append(ResNetAttnBlock(pre_channel + feat_channel.pop(),
                                          aft_channel,
                                          embed_dim,
                                          norm_groups,
                                          dropout,
                                          with_attn=use_attn))
                pre_channel = aft_channel

            if ind != 0:
                up.append(Upsample(pre_channel))
                img_size = img_size * 2
        self.up = nn.ModuleList(up)

        # final convolution layer
        self.final_conv = Block(pre_channel, out_channel, norm_groups)

    def forward(self, x, time=None):
        time_embed = self.time_mlp(time) if time is not None else None

        feats = []
        for layer in self.down:
            if isinstance(layer, ResNetAttnBlock):
                x = layer(x, time_embed)
            else:
                x = layer(x)
            feats.append(x)

        for layer in self.mid:
            if isinstance(layer, ResNetAttnBlock):
                x = layer(x, time_embed)
            else:
                x = layer(x)

        for layer in self.up:
            if isinstance(layer, ResNetAttnBlock):
                skip_feat = feats.pop()

                if skip_feat.shape[-2:] != x.shape[-2:]:
                    skip_feat = torch.nn.functional.interpolate(
                        skip_feat,
                        size=x.shape[-2:],
                        mode='bilinear',
                        align_corners=False
                    )

                x = layer(torch.cat((x, skip_feat), dim=1), time_embed)
            else:
                x = layer(x)

        return self.final_conv(x)


class LinearNet(nn.Module):
    """denoiser for 1D data"""
    def __init__(self, in_channel, embed_dim, embed_method='Gaussian'):
        super().__init__()
        self.dim = in_channel
        self.num_layers = 2
        self.embed_dim = embed_dim

        self.embed = nn.Sequential(TimeEmbedding(embed_dim, embed_method=embed_method), nn.Linear(embed_dim, embed_dim))
        self.input = nn.Linear(in_channel, embed_dim)
        self.fc_all = nn.ModuleList([nn.Linear(embed_dim, embed_dim) for _ in range(self.num_layers)])
        self.output = nn.Linear(embed_dim, in_channel)
        self.bn = nn.ModuleList([nn.BatchNorm1d(embed_dim) for _ in range(self.num_layers)])
        self.act = nn.SiLU()

    def forward(self, x, time=None, sigma=None):
        embed = self.act(self.embed(time)) if time is not None else 0

        h = self.input(x)
        for i in range(self.num_layers):
            h = h + self.act(self.fc_all[i](h) + embed)
            h = self.bn[i](h)
        h = self.output(h)

        if sigma is not None:
            h = h / sigma[:, None]
        return h



if __name__ == "__main__":
    model = UNet(
            img_size=240,
            in_channel=2,
            out_channel=2,
            embed_dim=64,
            norm_groups=16,
            dropout=0.1,
            channel_mults=(1, 2),
            num_blocks=1,
    )
    x = torch.randn(1, 2, 240, 240)
    t = torch.randn(1)
    out = model(x, t)
    summary(model, input_data=(x, t), depth=4, col_names=("input_size", "output_size", "num_params", "trainable"), verbose=1)
    print(out.shape)

    # model_1d = LinearNet(10, 200)
    # x = torch.randn(2, 10)
    # t = torch.randn(1)
    # out = model_1d(x, t)
    # summary(model_1d, input_data=(x, t), depth=3, col_names=("input_size", "output_size", "num_params", "trainable"), verbose=1)
    # print(out.shape)

    # model_up = Upsample(64)
    # x = torch.randn(2, 64, 16, 16)
    # out = model_up(x)
    # summary(model_up, input_data=x, depth=2, col_names=("input_size", "output_size", "num_params", "trainable"), verbose=1)
    # print(out.shape)

    # model_down = Downsample(64)
    # x = torch.randn(2, 64, 32, 32)
    # out = model_down(x)
    # summary(model_down, input_data=x, depth=2, col_names=("input_size", "output_size", "num_params", "trainable"), verbose=1)
    # print(out.shape)

    # model_block = Block(dim=64, dim_out=128, groups=16, dropout=0.1)
    # x = torch.randn(2, 64, 32, 32)
    # out = model_block(x)
    # summary(model_block, input_data=x, depth=3, col_names=("input_size", "output_size", "num_params", "trainable"), verbose=1)
    # print(out.shape)

    # model_res_block = ResNetBlock(64, 128, 200, groups=16, dropout=0.1)
    # x = torch.randn(2, 64, 32, 32)
    # t = torch.randn(2, 200)
    # out = model_res_block(x, t)
    # summary(model_res_block, input_data=(x, t), depth=4, col_names=("input_size", "output_size", "num_params", "trainable"), verbose=1)
    # print(out.shape)

    # model_attn = SelfAttention(64, n_head=4, groups=16)
    # x = torch.randn(2, 64, 32, 32)
    # out = model_attn(x)
    # summary(model_attn, input_data=x, depth=2, col_names=("input_size", "output_size", "num_params", "trainable"), verbose=1)
    # print(out.shape)

    # model_res_attn = ResNetAttnBlock(64, 128, 200, with_attn=True)
    # x = torch.randn(2, 64, 32, 32)
    # t = torch.randn(2, 200)
    # out = model_res_attn(x, t)
    # summary(model_res_attn, input_data=(x, t), depth=4, col_names=("input_size", "output_size", "num_params", "trainable"), verbose=1)
    # print(out.shape)