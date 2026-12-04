import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device).float() / half)
    args = t.float()[:, None] * freqs[None, :]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


def zero_init(module):
    nn.init.zeros_(module.weight)
    nn.init.zeros_(module.bias)
    return module


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, emb_dim, dropout):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.emb = nn.Linear(emb_dim, out_ch)
        self.norm2 = nn.GroupNorm(32, out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = zero_init(nn.Conv2d(out_ch, out_ch, 3, padding=1))
        if in_ch != out_ch:
            self.skip = nn.Conv2d(in_ch, out_ch, 1)
        else:
            self.skip = nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb(F.silu(emb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class AttnBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.norm = nn.GroupNorm(32, ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = zero_init(nn.Conv2d(ch, ch, 1))

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, c, h * w).unbind(1)
        q = q.transpose(1, 2)[:, None]
        k = k.transpose(1, 2)[:, None]
        v = v.transpose(1, 2)[:, None]
        out = F.scaled_dot_product_attention(q, k, v)
        out = out[:, 0].transpose(1, 2).reshape(b, c, h, w)
        return x + self.proj(out)


class ResAttn(nn.Module):
    def __init__(self, in_ch, out_ch, emb_dim, dropout, use_attn):
        super().__init__()
        self.res = ResBlock(in_ch, out_ch, emb_dim, dropout)
        self.attn = AttnBlock(out_ch) if use_attn else None

    def forward(self, x, emb):
        x = self.res(x, emb)
        if self.attn is not None:
            x = self.attn(x)
        return x


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x, emb):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x, emb):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNet(nn.Module):
    """DDPM-style UNet (Ho et al. 2020) that predicts the noise eps(x_t, t)."""

    def __init__(self, image_size=64, nc=3, base_ch=64, ch_mult=(1, 2, 2, 4),
                 num_res_blocks=2, attn_res=(16,), dropout=0.1):
        super().__init__()
        self.base_ch = base_ch
        emb_dim = base_ch * 4
        self.time_mlp = nn.Sequential(
            nn.Linear(base_ch, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        self.conv_in = nn.Conv2d(nc, base_ch, 3, padding=1)

        self.down = nn.ModuleList()
        skip_chs = [base_ch]
        ch = base_ch
        res = image_size
        for i in range(len(ch_mult)):
            out_ch = base_ch * ch_mult[i]
            for _ in range(num_res_blocks):
                self.down.append(ResAttn(ch, out_ch, emb_dim, dropout, res in attn_res))
                ch = out_ch
                skip_chs.append(ch)
            if i != len(ch_mult) - 1:
                self.down.append(Downsample(ch))
                skip_chs.append(ch)
                res = res // 2

        self.mid1 = ResAttn(ch, ch, emb_dim, dropout, True)
        self.mid2 = ResAttn(ch, ch, emb_dim, dropout, False)

        self.up = nn.ModuleList()
        for i in reversed(range(len(ch_mult))):
            out_ch = base_ch * ch_mult[i]
            for _ in range(num_res_blocks + 1):
                self.up.append(ResAttn(ch + skip_chs.pop(), out_ch, emb_dim, dropout, res in attn_res))
                ch = out_ch
            if i != 0:
                self.up.append(Upsample(ch))
                res = res * 2

        self.norm_out = nn.GroupNorm(32, ch)
        self.conv_out = zero_init(nn.Conv2d(ch, nc, 3, padding=1))

    def forward(self, x, t):
        emb = self.time_mlp(timestep_embedding(t, self.base_ch))
        h = self.conv_in(x)
        skips = [h]
        for layer in self.down:
            h = layer(h, emb)
            skips.append(h)
        h = self.mid1(h, emb)
        h = self.mid2(h, emb)
        for layer in self.up:
            if isinstance(layer, Upsample):
                h = layer(h, emb)
            else:
                h = layer(torch.cat([h, skips.pop()], dim=1), emb)
        return self.conv_out(F.silu(self.norm_out(h)))


def build_model(args):
    return UNet(
        image_size=args["image_size"],
        nc=args["nc"],
        base_ch=args["base_ch"],
        ch_mult=tuple(args["ch_mult"]),
        num_res_blocks=args["num_res_blocks"],
        attn_res=tuple(args["attn_res"]),
        dropout=args["dropout"],
    )


def model_args_from_config(config):
    return {
        "image_size": config.IMAGE_SIZE,
        "nc": config.NC,
        "base_ch": config.BASE_CH,
        "ch_mult": list(config.CH_MULT),
        "num_res_blocks": config.NUM_RES_BLOCKS,
        "attn_res": list(config.ATTN_RES),
        "dropout": config.DROPOUT,
    }
