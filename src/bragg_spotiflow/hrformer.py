"""HRFormer backbone in place of the Spotiflow U-Net (fit letter ``h``; Peyman, 30 December 2026).

HRFormer (Yuan et al., NeurIPS 2021) keeps a full-resolution branch through the whole network, adds coarser branches
step by step, and exchanges information between all branches after every module. Its blocks are local-window
self-attention followed by a feed-forward part with a 3 x 3 depthwise convolution. This file restates the official
backbone (github.com/HRNet/HRFormer, commit 1245b88, ``pose/mmpose/models/backbones/hrt.py`` with the settings of
``cls/configs/hrt/hrt_tiny.yaml`` or ``hrt_small.yaml``, see :data:`VARIANTS`) in plain PyTorch, because the official
code needs mmcv and mmpose.

What Spotiflow needs from a backbone is a list of feature maps, finest first, and their widths in
``out_channels_list``: the heatmap processor builds one head per map and the flow head reads the first map. The U-Net
gives five maps (256, 128, 64, 32 and 16 px for a 256 px frame) of which four are trained. This backbone gives the four
trained ones, at the widths of the U-Net's first four outputs, so the heads have the same size as before::

    frame (B, 1, 256, 256)
      stem: two 3 x 3 convolutions, 64 channels, BOTH with stride 1 (the official stem has stride 2 twice)
      stage 1: two bottleneck blocks, 256 channels, 256 px
      stage 2: 1 module,  branches at 256 and 128 px
      stage 3: 3 modules (small: 4), branches at 256, 128 and 64 px
      stage 4: 2 modules, branches at 256, 128, 64 and 32 px     (tiny: 18, 36, 72, 144 channels; small: 32, 64, 128, 256)
      1 x 1 convolution, normalization, ReLU to 32, 32, 64, 128 channels  ->  [F0, F1, F2, F3]

Differences from the official code, all deliberate:

* stem strides 1 and 1, one input channel, all four branches returned;
* GroupNorm where the official code has BatchNorm (a full-resolution frame leaves room for 1 to 4 frames per step on a
  16 GB GPU, too few for batch statistics); ``norm="batch"`` restores BatchNorm. Known side effect (review of 31
  December 2026, effect on the detector not measured): a group of 8 or more channels is centred as a whole, so the
  constant offsets that the feed-forward part gives its channels (it ends in a GELU) stay in the features, where
  BatchNorm would remove them channel by channel;
* the frame is padded to a multiple of the 7 px window at the bottom and the right only, and padded positions are
  masked as attention keys (the official code pads on both sides and without a mask). The last window of a branch
  therefore holds fewer real rows and columns than the others (4 of 7 at 256 px, 2 at 128, 1 at 64, 4 at 32);
* the relative position bias is added to the attention scores, as in the paper (the pose file of the cited commit has
  that addition commented out);
* the pre-normalization of the transformer blocks uses eps 1e-5 (official: 1e-6);
* coarse branches are brought to a finer grid by repeated 2 x bilinear steps written with slices; one step equals
  ``F.interpolate(scale_factor=2, mode="bilinear", align_corners=False)`` and has a deterministic gradient on the GPU.
  Two or three steps keep the position and the sum of a feature but are smoother than one 4 x or 8 x interpolation
  (an impulse peaks at 0.75 instead of 0.875 and 0.9375);
* each output branch ends in a 1 x 1 convolution, a normalization and a ReLU (the official backbone returns the
  branches as they are);
* no stochastic depth; convolutions keep PyTorch's default initialization, the attention layers and the position bias
  start from a truncated normal distribution (0.02);
* HRFormer-S only: the flow head of the Spotiflow model is normalized frame by frame (:func:`per_frame_flow_head`).
  The package's flow head has two BatchNorm layers. HRFormer-S needs the whole GPU for one frame, so a step is passed
  one frame at a time: those layers then normalize every training frame by its own statistics, while at validation
  they would use running averages that are dominated by the last few training frames. A GroupNorm with one channel
  per group computes the same numbers as BatchNorm on a single frame, in training and in evaluation alike, so the
  trained weights keep their meaning and validation sees what training saw. HRFormer-T keeps the BatchNorm layers
  (its fits pass two frames at a time).

FiLM: the two pre-normalization layers of every transformer block are :class:`LayerNorm2d` modules on ``(B, C, H, W)``
maps. :meth:`HRFormerBackbone.film_layers` lists them, and ``film.FiLMSpotiflow`` conditions them exactly as it
conditions the BatchNorm layers of the U-Net: ``(1 + gamma) y + beta`` after the normalization, zero at the start.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

VARIANTS = {"tiny": {"channels": (18, 36, 72, 144), "modules": (1, 3, 2)},
            "small": {"channels": (32, 64, 128, 256), "modules": (1, 4, 2)}}
# Normalization of the Spotiflow flow head under each variant: the package's BatchNorm, or one frame at a time.
FLOW_NORM = {"tiny": "batch", "small": "frame"}
FLOW_STATISTICS = ("running_mean", "running_var", "num_batches_tracked")      # buffers that only BatchNorm has
HEADS = (1, 2, 4, 8)             # attention heads per branch
WINDOW = 7                       # side of the attention window, pixels of the branch
MLP_RATIO = 4                    # width of the feed-forward part relative to the branch
BLOCKS = 2                       # transformer blocks per branch and module
STEM = 64                        # stem width; stage 1 has 4 x STEM channels
OUT_WIDTHS = (32, 32, 64, 128)   # widths of the first four U-Net outputs (Spotiflow `general` configuration)
INIT_STREAM = 4_000_037          # initialization stream of the backbone and its heads, separate from all others


def groups_for(channels: int) -> int:
    """Number of groups of a GroupNorm layer: the largest divisor of ``channels`` up to min(32, channels // 8)."""
    limit = max(1, min(32, channels // 8))
    return max(g for g in range(1, limit + 1) if channels % g == 0)


def make_norm(channels: int, kind: str) -> nn.Module:
    if kind == "group":
        return nn.GroupNorm(groups_for(channels), channels)
    if kind == "batch":
        return nn.BatchNorm2d(channels)
    raise ValueError(f"norm must be 'group' or 'batch', not {kind!r}")


class LayerNorm2d(nn.Module):
    """Layer normalization over the channels of every position of a ``(B, C, H, W)`` map."""

    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.num_features, self.eps = channels, eps
        self.weight, self.bias = nn.Parameter(torch.ones(channels)), nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x.permute(0, 2, 3, 1), (self.num_features,), self.weight, self.bias, self.eps).permute(0, 3, 1, 2)


def conv_norm(cin: int, cout: int, kernel: int, norm: str, stride: int = 1, groups: int = 1, act: bool = True) -> nn.Sequential:
    layers = [nn.Conv2d(cin, cout, kernel, stride, kernel // 2, groups=groups, bias=False), make_norm(cout, norm)]
    return nn.Sequential(*layers, nn.ReLU(inplace=True)) if act else nn.Sequential(*layers)


def upsample2(x: torch.Tensor) -> torch.Tensor:
    """Twice the rows and columns, bilinear with half-pixel centres (``align_corners=False``), edges clamped."""
    for dim in (2, 3):
        first, last = x.narrow(dim, 0, 1), x.narrow(dim, x.shape[dim] - 1, 1)
        before = torch.cat([first, x.narrow(dim, 0, x.shape[dim] - 1)], dim)     # x[i - 1], clamped
        after = torch.cat([x.narrow(dim, 1, x.shape[dim] - 1), last], dim)       # x[i + 1], clamped
        pair = torch.stack([0.25 * before + 0.75 * x, 0.75 * x + 0.25 * after], dim + 1)
        shape = list(x.shape)
        shape[dim] *= 2
        x = pair.reshape(shape)
    return x


class Upsample(nn.Module):
    """``2 ** steps`` times the rows and columns by repeated :func:`upsample2`."""

    def __init__(self, steps: int):
        super().__init__()
        self.steps = steps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for _ in range(self.steps):
            x = upsample2(x)
        return x


class Bottleneck(nn.Module):
    """Residual bottleneck of stage 1: 1 x 1, 3 x 3, 1 x 1 convolutions, output 4 x ``planes`` channels."""

    def __init__(self, cin: int, planes: int, norm: str):
        super().__init__()
        self.body = nn.Sequential(conv_norm(cin, planes, 1, norm), conv_norm(planes, planes, 3, norm), conv_norm(planes, 4 * planes, 1, norm, act=False))
        self.shortcut = conv_norm(cin, 4 * planes, 1, norm, act=False) if cin != 4 * planes else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.body(x) + self.shortcut(x))


def pad_to_window(x: torch.Tensor, window: int = WINDOW) -> torch.Tensor:
    """``(B, H, W, C)`` padded with zeros at the bottom and the right to multiples of ``window``."""
    h, w = x.shape[1:3]
    return F.pad(x, (0, 0, 0, (-w) % window, 0, (-h) % window))


def to_windows(x: torch.Tensor, window: int = WINDOW) -> torch.Tensor:
    """``(B, H, W, C)`` with H and W multiples of ``window`` -> ``(B * windows, window ** 2, C)``."""
    b, h, w, c = x.shape
    return x.view(b, h // window, window, w // window, window, c).permute(0, 1, 3, 2, 4, 5).reshape(-1, window * window, c)


def from_windows(t: torch.Tensor, b: int, h: int, w: int, window: int = WINDOW) -> torch.Tensor:
    """Inverse of :func:`to_windows`."""
    c = t.shape[-1]
    return t.view(b, h // window, w // window, window, window, c).permute(0, 1, 3, 2, 4, 5).reshape(b, h, w, c)


class WindowAttention(nn.Module):
    """Multi-head self-attention inside non-overlapping ``WINDOW`` x ``WINDOW`` windows, with a learned bias per
    relative position. Positions added by the padding are never attended to and their outputs are dropped."""

    def __init__(self, channels: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv, self.proj = nn.Linear(channels, 3 * channels), nn.Linear(channels, channels)
        self.position_bias = nn.Parameter(torch.zeros((2 * WINDOW - 1) ** 2, heads))
        rows, cols = torch.meshgrid(torch.arange(WINDOW), torch.arange(WINDOW), indexing="ij")
        coords = torch.stack([rows.flatten(), cols.flatten()])
        rel = coords[:, :, None] - coords[:, None, :] + WINDOW - 1
        self.register_buffer("position_index", rel[0] * (2 * WINDOW - 1) + rel[1], persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:                       # (B, C, H, W)
        b, c, h, w = x.shape
        t = pad_to_window(x.permute(0, 2, 3, 1))
        hp, wp = t.shape[1:3]
        tokens = to_windows(t)
        n, d = tokens.shape[0], c // self.heads
        q, k, v = self.qkv(tokens).reshape(n, WINDOW * WINDOW, 3, self.heads, d).permute(2, 0, 3, 1, 4).unbind(0)
        scores = (q * d ** -0.5) @ k.transpose(-2, -1)                        # (windows, heads, 49, 49)
        scores = scores + self.position_bias[self.position_index].permute(2, 0, 1)
        if (hp, wp) != (h, w):                                               # mask the padded positions as keys
            real = torch.zeros(1, hp, wp, 1, dtype=torch.bool, device=x.device)
            real[:, :h, :w] = True
            real = to_windows(real)[:, :, 0].repeat(b, 1)                    # (windows, 49)
            scores = scores.masked_fill(~real[:, None, None, :], float("-inf"))
        out = (scores.softmax(-1) @ v).transpose(1, 2).reshape(n, WINDOW * WINDOW, c)
        out = from_windows(self.proj(out), b, hp, wp)[:, :h, :w]
        return out.permute(0, 3, 1, 2)


class TransformerBlock(nn.Module):
    """Pre-normalized window attention, then a feed-forward part: 1 x 1 convolution to ``MLP_RATIO`` times the
    width, 3 x 3 depthwise convolution, 1 x 1 convolution back; each followed by a normalization and GELU, in the
    order of the reference (``MlpDWBN.forward``)."""

    def __init__(self, channels: int, heads: int, norm: str):
        super().__init__()
        hidden = channels * MLP_RATIO
        self.norm1, self.attn, self.norm2 = LayerNorm2d(channels), WindowAttention(channels, heads), LayerNorm2d(channels)
        self.mlp = nn.Sequential(nn.Conv2d(channels, hidden, 1), make_norm(hidden, norm), nn.GELU(),
                                 nn.Conv2d(hidden, hidden, 3, 1, 1, groups=hidden), make_norm(hidden, norm), nn.GELU(),
                                 nn.Conv2d(hidden, channels, 1), make_norm(channels, norm), nn.GELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class Module(nn.Module):
    """One multi-resolution module: ``BLOCKS`` transformer blocks on every branch, then every branch receives the
    sum of all branches brought to its grid and width."""

    def __init__(self, channels: tuple[int, ...], norm: str):
        super().__init__()
        n = len(channels)
        self.branches = nn.ModuleList(nn.Sequential(*(TransformerBlock(c, HEADS[i], norm) for _ in range(BLOCKS))) for i, c in enumerate(channels))
        rows = []
        for i in range(n):                                                    # receiving branch
            row = []
            for j in range(n):                                                # sending branch
                if j > i:                                                     # coarser -> finer
                    row.append(nn.Sequential(conv_norm(channels[j], channels[i], 1, norm, act=False), Upsample(j - i)))
                elif j == i:
                    row.append(nn.Identity())
                else:                                                         # finer -> coarser, one stride-2 step per level
                    steps = []
                    for k in range(i - j):
                        last = k == i - j - 1
                        steps += [conv_norm(channels[j], channels[j], 3, norm, stride=2, groups=channels[j], act=False),
                                  conv_norm(channels[j], channels[i] if last else channels[j], 1, norm, act=not last)]
                    row.append(nn.Sequential(*steps))
            rows.append(nn.ModuleList(row))
        self.fuse = nn.ModuleList(rows)

    def forward(self, xs: list[torch.Tensor]) -> list[torch.Tensor]:
        xs = [branch(x) for branch, x in zip(self.branches, xs)]
        return [F.relu(sum(self.fuse[i][j](xs[j]) for j in range(len(xs)))) for i in range(len(xs))]


class HRFormerBackbone(nn.Module):
    """``(B, 1, H, W)`` with H and W multiples of 8 -> four maps at H, H/2, H/4, H/8 with ``out_channels_list`` channels."""

    def __init__(self, variant: str = "tiny", norm: str = "group", in_channels: int = 1, out_widths: tuple[int, ...] = OUT_WIDTHS):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {tuple(VARIANTS)}")
        ch, modules = VARIANTS[variant]["channels"], VARIANTS[variant]["modules"]
        self.variant, self.norm = variant, norm
        self.stem = nn.Sequential(conv_norm(in_channels, STEM, 3, norm), conv_norm(STEM, STEM, 3, norm))
        self.stage1 = nn.Sequential(Bottleneck(STEM, STEM, norm), Bottleneck(4 * STEM, STEM, norm))
        self.transition1 = nn.ModuleList([conv_norm(4 * STEM, ch[0], 3, norm), conv_norm(4 * STEM, ch[1], 3, norm, stride=2)])
        self.stage2 = nn.ModuleList(Module(ch[:2], norm) for _ in range(modules[0]))
        self.transition2 = conv_norm(ch[1], ch[2], 3, norm, stride=2)
        self.stage3 = nn.ModuleList(Module(ch[:3], norm) for _ in range(modules[1]))
        self.transition3 = conv_norm(ch[2], ch[3], 3, norm, stride=2)
        self.stage4 = nn.ModuleList(Module(ch[:4], norm) for _ in range(modules[2]))
        # 1 x 1 convolution, normalization, ReLU: the heads get normalized, rectified features, as from the U-Net, whose
        # outputs end in convolution, BatchNorm, ReLU. Without the normalization the first loss is 29 instead of 7 and
        # an overfit on two frames recovers 51% instead of 84% of the peaks in 150 updates (30 December 2026).
        self.project = nn.ModuleList(conv_norm(c, o, 1, norm) for c, o in zip(ch, out_widths))
        self.out_channels_list = list(out_widths)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
            elif isinstance(m, WindowAttention):
                nn.init.trunc_normal_(m.position_bias, std=0.02)

    def film_layers(self) -> list[LayerNorm2d]:
        """The two pre-normalization layers of every transformer block, in forward order (stages 2 to 4)."""
        return [layer for stage in (self.stage2, self.stage3, self.stage4) for module in stage for branch in module.branches
                for block in branch for layer in (block.norm1, block.norm2)]

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        if x.shape[-2] % 8 or x.shape[-1] % 8:
            raise ValueError(f"the frame sides must be multiples of 8, not {tuple(x.shape[-2:])}")
        x = self.stage1(self.stem(x))
        xs = [t(x) for t in self.transition1]
        for module in self.stage2:
            xs = module(xs)
        xs = xs + [self.transition2(xs[-1])]
        for module in self.stage3:
            xs = module(xs)
        xs = xs + [self.transition3(xs[-1])]
        for module in self.stage4:
            xs = module(xs)
        return [project(x) for project, x in zip(self.project, xs)]


def install(net, seed: int, variant: str = "tiny", norm: str = "group"):
    """Replace the U-Net of a Spotiflow model by an HRFormer backbone and rebuild the heatmap processor for its four
    maps. The flow head, the configuration and the forward pass of the Spotiflow model are kept; for HRFormer-S the
    flow head is normalized frame by frame (:data:`FLOW_NORM`). The new parts are initialized from their own stream,
    a function of ``seed`` alone."""
    from spotiflow.model.post import MultiHeadProcessor
    if net.config.mode != "slim" or net.config.is_3d:
        raise ValueError("the HRFormer backbone is written for the 2-D Spotiflow model in slim mode")
    with torch.random.fork_rng():                        # the CPU and every GPU generator are left as they were
        torch.manual_seed(INIT_STREAM + int(seed))
        backbone = HRFormerBackbone(variant, norm, in_channels=net.config.in_channels)
        post = MultiHeadProcessor(in_channels_list=backbone.out_channels_list, out_channels=net.config.out_channels,
                                  kernel_sizes=net.config.kernel_sizes, initial_fmaps=net.config.initial_fmaps,
                                  use_slim_mode=True, is_3d=False)
    net._backbone, net._post = backbone, post
    if FLOW_NORM[variant] == "frame":
        per_frame_flow_head(net)
    return net


def per_frame_flow_head(net) -> list[str]:
    """Replace every BatchNorm layer of the flow head by a GroupNorm with one channel per group, keeping its weight,
    bias and eps. Returns the names of the replaced layers.

    On a single frame the two compute the same numbers in training mode (mean and biased variance over the positions
    of each channel). The new layer does so in evaluation mode too and has no running statistics. Names and order of
    the parameters are unchanged, so an optimizer state made for the BatchNorm layers still fits."""
    replaced = []
    for name, layer in list(net._flow.named_children()):
        if isinstance(layer, nn.BatchNorm2d):
            new = nn.GroupNorm(layer.num_features, layer.num_features, eps=layer.eps)
            with torch.no_grad():
                new.weight.copy_(layer.weight)
                new.bias.copy_(layer.bias)
            setattr(net._flow, name, new)
            replaced.append(f"_flow.{name}")
    return replaced


def drop_flow_head_statistics(state: dict) -> dict:
    """A state dict of a model whose flow head had BatchNorm layers, without their running statistics: what a model
    with :func:`per_frame_flow_head` loads strictly. A state dict without such entries is returned unchanged."""
    return {k: v for k, v in state.items() if not ("_flow." in k and k.rsplit(".", 1)[-1] in FLOW_STATISTICS)}


def info(variant: str = "tiny", norm: str = "group") -> dict:
    v = VARIANTS[variant]
    return {"backbone": f"HRFormer-{variant}", "source": "HRNet/HRFormer@1245b88, pose/mmpose/models/backbones/hrt.py, restated in PyTorch",
            "stem_strides": [1, 1], "branch_channels": list(v["channels"]), "modules_stage_2_to_4": list(v["modules"]), "blocks_per_branch": BLOCKS,
            "attention_heads": list(HEADS), "window_px": WINDOW, "mlp_ratio": MLP_RATIO, "normalization": norm, "output_widths": list(OUT_WIDTHS), "output_projection": "1 x 1 convolution, normalization, ReLU", "feed_forward_order": "convolution, normalization, GELU",
            "outputs": "four maps at 1, 1/2, 1/4 and 1/8 of the frame side", "initialization_stream": [INIT_STREAM, "seed"],
            "film_sites": "the two pre-normalization layers of every transformer block",
            # Only where it differs from the package, so the description of HRFormer-T stays the one its fits stored.
            **({"flow_head_normalization": "per frame and channel (GroupNorm, one channel per group) in place of the package's BatchNorm"}
               if FLOW_NORM[variant] == "frame" else {})}
