#!/usr/bin/env python3
# -----------------------------------------------
# Written by Qizhong Tan
# -----------------------------------------------

import torch
import clip
import math
import utils.logging as logging
import torch.nn.functional as F
from torch import nn, einsum
from einops import rearrange
from collections import OrderedDict
import torchvision
from typing import Any, Union, List
from pkg_resources import packaging
from functools import lru_cache
import os
import gzip
import ftfy
import html
import regex as re
from utils.registry import Registry
import numpy as np
import json
from utils.llm import generate_entities_subaction

os.environ['HF_ENDPOINT']="https://hf-mirror.com"


HEAD_REGISTRY = Registry("Head")

logger = logging.get_logger(__name__)


@lru_cache()
def default_bpe():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "bpe_simple_vocab_16e6.txt.gz")


def get_pairs(word):
    """Return set of symbol pairs in a word.
    Word is represented as tuple of symbols (symbols being variable-length strings).
    """
    pairs = set()
    prev_char = word[0]
    for char in word[1:]:
        pairs.add((prev_char, char))
        prev_char = char
    return pairs


def basic_clean(text):
    text = ftfy.fix_text(text)
    text = html.unescape(html.unescape(text))
    return text.strip()


def whitespace_clean(text):
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    return text


@lru_cache()
def bytes_to_unicode():
    """
    Returns list of utf-8 byte and a corresponding list of unicode strings.
    The reversible bpe codes work on unicode strings.
    This means you need a large # of unicode characters in your vocab if you want to avoid UNKs.
    When you're at something like a 10B token dataset you end up needing around 5K for decent coverage.
    This is a signficant percentage of your normal, say, 32K bpe vocab.
    To avoid that, we want lookup tables between utf-8 bytes and unicode strings.
    And avoids mapping to whitespace/control characters the bpe code barfs on.
    """
    bs = list(range(ord("!"), ord("~")+1))+list(range(ord("¡"), ord("¬")+1))+list(range(ord("®"), ord("ÿ")+1))
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8+n)
            n += 1
    cs = [chr(n) for n in cs]
    return dict(zip(bs, cs))


class SimpleTokenizer(object):
    def __init__(self, bpe_path: str = default_bpe()):
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        merges = gzip.open(bpe_path).read().decode("utf-8").split('\n')
        merges = merges[1:49152-256-2+1]
        merges = [tuple(merge.split()) for merge in merges]
        vocab = list(bytes_to_unicode().values())
        vocab = vocab + [v+'</w>' for v in vocab]
        for merge in merges:
            vocab.append(''.join(merge))
        vocab.extend(['<|startoftext|>', '<|endoftext|>'])
        self.encoder = dict(zip(vocab, range(len(vocab))))
        self.decoder = {v: k for k, v in self.encoder.items()}
        self.bpe_ranks = dict(zip(merges, range(len(merges))))
        self.cache = {'<|startoftext|>': '<|startoftext|>', '<|endoftext|>': '<|endoftext|>'}
        self.pat = re.compile(r"""<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+""", re.IGNORECASE)

    def bpe(self, token):
        if token in self.cache:
            return self.cache[token]
        word = tuple(token[:-1]) + ( token[-1] + '</w>',)
        pairs = get_pairs(word)

        if not pairs:
            return token+'</w>'

        while True:
            bigram = min(pairs, key = lambda pair: self.bpe_ranks.get(pair, float('inf')))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                    new_word.extend(word[i:j])
                    i = j
                except:
                    new_word.extend(word[i:])
                    break

                if word[i] == first and i < len(word)-1 and word[i+1] == second:
                    new_word.append(first+second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            new_word = tuple(new_word)
            word = new_word
            if len(word) == 1:
                break
            else:
                pairs = get_pairs(word)
        word = ' '.join(word)
        self.cache[token] = word
        return word

    def encode(self, text):
        bpe_tokens = []
        text = whitespace_clean(basic_clean(text)).lower()
        for token in re.findall(self.pat, text):
            token = ''.join(self.byte_encoder[b] for b in token.encode('utf-8'))
            bpe_tokens.extend(self.encoder[bpe_token] for bpe_token in self.bpe(token).split(' '))
        return bpe_tokens

    def decode(self, tokens):
        text = ''.join([self.decoder[token] for token in tokens])
        text = bytearray([self.byte_decoder[c] for c in text]).decode('utf-8', errors="replace").replace('</w>', ' ')
        return text

_tokenizer = SimpleTokenizer()

def tokenize(texts: Union[str, List[str]], context_length: int = 77, truncate: bool = False) -> Union[torch.IntTensor, torch.LongTensor]:
    """
    Returns the tokenized representation of given input string(s)
    Parameters
    ----------
    texts : Union[str, List[str]]
        An input string or a list of input strings to tokenize
    context_length : int
        The context length to use; all CLIP models use 77 as the context length
    truncate: bool
        Whether to truncate the text in case its encoding is longer than the context length
    Returns
    -------
    A two-dimensional tensor containing the resulting tokens, shape = [number of input strings, context_length].
    We return LongTensor when torch version is <1.8.0, since older index_select requires indices to be long.
    """
    if isinstance(texts, str):
        texts = [texts]

    sot_token = _tokenizer.encoder["<|startoftext|>"]
    eot_token = _tokenizer.encoder["<|endoftext|>"]
    all_tokens = [[sot_token] + _tokenizer.encode(text) + [eot_token] for text in texts]
    if packaging.version.parse(torch.__version__) < packaging.version.parse("1.8.0"):
        result = torch.zeros(len(all_tokens), context_length, dtype=torch.long)
    else:
        result = torch.zeros(len(all_tokens), context_length, dtype=torch.int)

    for i, tokens in enumerate(all_tokens):
        if len(tokens) > context_length:
            if truncate:
                tokens = tokens[:context_length]
                tokens[-1] = eot_token
            else:
                raise RuntimeError(f"Input {texts[i]} is too long for context length {context_length}")
        result[i, :len(tokens)] = torch.tensor(tokens)

    return result

class LayerNormProxy(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        x = rearrange(x, 'b c t h w -> b t h w c')
        x = self.norm(x)
        x = rearrange(x, 'b t h w c -> b c t h w')
        return x


def OTAM_dist(dists, lbda=0.5):
    dists = F.pad(dists, (1, 1), 'constant', 0)
    cum_dists = torch.zeros(dists.shape, device=dists.device)

    # top row
    for m in range(1, dists.shape[3]):
        cum_dists[:, :, 0, m] = dists[:, :, 0, m] + cum_dists[:, :, 0, m - 1]

    # remaining rows
    for l in range(1, dists.shape[2]):
        # first non-zero column
        cum_dists[:, :, l, 1] = dists[:, :, l, 1] - lbda * torch.log(torch.exp(- cum_dists[:, :, l - 1, 0] / lbda) + torch.exp(- cum_dists[:, :, l - 1, 1] / lbda) + torch.exp(- cum_dists[:, :, l, 0] / lbda))

        # middle columns
        for m in range(2, dists.shape[3] - 1):
            cum_dists[:, :, l, m] = dists[:, :, l, m] - lbda * torch.log(torch.exp(- cum_dists[:, :, l - 1, m - 1] / lbda) + torch.exp(- cum_dists[:, :, l, m - 1] / lbda))

        # last column
        cum_dists[:, :, l, -1] = dists[:, :, l, -1] - lbda * torch.log(torch.exp(- cum_dists[:, :, l - 1, -2] / lbda) + torch.exp(- cum_dists[:, :, l - 1, -1] / lbda) + torch.exp(- cum_dists[:, :, l, -2] / lbda))

    return cum_dists[:, :, -1, -1]


class ResNet_DeformAttention(nn.Module):
    def __init__(self, dim, heads, groups, kernel_size, stride, padding):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_channels = dim // heads
        self.scale = self.head_channels ** -0.5
        self.groups = groups
        self.group_channels = self.dim // self.groups
        self.group_heads = self.heads // self.groups
        self.factor = 2.0

        self.conv_offset = nn.Sequential(
            nn.Conv3d(in_channels=self.group_channels, out_channels=self.group_channels, kernel_size=kernel_size, stride=stride, padding=padding, groups=self.group_channels),
            LayerNormProxy(self.group_channels),
            nn.GELU(),
            nn.Conv3d(in_channels=self.group_channels, out_channels=3, kernel_size=(1, 1, 1), bias=False)
        )

        self.proj_q = nn.Conv3d(in_channels=self.dim, out_channels=self.dim, kernel_size=(1, 1, 1))
        self.proj_k = nn.Conv3d(in_channels=self.dim, out_channels=self.dim, kernel_size=(1, 1, 1))
        self.proj_v = nn.Conv3d(in_channels=self.dim, out_channels=self.dim, kernel_size=(1, 1, 1))
        self.proj_out = nn.Conv3d(in_channels=self.dim, out_channels=self.dim, kernel_size=(1, 1, 1))

    @torch.no_grad()
    def _get_ref_points(self, T, H, W, B, dtype, device):
        ref_z, ref_y, ref_x = torch.meshgrid(
            torch.linspace(0.5, T - 0.5, T, dtype=dtype, device=device),
            torch.linspace(0.5, H - 0.5, H, dtype=dtype, device=device),
            torch.linspace(0.5, W - 0.5, W, dtype=dtype, device=device)
        )
        ref = torch.stack((ref_z, ref_y, ref_x), -1)
        ref[..., 0].div_(T).mul_(2).sub_(1)
        ref[..., 1].div_(H).mul_(2).sub_(1)
        ref[..., 2].div_(W).mul_(2).sub_(1)
        ref = ref[None, ...].expand(B * self.groups, -1, -1, -1, -1)  # B * g T H W 3

        return ref

    def forward(self, x):
        B, C, T, H, W = x.size()
        dtype, device = x.dtype, x.device

        q = self.proj_q(x)
        q_off = rearrange(q, 'b (g c) t h w -> (b g) c t h w', g=self.groups, c=self.group_channels)
        offset = self.conv_offset(q_off)  # B * g 3 Tp Hp Wp
        Tp, Hp, Wp = offset.size(2), offset.size(3), offset.size(4)
        n_sample = Tp * Hp * Wp
        # logger.info('{}x{}x{}={}'.format(Tp, Hp, Wp, n_sample))

        offset_range = torch.tensor([min(1.0, self.factor / Tp), min(1.0, self.factor / Hp), min(1.0, self.factor / Wp)], device=device).reshape(1, 3, 1, 1, 1)
        offset = offset.tanh().mul(offset_range)
        offset = rearrange(offset, 'b p t h w -> b t h w p')
        reference = self._get_ref_points(Tp, Hp, Wp, B, dtype, device)
        pos = offset + reference

        x_sampled = F.grid_sample(input=x.reshape(B * self.groups, self.group_channels, T, H, W),
                                  grid=pos[..., (2, 1, 0)],  # z, y, x -> x, y, z
                                  mode='bilinear', align_corners=True)  # B * g, Cg, Tp, Hp, Wp

        x_sampled = x_sampled.reshape(B, C, 1, 1, n_sample)
        q = q.reshape(B * self.heads, self.head_channels, T * H * W)
        k = self.proj_k(x_sampled).reshape(B * self.heads, self.head_channels, n_sample)
        v = self.proj_v(x_sampled).reshape(B * self.heads, self.head_channels, n_sample)

        attn = einsum('b c m, b c n -> b m n', q, k)
        attn = attn.mul(self.scale)

        attn = F.softmax(attn, dim=-1)

        out = einsum('b m n, b c n -> b c m', attn, v)
        out = out.reshape(B, C, T, H, W)
        out = self.proj_out(out)

        return out


class ResNet_Vanilla_Adapter(nn.Module):
    def __init__(self, cfg, dim):
        super().__init__()
        self.args = cfg
        self.in_channels = dim
        self.out_channels = dim
        self.adapter_channels = int(dim * cfg.ADAPTER.ADAPTER_SCALE)

        self.down = nn.Conv3d(in_channels=self.in_channels, out_channels=self.adapter_channels, kernel_size=(1, 1, 1))
        self.relu = nn.ReLU(inplace=True)
        self.up = nn.Conv3d(in_channels=self.adapter_channels, out_channels=self.out_channels, kernel_size=(1, 1, 1))

    def forward(self, x):
        # bt c h w
        x_in = x

        x = rearrange(x, '(b t) c h w -> b c t h w', t=self.args.DATA.NUM_INPUT_FRAMES)
        x = self.down(x)

        x = self.relu(x)

        x = self.up(x)
        x = rearrange(x, 'b c t h w -> (b t) c h w')

        x += x_in
        return x


class ResNet_ST_Adapter(nn.Module):
    def __init__(self, cfg, dim):
        super().__init__()
        self.args = cfg
        self.in_channels = dim
        self.out_channels = dim
        self.adapter_channels = int(dim * cfg.ADAPTER.ADAPTER_SCALE)

        self.down = nn.Conv3d(in_channels=self.in_channels, out_channels=self.adapter_channels, kernel_size=(1, 1, 1))
        self.conv = nn.Conv3d(in_channels=self.adapter_channels, out_channels=self.adapter_channels, kernel_size=(3, 1, 1), stride=(1, 1, 1), padding=(1, 0, 0), groups=self.adapter_channels)
        self.up = nn.Conv3d(in_channels=self.adapter_channels, out_channels=self.out_channels, kernel_size=(1, 1, 1))

    def forward(self, x):
        # bt c h w
        x_in = x

        x = rearrange(x, '(b t) c h w -> b c t h w', t=self.args.DATA.NUM_INPUT_FRAMES)
        x = self.down(x)

        x = self.conv(x)

        x = self.up(x)
        x = rearrange(x, 'b c t h w -> (b t) c h w')

        x += x_in
        return x


class ResNet_DST_Adapter(nn.Module):
    def __init__(self, cfg, dim):
        super().__init__()
        self.args = cfg
        self.in_channels = dim
        self.out_channels = dim
        self.adapter_channels = int(dim * cfg.ADAPTER.ADAPTER_SCALE)

        self.down = nn.Conv3d(in_channels=self.in_channels, out_channels=self.adapter_channels, kernel_size=(1, 1, 1))

        self.s_conv = nn.Conv3d(in_channels=self.adapter_channels, out_channels=self.adapter_channels, kernel_size=(1, 3, 3), stride=(1, 1, 1), padding=(0, 1, 1), groups=self.adapter_channels, bias=False)
        self.s_bn = nn.BatchNorm3d(num_features=self.adapter_channels)

        self.t_conv = nn.Conv3d(in_channels=self.adapter_channels, out_channels=self.adapter_channels, kernel_size=(3, 1, 1), stride=(1, 1, 1), padding=(1, 0, 0), groups=self.adapter_channels, bias=False)
        self.t_bn = nn.BatchNorm3d(num_features=self.adapter_channels)

        self.relu = nn.ReLU(inplace=True)
        self.up = nn.Conv3d(in_channels=self.adapter_channels, out_channels=self.out_channels, kernel_size=(1, 1, 1))

    def forward(self, x):
        # bt c h w
        x_in = x

        x = rearrange(x, '(b t) c h w -> b c t h w', t=self.args.DATA.NUM_INPUT_FRAMES)
        x = self.down(x)

        # Spatial Pathway
        xs = self.s_bn(self.s_conv(x))

        # Temporal Pathway
        xt = self.t_bn(self.t_conv(x))

        x = (xs + xt) / 2
        x = self.relu(x)

        x = self.up(x)
        x = rearrange(x, 'b c t h w -> (b t) c h w')

        x += x_in
        return x


class ResNet_D2ST_Adapter(nn.Module):
    def __init__(self, cfg, dim):
        super().__init__()
        self.args = cfg
        self.in_channels = dim
        self.out_channels = dim
        self.adapter_channels = int(dim * cfg.ADAPTER.ADAPTER_SCALE)
        self.down = nn.Conv3d(in_channels=self.in_channels, out_channels=self.adapter_channels, kernel_size=(1, 1, 1))

        self.pos_embed = nn.Conv3d(in_channels=self.adapter_channels, out_channels=self.adapter_channels, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), groups=self.adapter_channels)
        self.s_ln = LayerNormProxy(dim=self.adapter_channels)
        self.t_ln = LayerNormProxy(dim=self.adapter_channels)
        if dim == self.args.ADAPTER.WIDTH // 8:
            self.s_attn = ResNet_DeformAttention(dim=self.adapter_channels, heads=1, groups=1, kernel_size=(4, 7, 7), stride=(4, 7, 7), padding=(0, 0, 0))
            self.t_attn = ResNet_DeformAttention(dim=self.adapter_channels, heads=1, groups=1, kernel_size=(1, 14, 14), stride=(1, 14, 14), padding=(0, 0, 0))
        elif dim == self.args.ADAPTER.WIDTH // 4:
            self.s_attn = ResNet_DeformAttention(dim=self.adapter_channels, heads=2, groups=2, kernel_size=(4, 7, 7), stride=(4, 7, 7), padding=(0, 0, 0))
            self.t_attn = ResNet_DeformAttention(dim=self.adapter_channels, heads=2, groups=2, kernel_size=(1, 14, 14), stride=(1, 14, 14), padding=(0, 0, 0))
        elif dim == self.args.ADAPTER.WIDTH // 2:
            self.s_attn = ResNet_DeformAttention(dim=self.adapter_channels, heads=4, groups=4, kernel_size=(4, 5, 5), stride=(4, 3, 3), padding=(0, 0, 0))
            self.t_attn = ResNet_DeformAttention(dim=self.adapter_channels, heads=4, groups=4, kernel_size=(1, 7, 7), stride=(1, 7, 7), padding=(0, 0, 0))
        else:
            self.s_attn = ResNet_DeformAttention(dim=self.adapter_channels, heads=8, groups=8, kernel_size=(4, 4, 4), stride=(4, 3, 3), padding=(0, 0, 0))
            self.t_attn = ResNet_DeformAttention(dim=self.adapter_channels, heads=8, groups=8, kernel_size=(1, 7, 7), stride=(1, 7, 7), padding=(0, 0, 0))
        self.gelu = nn.GELU()

        self.up = nn.Conv3d(in_channels=self.adapter_channels, out_channels=self.out_channels, kernel_size=(1, 1, 1))

    def forward(self, x):
        # bt c h w
        x_in = x

        x = rearrange(x, '(b t) c h w -> b c t h w', t=self.args.DATA.NUM_INPUT_FRAMES)
        x = self.down(x)

        x = x + self.pos_embed(x)

        # Spatial Deformable Attention
        xs = x + self.s_attn(self.s_ln(x))

        # Temporal Deformable Attention
        xt = x + self.t_attn(self.t_ln(x))

        x = (xs + xt) / 2
        x = self.gelu(x)

        x = self.up(x)
        x = rearrange(x, 'b c t h w -> (b t) c h w')

        x += x_in
        return x


@HEAD_REGISTRY.register()
class ResNet(nn.Module):
    def __init__(self, cfg):
        super(ResNet, self).__init__()
        self.args = cfg
        self.num_frames = cfg.DATA.NUM_INPUT_FRAMES
        if self.args.ADAPTER.LAYERS == 18:
            backbone = torchvision.models.resnet18(pretrained=True)
        elif self.args.ADAPTER.LAYERS == 34:
            backbone = torchvision.models.resnet34(pretrained=True)
        elif self.args.ADAPTER.LAYERS == 50:
            backbone = torchvision.models.resnet50(pretrained=True)
        self.stage1 = nn.Sequential(*list(backbone.children())[:5])
        self.Adapter_1 = ResNet_D2ST_Adapter(cfg, self.args.ADAPTER.WIDTH // 8)
        self.stage2 = nn.Sequential(*list(backbone.children())[5])
        self.Adapter_2 = ResNet_D2ST_Adapter(cfg, self.args.ADAPTER.WIDTH // 4)
        self.stage3 = nn.Sequential(*list(backbone.children())[6])
        self.Adapter_3 = ResNet_D2ST_Adapter(cfg, self.args.ADAPTER.WIDTH // 2)
        self.stage4 = nn.Sequential(*list(backbone.children())[7])
        self.Adapter_4 = ResNet_D2ST_Adapter(cfg, self.args.ADAPTER.WIDTH)
        self.stage5 = nn.Sequential(*list(backbone.children())[8:-1])
        if hasattr(self.args.TRAIN, "USE_CLASSIFICATION_VALUE"):
            self.classification_layer = nn.Linear(self.args.ADAPTER.WIDTH, int(self.args.TRAIN.NUM_CLASS))
        self.init_weights()

    def init_weights(self):
        # zero-initialize Adapters
        for n1, m1 in self.named_modules():
            if 'Adapter' in n1:
                for n2, m2 in m1.named_modules():
                    if 'up' in n2:
                        logger.info('init:  {}.{}'.format(n1, n2))
                        nn.init.constant_(m2.weight, 0)
                        nn.init.constant_(m2.bias, 0)

    def get_feat(self, x):
        x = self.stage1(x)
        x = self.Adapter_1(x)
        x = self.stage2(x)
        x = self.Adapter_2(x)
        x = self.stage3(x)
        x = self.Adapter_3(x)
        x = self.stage4(x)
        x = self.Adapter_4(x)
        x = self.stage5(x)
        return x.squeeze()

    def extract_class_indices(self, labels, which_class):
        class_mask = torch.eq(labels, which_class)
        class_mask_indices = torch.nonzero(class_mask, as_tuple=False)
        return torch.reshape(class_mask_indices, (-1,))

    def forward(self, inputs):
        support_images, query_images = inputs['support_set'], inputs['target_set']
        support_features = self.get_feat(support_images)
        query_features = self.get_feat(query_images)
        support_labels = inputs['support_labels']
        unique_labels = torch.unique(support_labels)

        support_features = support_features.reshape(-1, self.num_frames, self.args.ADAPTER.WIDTH)
        query_features = query_features.reshape(-1, self.num_frames, self.args.ADAPTER.WIDTH)

        class_logits = None
        if hasattr(self.args.TRAIN, "USE_CLASSIFICATION_VALUE"):
            class_logits = self.classification_layer(torch.cat([torch.mean(support_features, dim=1), torch.mean(query_features, dim=1)], 0))

        support_features = [torch.mean(torch.index_select(support_features, 0, self.extract_class_indices(support_labels, c)), dim=0) for c in unique_labels]
        support_features = torch.stack(support_features)

        support_num = support_features.shape[0]
        query_num = query_features.shape[0]

        support_features = support_features.unsqueeze(0).repeat(query_num, 1, 1, 1)
        support_features = rearrange(support_features, 'q s t c -> q (s t) c')

        frame_sim = torch.matmul(F.normalize(support_features, dim=2), F.normalize(query_features, dim=2).permute(0, 2, 1)).reshape(query_num, support_num, self.num_frames, self.num_frames)
        dist = 1 - frame_sim

        # Bi-MHM
        class_dist = dist.min(3)[0].sum(2) + dist.min(2)[0].sum(2)

        # OTAM
        # class_dist = OTAM_dist(dist) + OTAM_dist(rearrange(dist, 'q s n m -> q s m n'))

        return_dict = {'logits': - class_dist, 'class_logits': class_logits}
        return return_dict


class ViT_DeformAttention(nn.Module):
    def __init__(self, cfg, dim, heads, groups, kernel_size, stride, padding):
        super().__init__()
        self.args = cfg
        self.dim = dim
        self.heads = heads
        self.head_channels = dim // heads
        self.scale = self.head_channels ** -0.5
        self.groups = groups
        self.group_channels = self.dim // self.groups
        self.group_heads = self.heads // self.groups
        self.factor = 2.0

        self.conv_offset = nn.Sequential(
            nn.Conv3d(in_channels=self.group_channels, out_channels=self.group_channels, kernel_size=kernel_size, stride=stride, padding=padding, groups=self.group_channels),
            LayerNormProxy(self.group_channels),
            nn.GELU(),
            nn.Conv3d(in_channels=self.group_channels, out_channels=3, kernel_size=(1, 1, 1), bias=False)
        )

        self.proj_q = nn.Linear(in_features=self.dim, out_features=self.dim)
        self.proj_k = nn.Linear(in_features=self.dim, out_features=self.dim)
        self.proj_v = nn.Linear(in_features=self.dim, out_features=self.dim)
        self.proj_out = nn.Linear(in_features=self.dim, out_features=self.dim)

    @torch.no_grad()
    def _get_ref_points(self, T, H, W, B, dtype, device):
        ref_z, ref_y, ref_x = torch.meshgrid(
            torch.linspace(0.5, T - 0.5, T, dtype=dtype, device=device),
            torch.linspace(0.5, H - 0.5, H, dtype=dtype, device=device),
            torch.linspace(0.5, W - 0.5, W, dtype=dtype, device=device)
        )
        ref = torch.stack((ref_z, ref_y, ref_x), -1)
        ref[..., 0].div_(T).mul_(2).sub_(1)
        ref[..., 1].div_(H).mul_(2).sub_(1)
        ref[..., 2].div_(W).mul_(2).sub_(1)
        ref = ref[None, ...].expand(B * self.groups, -1, -1, -1, -1)  # B * g T H W 3

        return ref

    def forward(self, x):
        # hw+1 bt c
        n, BT, C = x.shape
        T = self.args.DATA.NUM_INPUT_FRAMES
        B = BT // T
        H = round(math.sqrt(n - 1))
        dtype, device = x.dtype, x.device

        q = self.proj_q(x)
        q_off = rearrange(q[1:, :, :], '(h w) (b t) c -> b c t h w', h=H, t=T)
        q_off = rearrange(q_off, 'b (g c) t h w -> (b g) c t h w', g=self.groups, c=self.group_channels)
        offset = self.conv_offset(q_off)  # B * g 3 Tp Hp Wp
        Tp, Hp, Wp = offset.size(2), offset.size(3), offset.size(4)
        n_sample = Tp * Hp * Wp
        # logger.info('{}x{}x{}={}'.format(Tp, Hp, Wp, n_sample))

        offset_range = torch.tensor([min(1.0, self.factor / Tp), min(1.0, self.factor / Hp), min(1.0, self.factor / Wp)], device=device).reshape(1, 3, 1, 1, 1)
        offset = offset.tanh().mul(offset_range)
        offset = rearrange(offset, 'b p t h w -> b t h w p')
        reference = self._get_ref_points(Tp, Hp, Wp, B, dtype, device)
        pos = offset + reference

        x_sampled = rearrange(x[1:, :, :], '(h w) (b t) c -> b c t h w', h=H, t=T)
        x_sampled = rearrange(x_sampled, 'b (g c) t h w -> (b g) c t h w', g=self.groups)
        x_sampled = F.grid_sample(input=x_sampled, grid=pos[..., (2, 1, 0)], mode='bilinear', align_corners=True)  # B * g, Cg, Tp, Hp, Wp
        x_sampled = rearrange(x_sampled, '(b g) c t h w -> b (g c) t h w', g=self.groups)
        x_sampled = rearrange(x_sampled, 'b c t h w -> b (t h w) c')

        q = rearrange(q, 'n (b t) c -> b c (t n)', b=B)  # [5, 512, 8x197]
        q = rearrange(q, 'b (h c) n -> (b h) c n', h=self.heads)  # [5x4, 128, 8x197]

        k = self.proj_k(x_sampled)  # [5, 8x196, 512]
        k = rearrange(k, 'b n (h c) -> (b h) c n', h=self.heads)  # [5x4, 128, 8x196]

        v = self.proj_v(x_sampled)  # [5, 8x196, 512]
        v = rearrange(v, 'b n (h c) -> (b h) c n', h=self.heads)  # [5x4, 128, 8x196]

        attn = einsum('b c m, b c n -> b m n', q, k)  # [5x4, 8x197, 8x196]
        attn = attn.mul(self.scale)
        attn = F.softmax(attn, dim=-1)

        out = einsum('b m n, b c n -> b c m', attn, v)
        out = rearrange(out, '(b h) c n -> b (h c) n', h=self.heads)
        out = rearrange(out, 'b c (t n) -> n (b t) c', t=T)
        out = self.proj_out(out)

        return out

# 空间交叉模态融合注意力机制
class XViT_SpatialAttention(nn.Module):
    def __init__(self, cfg, dim, heads):
        super().__init__()
        self.args = cfg
        self.dim = dim
        self.heads = heads
        self.head_channels = dim // heads
        self.scale = self.head_channels ** -0.5
        self.factor = 2.0

        self.proj_q = nn.Linear(in_features=self.dim, out_features=self.dim)
        self.proj_k = nn.Linear(in_features=self.dim, out_features=self.dim)
        self.proj_v = nn.Linear(in_features=self.dim, out_features=self.dim)
        self.proj_out = nn.Linear(in_features=self.dim, out_features=self.dim)
        self.proj_entity = nn.Linear(in_features=self.dim, out_features=self.dim)
        self.entity_weight = nn.Parameter(torch.ones(3))  # E=3

    def forward(self, x, t_e):
        # hw+1 bt c
        n, BT, C = x.shape
        T = self.args.DATA.NUM_INPUT_FRAMES
        B = BT // T
        q = self.proj_q(x)
        q = rearrange(q, 'n (b t) (h c) -> (b h) c (t n)', b=B, t=T, h=self.heads)  # [5x4, 128, 8x197]

        e = self.proj_entity(t_e)
        e = rearrange(e, 'b e (h c) -> (b h) e c', h=self.heads)
        entity_bias = torch.einsum('b c n, b e c -> b n e', q, e)

        entity_bias = entity_bias * self.scale

        weight = F.softmax(self.entity_weight, dim=0)  # [E]
        entity_bias = (entity_bias * weight[None, None, :]).sum(-1)  # [B*h, TN]

        entity_bias = entity_bias.unsqueeze(-1)

        k = self.proj_k(x)  # [5, 8x196, 512]
        k = rearrange(k, 'n (b t) (h c) -> (b h) c (t n)', b=B, t=T, h=self.heads)  # [5x4, 128, 8x196]

        v = self.proj_v(x)  # [5, 8x196, 512]
        v = rearrange(v, 'n (b t) (h c) -> (b h) c (t n)', b=B, t=T, h=self.heads)  # [5x4, 128, 8x196]

        attn = einsum('b c m, b c n -> b m n', q, k)  # [5x4, 8x197, 8x196]
        attn = attn.mul(self.scale)
        attn = attn + entity_bias
        attn = F.softmax(attn, dim=-1)

        out = einsum('b m n, b c n -> b c m', attn, v)
        out = rearrange(out, '(b h) c n -> b (h c) n', h=self.heads)
        out = rearrange(out, 'b c (t n) -> n (b t) c', t=T)
        out = self.proj_out(out)

        return out

# 空间adapter，调用空间交叉模态融合注意力
class XViT_Adapter(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.args = cfg
        self.in_channels = cfg.ADAPTER.WIDTH
        self.out_channels = cfg.ADAPTER.WIDTH
        self.adapter_channels = int(cfg.ADAPTER.WIDTH * cfg.ADAPTER.ADAPTER_SCALE)

        self.down = nn.Linear(in_features=self.in_channels, out_features=self.adapter_channels)
        self.down_e = nn.Linear(in_features=self.in_channels, out_features=self.adapter_channels)
        # self.down_s = nn.Linear(in_features=self.in_channels, out_features=self.adapter_channels)
        self.gelu1 = nn.GELU()

        self.pos_embed = nn.Conv3d(in_channels=self.adapter_channels, out_channels=self.adapter_channels, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1), groups=self.adapter_channels)
        self.s_ln = nn.LayerNorm(normalized_shape=self.adapter_channels)
        # self.s_attn = ViT_DeformAttention(cfg=cfg, dim=self.adapter_channels, heads=4, groups=4, kernel_size=(4, 5, 5), stride=(4, 3, 3), padding=(0, 0, 0))
        # self.t_ln = nn.LayerNorm(normalized_shape=self.adapter_channels)
        # self.t_attn = ViT_DeformAttention(cfg=cfg, dim=self.adapter_channels, heads=4, groups=4, kernel_size=(1, 7, 7), stride=(1, 7, 7), padding=(0, 0, 0))
        self.gelu = nn.GELU()
        # self.s_attn = nn.MultiheadAttention(embed_dim=self.adapter_channels, num_heads=4, batch_first=False)
        self.xs_attn = XViT_SpatialAttention(cfg=cfg, dim=self.adapter_channels, heads=4)
        # self.xm_attn = XViT_MotionAttention(cfg=cfg, dim=self.adapter_channels)
        # self.fusion_gate = nn.Linear(self.adapter_channels * 2, self.adapter_channels)
        # self.motion_scale = nn.Parameter(torch.tensor(0.2))

        self.up = nn.Linear(in_features=self.adapter_channels, out_features=self.out_channels)
        self.gelu2 = nn.GELU()

    def forward(self, x, t_e):
        # hw+1 bt c
        n, bt, c = x.shape
        H = round(math.sqrt(n - 1))
        x_in = x

        x = self.down(x)
        x = self.gelu1(x)

        cls = x[0, :, :].unsqueeze(0)
        x = x[1:, :, :]

        x = rearrange(x, '(h w) (b t) c -> b c t h w', t=self.args.DATA.NUM_INPUT_FRAMES, h=H)
        x = x + self.pos_embed(x)
        x = rearrange(x, 'b c t h w -> (h w) (b t) c')

        x = torch.cat([cls, x], dim=0)
        # Spatial Deformable Attention
        # xs = x + self.s_attn(self.s_ln(x))
        if t_e is not None:
            t_e = self.down_e(t_e)  # czw
            x = x + self.xs_attn(self.s_ln(x), t_e)
        # Temporal Deformable Attention
        # xt = x + self.t_attn(self.t_ln(x))
        # if t_e is not None:
        #     t_e = self.down_e(t_e)  # czw
        #     x = x + self.xs_attn(self.s_ln(x), t_e)
        # else:
        #     x_att, _ = self.s_attn(self.s_ln(x), self.s_ln(x), self.s_ln(x))
        #     x = x + x_att

        # x = (xs + xt) / 2
        x = self.gelu(x)

        x = self.up(x)
        x = self.gelu2(x)

        x += x_in
        return x


# 子动作注意力adapter
class XViT_MotionAttention_V1(nn.Module):
    def __init__(self, cfg, dim):
        super().__init__()
        self.args = cfg
        self.dim = dim
        self.scale = self.dim ** -0.5
        self.frame_num = cfg.DATA.NUM_INPUT_FRAMES
        self.proj_sub = nn.Linear(in_features=self.dim, out_features=self.dim)
        self.gamma_proj = nn.Linear(in_features=self.dim, out_features=self.dim)
        self.beta_proj = nn.Linear(in_features=self.dim, out_features=self.dim)
        self.out_proj = nn.Linear(in_features=self.dim, out_features=self.dim)

    def forward(self, x, t_s):
        BT, C = x.shape
        B = BT//self.frame_num
        T = BT//B
        F_vis = rearrange(x, '(b t) c -> b t c', b=B, t=T)
        # ===== 3. motion =====
        M = torch.zeros_like(F_vis)
        M[:, 1:, :] = F_vis[:, 1:, :] - F_vis[:, :-1, :]
        M = M / (M.norm(dim=-1, keepdim=True) + 1e-6)

        if t_s is not None:
            # ===== 5. sub-action attention =====
            Z_sub_proj = self.proj_sub(t_s)  # [B, K, C]

            attn = torch.einsum('btc,bkc->btk', M, Z_sub_proj) * self.scale
            attn = F.softmax(attn, dim=-1)  # [B, T, K]

            # ===== 6. FiLM =====
            gamma = torch.einsum('btk,bkc->btc', attn, self.gamma_proj(t_s))
            beta = torch.einsum('btk,bkc->btc', attn, self.beta_proj(t_s))

            # ===== 7. modulation =====
            M_tilde = gamma * M + beta

            M = self.out_proj(M_tilde)

        F_motion = rearrange(M, 'b t c -> (b t) c')

        return F_motion


class XViT_MotionAttention(nn.Module):
    def __init__(self, cfg, dim):
        super().__init__()
        self.args = cfg
        self.dim = dim
        self.scale = self.dim ** -0.5
        self.frame_num = cfg.DATA.NUM_INPUT_FRAMES
        self.proj_sub = nn.Linear(in_features=self.dim, out_features=self.dim)
        self.gamma_proj = nn.Linear(in_features=self.dim, out_features=self.dim)
        self.beta_proj = nn.Linear(in_features=self.dim, out_features=self.dim)
        self.out_proj = nn.Linear(in_features=self.dim, out_features=self.dim)

    def forward(self, x, t_s):
        BT, C = x.shape
        B = BT//self.frame_num
        T = BT//B
        F_vis = rearrange(x, '(b t) c -> b t c', b=B, t=T)
        # ===== 3. motion =====
        M = torch.zeros_like(F_vis)
        M[:, 1:, :] = F_vis[:, 1:, :] - F_vis[:, :-1, :]
        M = M / (M.norm(dim=-1, keepdim=True) + 1e-6)

        if t_s is not None:
            # ===== 5. sub-action attention =====
            Z_sub_proj = self.proj_sub(t_s)  # [B, K, C]

            attn = torch.einsum('btc,bkc->btk', M, Z_sub_proj) * self.scale
            attn = F.softmax(attn, dim=-1)  # [B, T, K]

            # ===== 6. FiLM =====
            gamma = torch.einsum('btk,bkc->btc', attn, self.gamma_proj(t_s))
            beta = torch.einsum('btk,bkc->btc', attn, self.beta_proj(t_s))

            # ===== 7. modulation =====
            M = gamma * M + beta

            M = self.out_proj(M)

        else:
            Z_sub_proj = self.proj_sub(M)  # [B, K, C]
            attn = torch.matmul(M, Z_sub_proj.transpose(-1, -2))
            attn = F.softmax(attn, dim=-1)  # [B, T, K]

            # ===== 6. FiLM =====
            M = torch.matmul(attn, self.gamma_proj(M))
            # beta = torch.einsum('btk,bkc->btc', attn, self.beta_proj(M))

            # ===== 7. modulation =====
            # M = gamma * M + beta

            M = self.out_proj(M)

        # F_motion = rearrange(M, 'b t c -> (b t) c')

        return M


class XViT_MotionAttention_temp(nn.Module):
    def __init__(self, cfg, dim):
        super().__init__()
        self.args = cfg
        self.dim = dim
        self.scale = self.dim ** -0.5

        self.proj_sub = nn.Linear(in_features=self.dim, out_features=self.dim)
        self.gamma_proj = nn.Linear(in_features=self.dim, out_features=self.dim)
        self.beta_proj = nn.Linear(in_features=self.dim, out_features=self.dim)
        self.out_proj = nn.Linear(in_features=self.dim, out_features=self.dim)

    def forward(self, x, t_s):
        BT, C = x.shape
        B, K, _ = t_s.shape

        T = BT // B

        F_vis = rearrange(x, '(b t) c -> b t c', b=B, t=T)

        # ===== 3. motion =====
        M = torch.zeros_like(F_vis)
        M[:, 1:, :] = F_vis[:, 1:, :] - F_vis[:, :-1, :]
        M = M / (M.norm(dim=-1, keepdim=True) + 1e-6)

        # ===== 5. sub-action attention =====
        Z_sub_proj = self.proj_sub(t_s)  # [B, K, C]

        attn = torch.einsum('btc,bkc->btk', M, Z_sub_proj) * self.scale
        attn = F.softmax(attn, dim=-1)  # [B, T, K]

        # ===== 6. FiLM =====
        gamma = torch.einsum('btk,bkc->btc', attn, self.gamma_proj(t_s))
        beta = torch.einsum('btk,bkc->btc', attn, self.beta_proj(t_s))

        # ===== 7. modulation =====
        M_tilde = gamma * M + beta

        M_out = self.out_proj(M_tilde)

        F_motion = rearrange(M_out, 'b t c -> (b t) c')

        return F_motion


#  子动作特征融合
class FeatureFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Linear(dim * 2, dim)

    def forward(self, x, F_motion):
        """
        F: [B, T, C]
        F_motion: same shape
        """

        fusion_input = torch.cat([x, F_motion], dim=-1)

        g = torch.sigmoid(self.gate(fusion_input))

        F_final = x + g * F_motion

        return F_final

class TemporalAdapter(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.scale = dim ** -0.5

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)

        self.text_scale = nn.Parameter(torch.tensor(0.2))  # λ

        self.gate = nn.Linear(dim * 2, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x, Z_act):
        """
        x: [B*T, C]
        Z_act: [B, C]
        """

        BT, C = x.shape
        B = Z_act.shape[0]
        T = BT // B

        # ===== reshape =====
        F_vis = rearrange(x, '(b t) c -> b t c', b=B, t=T)

        # ===== visual query =====
        q_vis = F_vis.mean(dim=1)  # [B, C]

        # ===== text fusion（关键）=====
        q = q_vis + self.text_scale * Z_act

        # ===== attention =====
        q_proj = self.q_proj(q)
        k_proj = self.k_proj(F_vis)

        attn = torch.einsum('bc,btc->bt', q_proj, k_proj) * self.scale

        attn = F.softmax(attn, dim=-1)

        # ===== aggregation =====
        F_temp = torch.einsum('bt,btc->bc', attn, F_vis)

        # ===== broadcast =====
        F_temp = F_temp.unsqueeze(1).expand(-1, T, -1)

        # ===== gating =====
        fusion_input = torch.cat([F_vis, F_temp], dim=-1)
        g = torch.sigmoid(self.gate(fusion_input))

        F_out = F_vis + g * F_temp

        F_out = self.out_proj(F_out)
        F_out = rearrange(F_out, 'b t c -> (b t) c')

        return F_out


class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d_model = cfg.ADAPTER.WIDTH
        n_head = cfg.ADAPTER.HEADS
        self.ln_1 = LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_2 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))
        self.Adapter = XViT_Adapter(cfg)
        # self.spatial_adapter = SpatialAdapter(cfg, d_model, d_model, 3)

    def attention(self, x):
        return self.attn(x, x, x, need_weights=False)[0]

    def forward(self, x, t_e):
        # x shape [HW+1, BT, C]
        x = x + self.attention(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        # if t_e is not None:
        x = self.Adapter(x, t_e)
        #     x = self.spatial_adapter(x, t_e)
        # x = self.Adapter(x)
        return x


class Transformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.resblocks = nn.Sequential(*[ResidualAttentionBlock(cfg) for _ in range(cfg.ADAPTER.LAYERS)])

    def forward(self, x, t_e):
        for block in self.resblocks:
            x = block(x, t_e)
        return x



@HEAD_REGISTRY.register()
class ViT_CLIP(nn.Module):
    def __init__(self, cfg):
        super(ViT_CLIP, self).__init__()
        self.args = cfg
        self.pretrained = cfg.ADAPTER.PRETRAINED
        self.width = cfg.ADAPTER.WIDTH
        self.patch_size = cfg.ADAPTER.PATCH_SIZE
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=self.width, kernel_size=self.patch_size, stride=self.patch_size, bias=False)
        scale = self.width ** -0.5
        self.layers = cfg.ADAPTER.LAYERS
        self.class_embedding = nn.Parameter(scale * torch.randn(self.width))
        self.positional_embedding = nn.Parameter(scale * torch.randn((cfg.DATA.TRAIN_CROP_SIZE // self.patch_size) ** 2 + 1, self.width))
        self.ln_pre = LayerNorm(self.width)
        self.num_frames = cfg.DATA.NUM_INPUT_FRAMES
        self.temporal_embedding = nn.Parameter(torch.zeros(1, self.num_frames, self.width))
        self.transformer = Transformer(cfg)
        self.ln_post = LayerNorm(self.width)
        if hasattr(self.args.TRAIN, "USE_CLASSIFICATION_VALUE"):
            self.classification_layer = nn.Linear(self.width, int(self.args.TRAIN.NUM_CLASS))
        self.init_weights()

    def init_weights(self):
        logger.info(f'load model from: {self.pretrained}')
        # Load OpenAI CLIP pretrained weights
        clip_model, _ = clip.load(self.pretrained, device="cpu")
        pretrain_dict = clip_model.visual.state_dict()
        del clip_model
        del pretrain_dict['proj']
        msg = self.load_state_dict(pretrain_dict, strict=False)
        logger.info('Missing keys: {}'.format(msg.missing_keys))
        logger.info('Unexpected keys: {}'.format(msg.unexpected_keys))
        logger.info(f"=> loaded successfully '{self.pretrained}'")
        torch.cuda.empty_cache()
        # zero-initialize Adapters
        for n1, m1 in self.named_modules():
            if 'Adapter' in n1:
                for n2, m2 in m1.named_modules():
                    if 'up' in n2:
                        logger.info('init:  {}.{}'.format(n1, n2))
                        nn.init.constant_(m2.weight, 0)
                        nn.init.constant_(m2.bias, 0)

    def extract_class_indices(self, labels, which_class):
        class_mask = torch.eq(labels, which_class)
        class_mask_indices = torch.nonzero(class_mask, as_tuple=False)
        return torch.reshape(class_mask_indices, (-1,))

    def get_feat(self, x):
        x = self.conv1(x)  # b*t c h w
        x = rearrange(x, 'b c h w -> b (h w) c')
        # b*t h*w+1 c
        x = torch.cat([self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device), x], dim=1)
        x = x + self.positional_embedding.to(x.dtype)
        # n = h*w+1
        n = x.shape[1]

        x = rearrange(x, '(b t) n c -> (b n) t c', t=self.num_frames)
        x = x + self.temporal_embedding
        x = rearrange(x, '(b n) t c -> (b t) n c', n=n)

        x = self.ln_pre(x)
        x = x.permute(1, 0, 2)
        x = self.transformer(x)
        x = x.permute(1, 0, 2)
        x = self.ln_post(x)
        x = x[:, 0, :]
        return x

    def forward(self, inputs):
        support_images, query_images = inputs['support_set'], inputs['target_set']
        support_features = self.get_feat(support_images)
        query_features = self.get_feat(query_images)
        support_labels = inputs['support_labels']
        unique_labels = torch.unique(support_labels)

        support_features = support_features.reshape(-1, self.num_frames, self.args.ADAPTER.WIDTH)
        query_features = query_features.reshape(-1, self.num_frames, self.args.ADAPTER.WIDTH)

        class_logits = None
        if hasattr(self.args.TRAIN, "USE_CLASSIFICATION_VALUE"):
            class_logits = self.classification_layer(torch.cat([torch.mean(support_features, dim=1), torch.mean(query_features, dim=1)], 0))

        support_features = [torch.mean(torch.index_select(support_features, 0, self.extract_class_indices(support_labels, c)), dim=0) for c in unique_labels]
        support_features = torch.stack(support_features)

        support_num = support_features.shape[0]
        query_num = query_features.shape[0]

        support_features = support_features.unsqueeze(0).repeat(query_num, 1, 1, 1)
        support_features = rearrange(support_features, 'q s t c -> q (s t) c')

        frame_sim = torch.matmul(F.normalize(support_features, dim=2), F.normalize(query_features, dim=2).permute(0, 2, 1)).reshape(query_num, support_num, self.num_frames, self.num_frames)
        dist = 1 - frame_sim

        # Bi-MHM
        class_dist = dist.min(3)[0].sum(2) + dist.min(2)[0].sum(2)

        # OTAM
        # class_dist = OTAM_dist(dist) + OTAM_dist(rearrange(dist, 'q s n m -> q s m n'))

        return_dict = {'logits': - class_dist, 'class_logits': class_logits}
        return return_dict


class Attention_qkv(nn.Module):
    def __init__(self, dim, heads = 8, dim_head = 64, dropout = 0.):
        super().__init__()
        inner_dim = dim_head *  heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.attend = nn.Softmax(dim = -1)
        # self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)
        self.to_q = nn.Linear(dim, inner_dim, bias = False)
        self.to_k = nn.Linear(dim, inner_dim, bias = False)
        self.to_v = nn.Linear(dim, inner_dim, bias = False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, q, k, v):
        b, n, _, h = *q.shape, self.heads
        bk = k.shape[0]
        # qkv = self.to_qkv(x).chunk(3, dim = -1)
        q = self.to_q(q)
        k = self.to_k(k)
        v = self.to_v(v)
        # q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = h), qkv)
        q = rearrange(q, 'b n (h d) -> b h n d', h = h)
        k = rearrange(k, 'b n (h d) -> b h n d', b=bk, h = h)
        v = rearrange(v, 'b n (h d) -> b h n d', b=bk, h = h)

        dots = einsum('b h i d, b h j d -> b h i j', q, k) * self.scale

        attn = self.attend(dots)    # [30, 8, 8, 5]

        out = einsum('b h i j, b h j d -> b h i d', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout = 0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )
    def forward(self, x):
        return self.net(x)


class PreNormattention_qkv(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn
    def forward(self, q, k, v, **kwargs):
        return self.fn(self.norm(q), self.norm(k), self.norm(v), **kwargs) + q


class Transformer_v1(nn.Module):
    def __init__(self, heads=8, dim=2048, dim_head_k=256, dim_head_v=256, dropout_atte = 0.05, mlp_dim=2048, dropout_ffn = 0.05, depth=1):
        super().__init__()
        self.layers = nn.ModuleList([])
        self.depth = depth
        for _ in range(depth):
            self.layers.append(nn.ModuleList([  # PreNormattention(2048, Attention(2048, heads = 8, dim_head = 256, dropout = 0.2))
                # PreNormattention(heads, dim, dim_head_k, dim_head_v, dropout=dropout_atte),
                PreNormattention_qkv(dim, Attention_qkv(dim, heads = heads, dim_head = dim_head_k, dropout = dropout_atte)),
                FeedForward(dim, mlp_dim, dropout = dropout_ffn),
            ]))
    def forward(self, q, k, v):
        # if self.depth
        for attn, ff in self.layers[:1]:
            x = attn(q, k, v)
            x = ff(x) + x
        if self.depth > 1:
            for attn, ff in self.layers[1:]:
                x = attn(x, x, x)
                x = ff(x) + x
        return x

class TextVisual2DAlign(nn.Module):
    def __init__(self, dim, K_m, K_e):
        """
        dim: 特征维度 C
        K_m: sub-action 数量
        K_e: entities数量
        """
        super().__init__()
        self.dim = dim
        self.K_m = K_m
        self.K_e = K_e

        # 可训练线性层调节文本和视觉特征
        self.text_proj = nn.Linear(dim, dim)
        self.vis_proj = nn.Linear(dim, dim)

        # gate融合
        self.gate = nn.Linear(dim*2, dim)

    def forward(self, motion_text, entities_text, F_motion, F_patch):
        """
        Args:
            motion_text: [B, K_m, C] motion文本特征
            entities_text: [B, K_e, C] entities文本特征
            F_motion: [B, T, C] motion adapter输出
            F_patch: [B, T, P, C] spatial adapter输出
        Returns:
            F_final: [B, K_m, K_e, C] 融合后的视觉-文本二维空间
            W_text: [B, K_m, K_e] motion-entity文本权重
        """
        B, T, C = F_motion.shape
        _, _, P, _ = F_patch.shape



        # ===== Step 2: 将motion特征融合到patch上 =====
        # F_motion: [B, T, C], F_patch: [B, T, P, C]
        F_motion_expand = F_motion.unsqueeze(2).expand(-1, -1, P, -1)
        F_fused = F_patch + F_motion_expand  # 直接残差叠加

        # ===== Step 3: 时间池化 T -> K_m =====
        frames_per_motion = T // self.K_m
        F_time_pool = []
        for k in range(self.K_m):
            start = k * frames_per_motion
            end = T if k == self.K_m-1 else (k+1)*frames_per_motion
            F_pool = F_fused[:, start:end, :, :].mean(dim=1)  # [B, P, C]
            F_time_pool.append(F_pool)
        F_time_pool = torch.stack(F_time_pool, dim=1)  # [B, K_m, P, C]

        # ===== Step 4: Patch聚合 P -> K_e =====
        patches_per_entity = P // self.K_e
        F_final_list = []
        for k in range(self.K_e):
            start = k * patches_per_entity
            end = P if k == self.K_e-1 else (k+1)*patches_per_entity
            F_entity = F_time_pool[:, :, start:end, :].mean(dim=2)  # [B, K_m, C]
            F_final_list.append(F_entity)
        F_vis2d_final = torch.stack(F_final_list, dim=2)  # [B, K_m, K_e, C]
        F_vis2d_final = self.vis_proj(F_vis2d_final)

        if motion_text is not None and entities_text is not None:
            # ===== Step 1: 构建文本二维空间 =====
            M_norm = F.normalize(motion_text, dim=-1)  # [B, K_m, C]
            E_norm = F.normalize(entities_text, dim=-1)  # [B, K_e, C]

            # motion-entity cosine相似度
            W_text = torch.einsum('bmc,bec->bme', M_norm, E_norm)  # [B, K_m, K_e]

            # 构建二维特征
            M_expand = motion_text.unsqueeze(2).expand(-1, -1, self.K_e, -1)
            E_expand = entities_text.unsqueeze(1).expand(-1, self.K_m, -1, -1)
            text_2d = W_text.unsqueeze(-1) * (M_expand + E_expand)
            text_2d = self.text_proj(text_2d)  # [B, K_m, K_e, C]

            # ===== Step 5: 融合文本二维特征 =====
            fusion_input = torch.cat([F_vis2d_final, text_2d], dim=-1)  # [B, K_m, K_e, 2C]
            g = torch.sigmoid(self.gate(fusion_input))
            F_vis2d_final = F_vis2d_final + g * text_2d  # [B, K_m, K_e, C]

        return F_vis2d_final # , W_text


def cos_sim(x, y, epsilon=0.01):
    """
    Calculates the cosine similarity between the last dimension of two tensors.
    """
    numerator = torch.matmul(x, y.transpose(-1,-2))
    xnorm = torch.norm(x, dim=-1).unsqueeze(-1)
    ynorm = torch.norm(y, dim=-1).unsqueeze(-1)
    denominator = torch.matmul(xnorm, ynorm.transpose(-1,-2)) + epsilon
    dists = torch.div(numerator, denominator)
    return dists


def build_entity_targets(way_num, entity_num, device):
    targets = torch.zeros(way_num, way_num * entity_num, device=device)
    for i in range(way_num):
        start = i * entity_num
        end = start + entity_num
        targets[i, start:end] = 1.
    return targets

@HEAD_REGISTRY.register()
class ViT_CLIP_MM(nn.Module):
    def __init__(self, cfg):
        super(ViT_CLIP_MM, self).__init__()
        self.args = cfg
        self.pretrained = cfg.ADAPTER.PRETRAINED
        self.width = cfg.ADAPTER.WIDTH
        self.embed_dim = cfg.ADAPTER.EMBED_DIM
        self.patch_size = cfg.ADAPTER.PATCH_SIZE
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=self.width, kernel_size=self.patch_size, stride=self.patch_size, bias=False)
        scale = self.width ** -0.5
        self.layers = cfg.ADAPTER.LAYERS
        self.class_embedding = nn.Parameter(scale * torch.randn(self.width))
        self.positional_embedding = nn.Parameter(scale * torch.randn((cfg.DATA.TRAIN_CROP_SIZE // self.patch_size) ** 2 + 1, self.width))
        self.ln_pre = LayerNorm(self.width)
        self.num_frames = cfg.DATA.NUM_INPUT_FRAMES
        self.temporal_embedding = nn.Parameter(torch.zeros(1, self.num_frames, self.width))
        self.transformer = Transformer(cfg)
        self.ln_post = LayerNorm(self.width)
        if hasattr(self.args.TRAIN, "USE_CLASSIFICATION"):
            self.classification_layer = nn.Sequential()
            self.motionclassifiy_layer = nn.Sequential()
            self.align_layer = nn.Sequential()

        # ================== czw start =======================
        self.class_real_train = cfg.TRAIN.CLASS_NAME
        self.class_real_test = cfg.TEST.CLASS_NAME
        # if self.training:
        #     self.action_text_train = json.loads(cfg.TRAIN.ACTION_TEXT)  # 实体和子动作 { action: { entities: [e1, e2, e3], sub_actions: {sa1: [0,0,0], sa2: [...]} }, action: {}...}
        # else:
        #     self.action_text_test = json.loads(cfg.TEST.ACTION_TEXT)
        # ================== czw end =======================
        self.action_text_train = json.loads(cfg.TRAIN.ACTION_TEXT)
        self.action_text_test = json.loads(cfg.TEST.ACTION_TEXT)
        with torch.no_grad():
            # self.text_templete_train = ["a photo of {}".format(self.class_real_train[int(ii)]) for ii in range(len(self.class_real_train))]
            # self.text_templete_test = ["a photo of {}".format(self.class_real_test[int(ii)]) for ii in range(len(self.class_real_test))]
            # self.text_token_train = tokenize(self.text_templete_train).cuda()
            # self.text_token_test = tokenize(self.text_templete_test).cuda()

            # ================== czw start =======================
            self.entities_list_train = np.array([self.action_text_train[act]['entities'] for act in self.action_text_train]).flatten().tolist()
            self.entities_list_train = ["a photo of {}".format(self.entities_list_train[int(ii)]) for ii in range(len(self.entities_list_train))]
            self.sub_actions_list_train = np.array([list(self.action_text_train[act]['sub_actions']) for act in self.action_text_train]).flatten().tolist()
            self.sub_actions_list_train = [' '.join(self.sub_actions_list_train[int(ii)].split('_')) for ii in range(len(self.sub_actions_list_train))]
            self.text_entities_train = tokenize(self.entities_list_train)
            self.text_subaction_train = tokenize(self.sub_actions_list_train)

            self.entities_list_test = np.array([self.action_text_test[act]['entities'] for act in self.action_text_test]).flatten().tolist()
            self.entities_list_test = ["a photo of {}".format(self.entities_list_test[int(ii)]) for ii in range(len(self.entities_list_test))]
            self.sub_actions_list_test = np.array([list(self.action_text_test[act]['sub_actions']) for act in self.action_text_test]).flatten().tolist()
            self.sub_actions_list_test = [' '.join(self.sub_actions_list_test[int(ii)].split('_')) for ii in range(len(self.sub_actions_list_test))]
            self.text_entities_test = tokenize(self.entities_list_test)
            self.text_subaction_test = tokenize(self.sub_actions_list_test)

        self.xm_attn = XViT_MotionAttention(cfg=cfg, dim=self.embed_dim)
        # self.xa_attn = TemporalAdapter(dim=self.width)
        self.fusion = FeatureFusion(dim=self.embed_dim)
        self.gate_t = nn.Linear(self.embed_dim * 2, self.embed_dim)
        self.xactionalign = TextVisual2DAlign(dim=self.embed_dim, K_e=3, K_m=3)
            # ================== czw end =======================

        self.init_weights()
        self.mid_layer = nn.Linear(512, self.embed_dim)
        self.entities_text_dim = nn.Linear(self.embed_dim, self.width)
        self.down_dim = nn.Linear(self.width, self.embed_dim)
        self.scale = nn.Parameter(torch.FloatTensor(1), requires_grad=True)
        self.scale.data.fill_(1.0)


    def init_weights(self):
        logger.info(f'load model from: {self.pretrained}')
        # Load OpenAI CLIP pretrained weights
        clip_model, _ = clip.load(self.pretrained, device="cpu")
        pretrain_dict = clip_model.visual.state_dict()
        # self.text_features_train = clip_model.encode_text(self.text_token_train).float().detach()
        # self.text_features_test = clip_model.encode_text(self.text_token_test).float().detach()
        with torch.no_grad():
            self.entities_train_features_c = clip_model.encode_text(self.text_entities_train).cuda()
            self.subaction_train_features_c = clip_model.encode_text(self.text_subaction_train).cuda()
            self.entities_train_features = rearrange(self.entities_train_features_c, '(b t) c -> b t c', b=len(self.action_text_train.keys()))
            self.subaction_train_features = rearrange(self.subaction_train_features_c, '(b t) c -> b t c', b=len(self.action_text_train.keys()))

            self.entities_test_features_c = clip_model.encode_text(self.text_entities_test).cuda()
            self.subaction_test_features_c = clip_model.encode_text(self.text_subaction_test).cuda()
            self.entities_test_features = rearrange(self.entities_test_features_c, '(b t) c -> b t c', b=len(self.action_text_test.keys()))
            self.subaction_test_features = rearrange(self.subaction_test_features_c, '(b t) c -> b t c',  b=len(self.action_text_test.keys()))

        del clip_model
        del pretrain_dict['proj']
        msg = self.load_state_dict(pretrain_dict, strict=False)
        logger.info('Missing keys: {}'.format(msg.missing_keys))
        logger.info('Unexpected keys: {}'.format(msg.unexpected_keys))
        logger.info(f"=> loaded successfully '{self.pretrained}'")
        torch.cuda.empty_cache()
        # zero-initialize Adapters
        for n1, m1 in self.named_modules():
            if 'Adapter' in n1:
                for n2, m2 in m1.named_modules():
                    if 'up' in n2:
                        logger.info('init:  {}.{}'.format(n1, n2))
                        nn.init.constant_(m2.weight, 0)
                        nn.init.constant_(m2.bias, 0)

    def extract_class_indices(self, labels, which_class):
        class_mask = torch.eq(labels, which_class)
        class_mask_indices = torch.nonzero(class_mask, as_tuple=False)
        return torch.reshape(class_mask_indices, (-1,))


    def get_feat(self, x, t_e):
        x = self.conv1(x)  # b*t c h w
        x = rearrange(x, 'b c h w -> b (h w) c')
        # b*t h*w+1 c
        x = torch.cat([self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device), x], dim=1)
        x = x + self.positional_embedding.to(x.dtype)
        # n = h*w+1
        n = x.shape[1]

        x = rearrange(x, '(b t) n c -> (b n) t c', t=self.num_frames)  # [batch x (patch+1), 8, c]
        x = x + self.temporal_embedding
        x = rearrange(x, '(b n) t c -> (b t) n c', n=n)  # [batch x 8, patch+1, c], patch = H x W

        x = self.ln_pre(x)
        x = x.permute(1, 0, 2)  # [HW+1, BT, C]
        x = self.transformer(x, t_e)
        x = x.permute(1, 0, 2)  # [BT, HW+1, C]
        x = self.ln_post(x)
        cls_feat = self.down_dim(x[:, 0, :])  # [BT, C]
        patch_feat = self.down_dim(x[:, 1:, :])  # [BT, HW, C]
        return cls_feat, patch_feat

    