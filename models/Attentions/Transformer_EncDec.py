import torch
import torch.nn as nn
import torch.nn.functional as F

class DWConv(nn.Module):
    def __init__(self, dim=768):
        super(DWConv, self).__init__()
        # in, out, kernel size, stride, pad
        self.dwconv = nn.Conv1d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x):
        #x = x.transpose(1, 2)
        x = self.dwconv(x)
        #x = x.transpose(1, 2)
        return x

class FactorizedFFN(nn.Module):
    """Feed-forward for tokens that are a patch of seg_len steps with embed_dim features each, flattened as
    (seg_len embed_dim). The dense feed-forward mixes all seg_len*embed_dim numbers at once, with weights that
    grow with seg_len squared. This one mixes along one axis at a time:
      time mixing:    an MLP over the seg_len steps, per feature (weights shared across features)
      feature mixing: an MLP over the embed_dim features, per step (weights shared across steps)
    The depthwise convolution across neighbouring tokens of the dense version is kept, on the time hidden layer.
    """
    def __init__(self, seg_len, embed_dim, expansion=4, dropout=0.1, activation="relu"):
        """expansion: hidden width over input width, as in the dense version (d_ff / embed_dim); may be below 1."""
        super(FactorizedFFN, self).__init__()
        self.seg_len, self.embed_dim = seg_len, embed_dim
        time_hidden = max(1, round(expansion * seg_len))
        feat_hidden = max(1, round(expansion * embed_dim))
        self.time_in = nn.Linear(seg_len, time_hidden)
        self.time_out = nn.Linear(time_hidden, seg_len)
        self.dwconv = DWConv(time_hidden * embed_dim)
        self.feat_in = nn.Linear(embed_dim, feat_hidden)
        self.feat_out = nn.Linear(feat_hidden, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x):
        # x [B, N, seg_len*embed_dim], N tokens
        B, N, _ = x.shape
        x = x.reshape(B, N, self.seg_len, self.embed_dim)
        # time mixing: [B, N, embed_dim, seg_len] -> hidden [B, N, embed_dim, expansion*seg_len]
        y = self.dropout(self.activation(self.time_in(x.transpose(-1, -2))))
        y = self.dwconv(y.reshape(B, N, -1).transpose(1, 2)).transpose(1, 2).reshape(B, N, self.embed_dim, -1)
        y = self.dropout(self.time_out(y)).transpose(-1, -2)  # [B, N, seg_len, embed_dim]
        # feature mixing, with its own residual so each step keeps its time-mixed values
        y = y + self.dropout(self.feat_out(self.dropout(self.activation(self.feat_in(y)))))
        return y.reshape(B, N, -1)


class FactorizedLinear(nn.Module):
    """Linear map on a patch token (seg_len embed_dim), flattened as in FactorizedFFN, with a Kronecker-factored
    weight W = sum_k W_time[k] (x) W_feat[k], k = 1..rank: each term first mixes the seg_len steps (same weights for
    every feature), then the embed_dim features (same weights for every step). Weights rank*(seg_len^2 + embed_dim^2)
    instead of (seg_len*embed_dim)^2; a larger rank moves it toward the dense map.
    Used for the Q, K, V and output projections of the encoder attention (switch attn_proj=factorized, attn_rank);
    the heads split the output vector as with the dense projections, so one factorization is shared by all heads.
    """
    def __init__(self, seg_len, embed_dim, rank=1):
        super(FactorizedLinear, self).__init__()
        self.seg_len, self.embed_dim, self.rank = seg_len, embed_dim, rank
        # std 1/sqrt(fan_in) per factor, divided by rank^(1/4) per factor, so the sum of rank terms has variance
        # 1/(seg_len*embed_dim), the fan-in of W. Rank 1 keeps 2-D weights, so earlier rank-1 checkpoints still load.
        shape = (lambda *d: d) if rank == 1 else (lambda *d: (rank,) + d)
        scale = rank ** -0.25
        self.w_time = nn.Parameter(torch.randn(*shape(seg_len, seg_len)) * scale / seg_len ** 0.5)
        self.w_feat = nn.Parameter(torch.randn(*shape(embed_dim, embed_dim)) * scale / embed_dim ** 0.5)
        self.bias = nn.Parameter(torch.zeros(seg_len * embed_dim))

    def forward(self, x):
        # x [..., seg_len*embed_dim] -> [..., seg_len, embed_dim]
        # y[s, d] = sum_k sum_{s', d'} Wt[k, s, s'] Wf[k, d, d'] x[s', d']
        shape = x.shape
        x = x.reshape(*shape[:-1], self.seg_len, self.embed_dim)
        wt = self.w_time if self.rank > 1 else self.w_time.unsqueeze(0)
        wf = self.w_feat if self.rank > 1 else self.w_feat.unsqueeze(0)
        y = torch.einsum('kst,...tf,kdf->...sd', wt, x, wf)
        return y.reshape(shape) + self.bias


def factorize_projections(attention_layer, seg_len, embed_dim, rank=1):
    """Replace the dense Q, K, V and output projections of an attention layer by FactorizedLinear."""
    for name in ('query_projection', 'key_projection', 'value_projection', 'out_projection'):
        setattr(attention_layer, name, FactorizedLinear(seg_len, embed_dim, rank))
    return attention_layer


class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, dropout=0.1, activation="relu", ffn=None):
        """ffn: optional feed-forward module that replaces the dense one (conv1, dwconv, conv2)."""
        super(EncoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.ffn = ffn
        if ffn is None:
            self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
            self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
            # DWconv
            self.dwconv = DWConv(d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, attn_mask=None):
        new_x, attn = self.attention(
            x, x, x,
            attn_mask=attn_mask
        )
        x = x + self.dropout(new_x)

        y = x = self.norm1(x)
        if self.ffn is not None:
            y = self.ffn(y)
        else:
            y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
            y = self.dwconv(y)
            y = self.dropout(self.conv2(y).transpose(-1, 1))
        y = self.norm2(x + y)
        return y, attn


class Encoder(nn.Module):
    def __init__(self, attn_layers, conv_layers=None, norm_layer=None):
        super(Encoder, self).__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.conv_layers = nn.ModuleList(conv_layers) if conv_layers is not None else None
        self.norm = norm_layer

    def forward(self, x, attn_mask=None):
        # x [B, L, D]
        attns = []
        if self.conv_layers is not None:
            for attn_layer, conv_layer in zip(self.attn_layers, self.conv_layers):
                x, attn = attn_layer(x, attn_mask=attn_mask)
                x = conv_layer(x)
                attns.append(attn)
            x, attn = self.attn_layers[-1](x)
            attns.append(attn)
        else:
            for attn_layer in self.attn_layers:
                x, attn = attn_layer(x, attn_mask=attn_mask)
                attns.append(attn)

        if self.norm is not None:
            x = self.norm(x)

        return x, attns