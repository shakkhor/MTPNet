import torch
from torch import nn
from math import ceil
from einops import rearrange


# iTransformer-style variate mixing: each variate's series is one token and
# attention runs across variates. Residual with a zero-initialized output
# projection, so the block starts as an identity map.
class VariateMixer(nn.Module):
    def __init__(self, seq_len, d_model, n_heads, d_ff, n_layers, dropout, topk=0):
        super(VariateMixer, self).__init__()
        self.embed = nn.Linear(seq_len, d_model)
        # topk=0: the standard PyTorch layer (main model); topk>0: same weights, each token attends to its k best
        layer = (TopKEncoderLayer(d_model, n_heads, d_ff, dropout, activation='gelu', batch_first=True, topk=topk)
                 if topk > 0 else
                 nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, activation='gelu', batch_first=True))
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.proj = nn.Linear(d_model, seq_len)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        # The shape of x:[batch_size, ts_d, seq_len]
        return x + self.proj(self.encoder(self.embed(x)))


# Post-norm encoder layer whose self-attention keeps, for each query token, only its k highest scores
# (the rest get zero weight after the softmax). Parameters are those of nn.TransformerEncoderLayer, so with
# k >= number of tokens the output equals the standard layer's.
class TopKEncoderLayer(nn.TransformerEncoderLayer):
    def __init__(self, *args, topk, **kwargs):
        super().__init__(*args, **kwargs)
        self.topk = topk

    def forward(self, src, *args, **kwargs):  # masks are never used by the variate mixer
        x = self.norm1(src + self._topk_sa_block(src))
        return self.norm2(x + self._ff_block(x))

    def _topk_sa_block(self, x):
        attn = self.self_attn
        b, n, d = x.shape
        h = attn.num_heads
        q, k, v = nn.functional.linear(x, attn.in_proj_weight, attn.in_proj_bias).chunk(3, dim=-1)
        q, k, v = (rearrange(t, 'b n (h e) -> b h n e', h=h) for t in (q, k, v))
        scores = q @ k.transpose(-2, -1) / (d // h) ** 0.5
        if self.topk < n:
            kth = scores.topk(self.topk, dim=-1).values[..., -1:]
            scores = scores.masked_fill(scores < kth, float('-inf'))
        weights = nn.functional.dropout(scores.softmax(dim=-1), attn.dropout, self.training)
        out = attn.out_proj(rearrange(weights @ v, 'b h n e -> b n (h e)'))
        return self.dropout1(out)


# Dimension invariant embedding
class DI_embedding(nn.Module):
    def __init__(self, seg_len, embed_dim, dropout):
        super(DI_embedding, self).__init__()
        self.convs = nn.ModuleList()
        self.seg_len = seg_len
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.conv1 = nn.Conv2d(in_channels=1,
                                out_channels=embed_dim,
                                kernel_size=(3, 1),
                                padding='same')
        # for i in range(seg_len//6):
        #     self.convs.append(BasicBlock(inplanes=embed_dim, planes=embed_dim))
            # self.convs.append(nn.Conv2d(in_channels=embed_dim,
            #                     out_channels=embed_dim,
            #                     kernel_size=(3, 1),
            #                     padding='same'))
        self.norm = nn.LayerNorm(embed_dim)
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')

    def forward(self, x):
        x = self.conv1(x)
        x = self.tanh(x)
        return x

class TS_Segment(nn.Module):
    def __init__(self, seq_len, seg_len):
        super(TS_Segment, self).__init__()
        self.seg_len = seg_len
        self.seg_num = ceil(seq_len / self.seg_len)
        self.pad_len = self.seg_num * self.seg_len - seq_len

    def concat(self, x):
        # The shape of x:[batch_size, d_model, seg_num, seg_len, feature dims]
        batch_size, emb_d, seg_num, seg_len, ts_d = x.shape
        x = rearrange(x, 'b d_model seg_num seg_len ts_d -> b d_model (seg_num seg_len) ts_d')
        if self.pad_len != 0:
            x = x[:, :, :(seg_num*seg_len-self.pad_len), :]
        return x

    def forward(self, x):
        # The shape of x:[batch_size, d_model, seq_len, feature dims]
        batch_size, emb_d, ts_len, ts_d = x.shape
        if self.pad_len != 0:
            x = torch.cat([x, torch.zeros(batch_size, emb_d, self.pad_len, ts_d, device=x.device)], dim=2)
        # conduct segmentation to time series data to the time step dimension.
        x_segment = rearrange(x,
                              'b d_model (seg_num seg_len) ts_d -> b d_model seg_num seg_len ts_d',
                              seg_len=self.seg_len)
        return x_segment

def FFT_for_Period(x, k=2):
    # [B, T, C]
    xf = torch.fft.rfft(x, dim=0)
    # find period by amplitudes
    frequency_list = abs(xf).mean(-1)
    frequency_list[0] = 0
    _, top_list = torch.topk(frequency_list, k)
    top_list = top_list.detach().cpu().numpy()
    period = x.shape[0] // top_list
    period = period[period < 200]
    return period, abs(xf).mean(-1)[top_list]

class moving_avg(nn.Module):
    """
    Moving average block to highlight the trend of time series
    """

    def __init__(self, kernel_size, stride):
        super(moving_avg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # x shape: batch,seq_len,channels
        # padding on the both ends of time series
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x


class series_decomp(nn.Module):
    """
    Series decomposition block
    """

    def __init__(self, kernel_size):
        super(series_decomp, self).__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean


class series_decomp_multi(nn.Module):
    """
    Series decomposition block
    """

    def __init__(self, kernel_size):
        super(series_decomp_multi, self).__init__()
        self.kernel_size = kernel_size
        self.moving_avg = [moving_avg(kernel, stride=1) for kernel in kernel_size]

    def forward(self, x):
        trends = []
        residuals = []
        for smoother in self.moving_avg:
            trend_i = smoother(x)
            trends.append(trend_i)
            residuals.append(x - trend_i)

        seasonal = sum(residuals) / len(residuals)
        trend = sum(trends) / len(trends)
        return seasonal, trend