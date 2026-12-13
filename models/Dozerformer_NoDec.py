import torch
from torch import nn
from einops import rearrange

from models.Dozerformer_EncDec import dozerformer_Encoder
from models.Attentions.REVIN import RevIN
from models.build_model_util import series_decomp_multi


# Ablation: Dozerformer_Linear with the decoder removed.
# One patch size, the Dozer encoder on the seasonal part, a linear layer on the trend.
# The encoder output (seq_len long) is mapped to pred_len by a linear projection instead of the decoder.
class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.epoch = 0
        self.mode = configs.mode
        assert self.mode in ["pretrain", 'finetune', "forecasting"], "Error mode."
        self.patch_size = configs.patch_size
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.in_channel = configs.data_dim
        self.embed_dim = configs.embed_dim
        configs.activation = 'gelu'

        self.revin_layer = RevIN(self.in_channel, affine=True, subtract_last=False)

        # Decomposition
        self.decomp_multi = series_decomp_multi(configs.moving_avg)

        # Seasonal encoder
        self.encoder_seasonal = dozerformer_Encoder(configs, mode='Seasonal')
        self.output_layer = nn.Conv2d(in_channels=self.embed_dim,
                                      out_channels=1,
                                      kernel_size=(1, 1))
        # Seasonal projection: seq_len -> pred_len, takes the place of the decoder
        self.seasonal_proj = nn.Linear(configs.seq_len, configs.pred_len)

        # Trend
        self.trend_model = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x_enc, x_dec,
                enc_self_mask=None, dec_self_mask=None, dec_enc_mask=None
                ) -> torch.tensor:
        x_enc = self.revin_layer(x_enc, 'norm')
        x_enc, trend_enc = self.decomp_multi(x_enc)

        # Seasonal: (b, d, seg_num, seg_len, ts_d) -> (b, d, seq_len, ts_d) -> (b, 1, seq_len, ts_d)
        encoder_output = self.encoder_seasonal(x_enc)
        seasonal_predict = self.encoder_seasonal.encoder_segment.concat(encoder_output)
        seasonal_predict = self.output_layer(seasonal_predict)
        seasonal_predict = rearrange(seasonal_predict, 'b 1 seq_len ts_d -> b ts_d seq_len')
        seasonal_predict = self.seasonal_proj(seasonal_predict)

        # Trend
        trend_enc = rearrange(trend_enc, 'b seq_len ts_d -> b ts_d seq_len')
        trend_predict = self.trend_model(trend_enc)

        final_predict = rearrange(seasonal_predict + trend_predict, 'b ts_d pred_len -> b pred_len ts_d')

        # Inverse Revin
        final_predict = self.revin_layer(final_predict, 'denorm')
        return final_predict
