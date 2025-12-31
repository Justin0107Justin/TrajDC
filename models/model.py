import torch 
import torch.nn as nn
from .pos_encoding import get_pos_encoder


def get_model(args, config):
    model_config = config["model"][args.model]
    if args.model == "SIMformer":
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        return SIMformer(
        feat_dim=2,  # input dim
        hidden_dim=args.hidden_dim,
        num_layers=model_config["num_layers"],
        n_heads=model_config["n_heads"], 
        dimfeedforward=2 * args.hidden_dim,
        pos_encoding=model_config["pos_encoding"],
        ).to(args.device)
    elif args.model == "LSTM":
        return my_LSTM(
            feat_dim=2,
            hidden_dim=args.hidden_dim,
            num_layers=model_config["num_layers"],
            hidden_size=model_config["hidden_size"], 
            bidirectional=model_config["bidirectional"],
            pos_encoding=model_config["pos_encoding"],
        ).to(args.device)
    else:
        assert False


def mean_pooling(x, padding_masks):
    """
    input: batch_size, seq_len, hidden_dim 
    output: batch_size, hidden_dim 
    """
    x = x * padding_masks.unsqueeze(-1)
    x = torch.sum(x, dim=1)/torch.sum(padding_masks, dim=1).unsqueeze(-1)  #  mean pooling excluding the padding part. 
    return x

class SIMformer(nn.Module):
    def __init__(self, feat_dim, hidden_dim, dimfeedforward=256, n_heads=16, num_layers=1, 
                 pos_encoding="learnable"):
        """ SIMformer, a 1-layer vanilla siamese transformer, Encoder Only
        Args:
            - feat_dim (int): Input feature dimension, for trajectory data, feat_dim=2, which is longitude and latitude
            - hidden_dim (int): Dimension after linear mapping of longitude and latitude, which is the input dimension of transformer
            - dimfeedforward (int): Dimension of feedforward network in transformer
            - n_heads (int): Number of heads in multi-head attention in transformer
            - num_layers (int): Number of layers in transformer
            - pos_encoding (str): Position encoding method, can be learnable or sin_cos
        """
        super(SIMformer, self).__init__()
        self.hidden_dim = hidden_dim
        self.max_seq_len = 200 # set according to the maximum trajectory length in the dataset, and used for positional encoding
        self.project_inp = nn.Linear(feat_dim, hidden_dim) # point dimensionality enhancement
        self.pos_enc = get_pos_encoder(pos_encoding)(hidden_dim, max_len=self.max_seq_len, batch_first=True)
        encoder_layer = nn.TransformerEncoderLayer(d_model = hidden_dim, nhead = n_heads, dim_feedforward= dimfeedforward, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)  # num_layers: block的数量
        # This is to ensure that the output is a positive number, 
        # controlling the range of similarity between 0 and 1, because sometimes cosine similarity is used.
        self.act = nn.ReLU()
    
    def forward(self, x, padding_masks):
        input = self.project_inp(x)
        input = self.pos_enc(input)
        output = self.transformer_encoder(input, src_key_padding_mask=~padding_masks.bool())
        output = mean_pooling(output, padding_masks)
        output = self.act(output)
        return output

    
class my_LSTM(nn.Module):
    def __init__(self, feat_dim, hidden_dim, num_layers=2, hidden_size=128, bidirectional=False
                 , pos_encoding="learnable"):
        """ 
        Args:
            - feat_dim (int): Input feature dimension, for trajectory data, feat_dim=2, which is longitude and latitude
            - hidden_dim (int): Dimension after linear mapping of longitude and latitude, which is the input dimension of rnn
            - num_layers (int): Number of layers in rnn
            - 
            - pos_encoding (str): Position encoding method, can be learnable or sin_cos
        """
        super(my_LSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.max_seq_len = 200 # set according to the maximum trajectory length in the dataset, and used for positional encoding
        self.project_inp = nn.Linear(feat_dim, hidden_dim) # point dimensionality enhancement
        self.pos_enc = get_pos_encoder(pos_encoding)(hidden_dim, max_len=self.max_seq_len, batch_first=True)
        self.rnn = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_size,
            batch_first=True,
            num_layers=num_layers, 
            bidirectional=bidirectional
        )
    
        # This is to ensure that the output is a positive number, 
        # controlling the range of similarity between 0 and 1, because sometimes cosine similarity is used.
        self.act = nn.ReLU()
    
    def forward(self, x, padding_masks):
        input = self.project_inp(x)
        input = self.pos_enc(input)
        output = self.rnn(input)[0]
        output = mean_pooling(output, padding_masks)
        # output = self.act(output)
        return output
