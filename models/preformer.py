import torch
from torch import nn
import torch.nn.functional as F
from .modules import ConvSC
from functools import partial
# from .backbones import mit_b2, Block
from .backbones import backbone, Block


class MLP(nn.Module):
    """
    Linear Embedding
    """
    def __init__(self, input_dim=2048, embed_dim=768):
        super().__init__()
        self.proj = nn.Linear(input_dim, embed_dim)

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)
        x = self.proj(x)
        return x
    

class Encoder(nn.Module):
    def __init__(self, C_in, C_hid, N_S):
        super(Encoder, self).__init__()
        self.enc = backbone(in_chans=C_in, embed_dims=C_hid, depths=N_S)

    def forward(self, x):  # B*4, 3, 128, 128
        latent = self.enc(x)
        return latent

    
# class Decoder(nn.Module):
#     def __init__(self, C_hid, C_out):
#         super(Decoder, self).__init__()
#         strides = [1, 2, 2]
#         self.dec = nn.Sequential(
#             ConvSC(C_hid, C_hid, stride=strides[0], transpose=False),
#             *[ConvSC(C_hid, C_hid, stride=s, transpose=True) for s in strides[1:]],
#         )
#         self.conv = nn.Conv2d(C_hid, C_out, 3, 1, 1)

#     def forward(self, hid):
#         for i in range(len(self.dec)):
#             hid = self.dec[i](hid)
#         out = self.conv(hid)
#         return out

class Decoder(nn.Module):
    def __init__(self, C_in, C_hid, C_out):
        super(Decoder, self).__init__()
        strides = [2, 1, 2, 1]
        self.sq1 = ConvSC(C_in, C_hid, stride=1)
        self.sq2 = ConvSC(C_in//2, C_hid//2, stride=1)
        self.dec = nn.Sequential( 
            *[ConvSC(C_hid, C_hid, stride=s, transpose=True) for s in strides[:-1]],
            ConvSC(C_hid+C_hid//2, C_hid, stride=strides[-1])
        )
        self.readout = nn.Conv2d(C_hid, C_out, 1)

    def forward(self, hid, enc1=None):
        hid = self.sq1(hid)
        for i in range(0,len(self.dec)-1):
            hid = self.dec[i](hid)
        hid = F.interpolate(hid, size=enc1.shape[-2:], mode='bilinear', align_corners=True)
        enc1 = self.sq2(enc1)
        Y = self.dec[-1](torch.cat([hid, enc1], dim=1))
        Y = self.readout(Y)

        return Y


class Mid_Xnet(nn.Module):
    def __init__(self, channel_in, channel_hid, N_T, incep_ker=[3, 5, 7, 11], groups=8):
        super(Mid_Xnet, self).__init__()

        self.N_T = N_T
        dpr = [x.item() for x in torch.linspace(0, 0.1, N_T)]
        # enc_layers = [BasicConv2d(channel_in, channel_hid//2, kernel_size=1, stride=1, padding=0)]
        enc_layers = []
        for i in range(N_T):
            enc_layers.append(Block(dim=channel_hid, num_heads=4, mlp_ratio=4, qkv_bias=True, qk_scale=None,
                                    drop=0., attn_drop=0.,  drop_path=dpr[i], norm_layer=partial(nn.LayerNorm, eps=1e-6),
                                    sr_ratio=8))

        self.enc = nn.Sequential(*enc_layers)
        self.mlp1 = nn.Linear(channel_in, channel_hid)
        self.norm1 = nn.LayerNorm(channel_hid)

        self.mlp2 = nn.ModuleList(nn.Linear(channel_hid, channel_in) for _ in range(N_T//4))
        self.norm2 = nn.ModuleList(nn.LayerNorm(channel_in) for _ in range(N_T//4))

    def forward(self, x):
        B, T, C, H, W = x.shape
        # B TC H W
        x = x.reshape(B, T*C, H, W)
        # B HW TC
        x = x.flatten(2).transpose(1, 2)

        x = self.norm1(self.mlp1(x))

        # encoder
        hids = []
        z = x
        for i in range(self.N_T):
            z = self.enc[i](z, H, W, True)
            if (i+1)%4==0:
                hids.append(z)

        y = []
        for i, hid in enumerate(hids):
            z = self.norm2[i](self.mlp2[i](hid))
            y.append(z.permute(0, 2, 1).reshape(B, T*C, H, W))
        return y

# class SimVP(nn.Module):
#     def __init__(self, shape_in, hid_S=64, N_S=4, num_classes=1):
#         super(SimVP, self).__init__()
#         C, H, W = shape_in
#         self.enc = Encoder(C, hid_S, N_S)
#         self.dec = Decoder(hid_S, num_classes)

#     def freeze(self, layer):
#         for child in layer.children():
#             for param in child.parameters():
#                 param.requires_grad = False

#     def forward(self, x_raw):
#         # x_raw = torch.randn(8, 6, 12, 128, 256)
#         B, C, H, W = x_raw.shape

#         embed = self.enc(x_raw)

#         out = self.dec(embed)
#         # out = F.interpolate(out, size=(H,W))
#         return out

class Preformer(nn.Module):
    def __init__(self, shape_in, hid_S=64, hid_T=256, N_S=2, N_T=2, incep_ker=[3, 5, 7, 11], groups=8, C_in_other=12,
                 num_classes=1):
        super(Preformer, self).__init__()
        T, C, H, W = shape_in
        self.enc = Encoder(C, hid_S, N_S)
        self.hid = Mid_Xnet(T*hid_T, hid_T, N_T, incep_ker, groups)
        self.dec = Decoder(T*hid_T, hid_T, num_classes)

    def freeze(self, layer):
        for child in layer.children():
            for param in child.parameters():
                param.requires_grad = False

    def random_masking(self, shape, pre):
        """
        Perform per-sample random masking by per-sample shuffling.
        Per-sample shuffling is done by argsort random noise.
        x: [N, L, D], sequence
        """
        N, len_keep, D = shape  # batch, length, dim
        pre = pre.view(N, -1)

        # sort noise for each sample
        ids_shuffle = torch.argsort(pre, dim=1, descending=True)  # ascend: large is keep, small is remove
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        return ids_restore

    def unshuffle(self, x, ids_restore):
        mask_token = nn.Parameter(torch.zeros(1, 1, x.shape[-1])).cuda()
        mask_tokens = mask_token.repeat(x.shape[0], ids_restore.shape[1] + 1 - x.shape[1], 1)
        x = torch.cat([x, mask_tokens], dim=1)  # no cls token
        x = torch.gather(x, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2]))  # unshuffle

        return x

    def forward(self, x):
        B, T, C, H, W = x.shape
        
        x_ = x.view(B*T, C, H, W)
        embed = self.enc(x_)

        # perm = torch.randperm(x.size(0))
        # x_shuffled = x[perm]
        # x_shuffled = x_shuffled.view(B*T, C, H, W)
        # embed2 = self.enc(x_shuffled)

        # print(torch.allclose(embed[0], embed2[0][torch.argsort(perm)], atol=1e-6))
        # print(torch.allclose(embed[-1], embed2[-1][torch.argsort(perm)], atol=1e-6))

        _, C_3, H_3, W_3 = embed[0].shape
        _, C_4, H_4, W_4 = embed[-1].shape
        
        z = embed[-1].view(B, T, C_4, H_4, W_4)
        hids = self.hid(z)

        # perm = torch.randperm(z.size(0))
        # z_shuffled = z[perm]
        # hids2 = self.hid(z_shuffled)

        # for hid, hid2 in zip(hids, hids2):
        #     print(torch.allclose(hid, hid2[torch.argsort(perm)], atol=1e-6))
        # hid = hid.reshape(B, T*C_4, H_4, W_4)

        # # hidden.reverse()
        bottom = embed[0].reshape(B, T*C_3, H_3, W_3)
        Y = []
        for hid in hids:
            pred = self.dec(hid, bottom)
            pred = F.interpolate(pred, size=(H, W), mode='bilinear', align_corners=True)

            # perm = torch.randperm(bottom.size(0))
            # hid_shuffled = hid[perm]
            # bottom_shuffled = bottom[perm]
            # pred_shuffled = self.dec(hid_shuffled, bottom_shuffled)[torch.argsort(perm)]
            # pred_shuffled = F.interpolate(pred_shuffled, size=(H, W), mode='bilinear', align_corners=True)

            # print(torch.allclose(pred, pred_shuffled, atol=1e-6))

            Y.append(pred.reshape(B, 1, H, W))
        return torch.cat(Y, dim=1)
