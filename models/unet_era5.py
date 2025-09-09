import torch
import torch.nn as nn
from diffusers.models.unets.unet_2d_blocks import (
    CrossAttnDownBlock2D,
    DownBlock2D,
    CrossAttnUpBlock2D,
    UpBlock2D,
    UNetMidBlock2DCrossAttn,
    Downsample2D,
    Upsample2D
)
# from unet_2d_blocks import CrossAttnDownBlock2D

class DualStreamUNet(nn.Module):
    def __init__(self, in_channels_met=30, in_channels_pre=1, out_channels_met=5, out_channels_pre=1, 
                 down_block_types=('DownBlock2D','CrossAttnDownBlock2D', 'CrossAttnDownBlock2D', 'CrossAttnDownBlock2D'),
                 mid_block_types='UNetMidBlock2DCrossAttn',
                 up_block_types=('CrossAttnUpBlock2D', 'CrossAttnUpBlock2D', 'CrossAttnUpBlock2D','UpBlock2D'),
                 block_out_channels=(32, 64, 128, 256), num_attention_heads=8, cross_attention_dim=32):
        super().__init__()
        
        # 共享参数配置
        self.block_out_channels = block_out_channels
        self.num_layers_per_block = 2
        self.transformer_layers_per_block = 1
        self.cross_attention_dim = cross_attention_dim
        
        # --------------------------
        # 输入卷积层（气象多变量分组提取）
        # --------------------------
        self.use_grouped_met = in_channels_met == 29
        if self.use_grouped_met:
            # 前4个通道为4个不同变量，分别使用独立的1->C卷积
            self.met_single_var_convs = nn.ModuleList([
                nn.Conv2d(1, block_out_channels[0], kernel_size=3, padding=1)
                for _ in range(4)
            ])
            # 后续25个通道由5个变量组成，每个变量跨5个等压层，使用5->C卷积
            self.met_group_var_convs = nn.ModuleList([
                nn.Conv2d(5, block_out_channels[0], kernel_size=3, padding=1)
                for _ in range(5)
            ])
        else:
            # 回退到简单的堆叠卷积
            self.conv_in_met = nn.Conv2d(in_channels_met, block_out_channels[0], kernel_size=3, padding=1)

        # 降水（或另一模态）保持原有简单输入卷积
        self.conv_in_pre = nn.Conv2d(in_channels_pre, block_out_channels[0], kernel_size=3, padding=1)
        # self.conv_in_met = Downsample2D(in_channels_met, use_conv=True, out_channels=block_out_channels[0], padding=1, name="op")
        # self.conv_in_pre = Downsample2D(in_channels_pre, use_conv=True, out_channels=block_out_channels[0], padding=1, name="op")
        # --------------------------
        # 下采样路径
        # --------------------------
        self.down_blocks_met = nn.ModuleList([])
        self.down_blocks_pre = nn.ModuleList([])
        
        out_channels = block_out_channels[0]
        for i, down_block_type in enumerate(down_block_types):
            in_channels = out_channels
            out_channels = block_out_channels[i]
            is_final_block = i == len(block_out_channels) - 1
            
            # 模态A的下采样块
            if down_block_type == 'CrossAttnDownBlock2D':
                down_block_met = CrossAttnDownBlock2D(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    temb_channels=None,
                    num_layers=self.num_layers_per_block,
                    transformer_layers_per_block=self.transformer_layers_per_block,
                    num_attention_heads=num_attention_heads,
                    add_downsample=False,
                    cross_attention_dim=in_channels,
                    use_linear_projection=True
                )
                
                # 模态B的下采样块
                down_block_pre = CrossAttnDownBlock2D(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    temb_channels=None,
                    num_layers=self.num_layers_per_block,
                    transformer_layers_per_block=self.transformer_layers_per_block,
                    num_attention_heads=num_attention_heads,
                    add_downsample=not is_final_block,
                    cross_attention_dim=in_channels,
                    use_linear_projection=True
                )
            elif down_block_type == 'DownBlock2D':
                down_block_met = DownBlock2D(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    temb_channels=None,
                    num_layers=self.num_layers_per_block,
                    add_downsample=False,
                    resnet_eps=1e-5,
                    resnet_act_fn="silu",
                )
                
                # 模态B的下采样块
                down_block_pre = DownBlock2D(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    temb_channels=None,
                    num_layers=self.num_layers_per_block,
                    add_downsample=not is_final_block,
                    resnet_eps=1e-5,
                    resnet_act_fn="silu",
                )
            
            self.down_blocks_met.append(down_block_met)
            self.down_blocks_pre.append(down_block_pre)
        
        # --------------------------
        # 中间块
        # --------------------------
        self.mid_block_met = UNetMidBlock2DCrossAttn(
            in_channels=block_out_channels[-1],
            temb_channels=None,
            resnet_eps=1e-5,
            resnet_act_fn="silu",
            transformer_layers_per_block=self.transformer_layers_per_block,
            num_attention_heads=num_attention_heads,
            cross_attention_dim=cross_attention_dim,
            use_linear_projection=False
        )
        
        self.mid_block_pre = UNetMidBlock2DCrossAttn(
            in_channels=block_out_channels[-1],
            temb_channels=None,
            resnet_eps=1e-5,
            resnet_act_fn="silu",
            transformer_layers_per_block=self.transformer_layers_per_block,
            num_attention_heads=num_attention_heads,
            cross_attention_dim=cross_attention_dim,
            use_linear_projection=False
        )
        
        # --------------------------
        # 上采样路径
        # --------------------------
        self.up_blocks_met = nn.ModuleList([])
        self.up_blocks_pre = nn.ModuleList([])
        self.up_blocks = nn.ModuleList([])

        self.num_upsamplers = 0
        reversed_block_channels = list(reversed(block_out_channels))
        output_channel = reversed_block_channels[0]
        for i, up_block_type in enumerate(up_block_types):
            is_final_block = i == len(block_out_channels) - 1

            prev_output_channel = output_channel
            output_channel = reversed_block_channels[i]
            input_channel = reversed_block_channels[min(i + 1, len(block_out_channels) - 1)]
            
            if not is_final_block:
                add_upsample = True
                self.num_upsamplers += 1
            else:
                add_upsample = False

            if up_block_type == 'CrossAttnUpBlock2D':
                # 模态A的上采样块
                up_block_met = CrossAttnUpBlock2D(
                    num_layers=self.num_layers_per_block,
                    transformer_layers_per_block=self.transformer_layers_per_block,
                    in_channels=output_channel,
                    out_channels=output_channel,
                    prev_output_channel=prev_output_channel,
                    temb_channels=None,
                    resnet_eps=1e-5,
                    resnet_act_fn="silu",
                    num_attention_heads=num_attention_heads,
                    add_upsample=add_upsample,
                    cross_attention_dim=prev_output_channel,
                    use_linear_projection=True
                )
                
                # 模态B的上采样块
                up_block_pre = CrossAttnUpBlock2D(
                    num_layers=self.num_layers_per_block + 1,
                    transformer_layers_per_block=self.transformer_layers_per_block,
                    in_channels=input_channel,
                    out_channels=output_channel,
                    prev_output_channel=prev_output_channel,
                    temb_channels=None,
                    resnet_eps=1e-5,
                    resnet_act_fn="silu",
                    num_attention_heads=num_attention_heads,
                    add_upsample=add_upsample,
                    cross_attention_dim=prev_output_channel,
                    use_linear_projection=True
                )

            elif up_block_type == "UpBlock2D":
                up_block_met = UpBlock2D(
                    num_layers=self.num_layers_per_block,
                    in_channels=input_channel,
                    out_channels=output_channel,
                    prev_output_channel=prev_output_channel,
                    temb_channels=None,
                    add_upsample=True,
                    resnet_eps=1e-5,
                    resnet_act_fn="silu",
                )
                up_block_pre = UpBlock2D(
                    num_layers=self.num_layers_per_block + 1,
                    in_channels=input_channel,
                    out_channels=output_channel,
                    prev_output_channel=prev_output_channel,
                    temb_channels=None,
                    add_upsample=True,
                    resnet_eps=1e-5,
                    resnet_act_fn="silu",
                )
            
            self.up_blocks_met.append(up_block_met)
            self.up_blocks_pre.append(up_block_pre)
            
            if i>0:
                up_sampler = Upsample2D(output_channel, use_conv=True, out_channels=output_channel)
                self.up_blocks.append(up_sampler)
        
        # --------------------------
        # 输出卷积层
        # --------------------------
        self.conv_out_met = nn.Sequential(
            nn.GroupNorm(32, block_out_channels[0]),
            nn.SiLU(),
            nn.Conv2d(block_out_channels[0], out_channels_met, kernel_size=3, padding=1)
        )
        
        self.conv_out_pre = nn.Sequential(
            nn.GroupNorm(32, block_out_channels[0]),
            nn.SiLU(),
            nn.Conv2d(block_out_channels[0], out_channels_pre, kernel_size=3, padding=1)
        )
    
    def prepare_cross_attention_input(self, feature_map):
        """将特征图转换为交叉注意力所需的格式：(batch, seq_len, dim)"""
        batch, channels, height, width = feature_map.shape
        # 展平空间维度
        return feature_map.permute(0, 2, 3, 1).reshape(batch, height * width, channels)
    
    def forward(self, x_a, x_b):
        # --------------------------
        # 输入处理
        # --------------------------
        if self.use_grouped_met:
            # 变量级特征提取并融合
            fused = None
            # 前4个单变量（通道 0~3）
            for i in range(4):
                feat = self.met_single_var_convs[i](x_a[:, i:i+1, :, :])
                fused = feat if fused is None else fused + feat
            # 后5个跨等压层的变量组（每组5个通道）：[4:9), [9:14), [14:19), [19:24), [24:29)
            for j in range(5):
                start = 4 + j * 5
                end = start + 5
                feat = self.met_group_var_convs[j](x_a[:, start:end, :, :])
                fused = fused + feat
            x_a = fused
        else:
            x_a = self.conv_in_met(x_a)
        x_b = self.conv_in_pre(x_b)
        
        # 保存跳跃连接
        down_block_res_samples_met = (x_a,)
        down_block_res_samples_pre = (x_b,)
        
        # --------------------------
        # 下采样路径
        # --------------------------
        for downsample_block_met, downsample_block_pre in zip(self.down_blocks_met, self.down_blocks_pre):
            if hasattr(downsample_block_met, "has_cross_attention") and downsample_block_met.has_cross_attention:

                # 准备交叉注意力输入
                context_a = self.prepare_cross_attention_input(x_a)
                context_b = self.prepare_cross_attention_input(x_b)
            
                # 模态A处理 (使用模态B作为上下文)
                x_a, res_a = downsample_block_met(
                    hidden_states=x_a,
                    temb=None,
                    encoder_hidden_states=context_b  # 使用模态B作为上下文
                )
            
                # 模态B处理 (使用模态A作为上下文)
                x_b, res_b = downsample_block_pre(
                    hidden_states=x_b,
                    temb=None,
                    encoder_hidden_states=context_a  # 使用模态A作为上下文
                )
            else:
                x_a, res_a = downsample_block_met(hidden_states=x_a, temb=None)
                x_b, res_b = downsample_block_pre(hidden_states=x_b, temb=None)
            
            # 保存跳跃连接
            down_block_res_samples_met += res_a
            down_block_res_samples_pre += res_b
        
        # --------------------------
        # 中间块
        # --------------------------
        context_a = self.prepare_cross_attention_input(x_a)
        context_b = self.prepare_cross_attention_input(x_b)
        
        x_a = self.mid_block_met(
            hidden_states=x_a,
            temb=None,
            encoder_hidden_states=context_b  # 使用模态B作为上下文
        )
        
        x_b = self.mid_block_pre(
            hidden_states=x_b,
            temb=None,
            encoder_hidden_states=context_a  # 使用模态A作为上下文
        )
        
        # --------------------------
        # 上采样路径
        # --------------------------
        for i, (upsample_block_met, upsample_block_pre) in enumerate(zip(self.up_blocks_met, self.up_blocks_pre)):
            is_final_block = i == len(self.up_blocks_met) - 1

            res_samples_met = down_block_res_samples_met[-len(upsample_block_met.resnets) :]
            down_block_res_samples_met = down_block_res_samples_met[: -len(upsample_block_met.resnets)]

            res_samples_pre = down_block_res_samples_pre[-len(upsample_block_pre.resnets) :]
            down_block_res_samples_pre = down_block_res_samples_pre[: -len(upsample_block_pre.resnets)]
            
            if not is_final_block:
                upsample_size = down_block_res_samples_pre[-1].shape[2:]
            else:
                upsample_size = (256, 256)
            
            if i >0:
                upsamples_met = []
                for j in range(len(res_samples_met)):
                    upsamples_met.append(self.up_blocks[i-1](res_samples_met[j], output_size=x_a.shape[-2:]))
                res_samples_met = upsamples_met

            if hasattr(upsample_block_met, "has_cross_attention") and upsample_block_met.has_cross_attention:
                # 准备交叉注意力输入
                context_a = self.prepare_cross_attention_input(x_a)
                context_b = self.prepare_cross_attention_input(x_b)      

                # 模态A上采样 (使用模态B作为上下文)
                x_a = upsample_block_met(
                    hidden_states=x_a,
                    res_hidden_states_tuple=res_samples_met,
                    temb=None,
                    encoder_hidden_states=context_b,  # 使用模态B作为上下文
                    upsample_size=upsample_size,
                )
                
                # 模态B上采样 (使用模态A作为上下文)
                x_b = upsample_block_pre(
                    hidden_states=x_b,
                    res_hidden_states_tuple=res_samples_pre,
                    temb=None,
                    encoder_hidden_states=context_a,  # 使用模态A作为上下文
                    upsample_size=upsample_size,
                )
            else:
                x_a = upsample_block_met(hidden_states=x_a, temb=None, res_hidden_states_tuple=res_samples_met, upsample_size=upsample_size,)
                x_b = upsample_block_pre(hidden_states=x_b, temb=None, res_hidden_states_tuple=res_samples_pre, upsample_size=upsample_size,)
        
        # --------------------------
        # 输出处理
        # --------------------------
        out_a = self.conv_out_met(x_a)
        out_b = self.conv_out_pre(x_b)
        
        return out_a, out_b

# 示例用法
if __name__ == "__main__":
    # 创建双流UNet
    dual_unet = DualStreamUNet(
        in_channels_met=29,      # 模态A的输入通道数 (如MRI)
        in_channels_pre=3,      # 模态B的输入通道数 (如CT)
        out_channels_met=5,     # 模态A的输出通道数
        out_channels_pre=3,     # 模态B的输出通道数
        block_out_channels=(32, 64, 128, 256),  # 通道数配置
        num_attention_heads=4,
        cross_attention_dim=256
    )
    
    # 模拟输入数据
    batch_size = 2
    x_a = torch.randn(batch_size, 29, 32, 32)  # 模态A输入
    x_b = torch.randn(batch_size, 3, 256, 256)  # 模态B输入
    
    # 前向传播
    pred_a, pred_b = dual_unet(x_a, x_b)
    
    print(f"模态A预测输出形状: {pred_a.shape}")  # 应为 [2, 1, 128, 128]
    print(f"模态B预测输出形状: {pred_b.shape}")  # 应为 [2, 3, 128, 128]