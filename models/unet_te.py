import torch
import torch.nn as nn
import math
from diffusers.models.unets.unet_2d_blocks import (
    CrossAttnDownBlock2D,
    DownBlock2D,
    CrossAttnUpBlock2D,
    UpBlock2D,
    UNetMidBlock2DCrossAttn,
    Downsample2D,
    Upsample2D
)

class SinusoidalPositionEmbedding(nn.Module):
    """正弦位置编码，用于时间嵌入"""
    def __init__(self, dim, time_format='hourly'):
        super().__init__()
        self.dim = dim
        self.time_format = time_format
        
        if time_format == 'hourly':
            # 为小时级时间编码设置不同的频率
            self.year_freq = 1.0 / (365 * 24)  # 年频率
            self.month_freq = 1.0 / (30 * 24)   # 月频率
            self.day_freq = 1.0 / 24            # 日频率
            self.hour_freq = 1.0                # 小时频率

    def parse_hourly_time(self, time_codes):
        """解析小时级时间编码 (如2015010101)"""
        # 将时间编码转换为张量
        if isinstance(time_codes, torch.Tensor):
            time_tensor = time_codes
        else:
            time_tensor = torch.tensor(time_codes, dtype=torch.float32)
        
        # 解析年月日时
        # 假设格式为: YYYYMMDDHH
        years = (time_tensor // 1000000).float()  # 前4位是年
        months = ((time_tensor % 1000000) // 10000).float()  # 接下来2位是月
        days = ((time_tensor % 10000) // 100).float()  # 接下来2位是日
        hours = (time_tensor % 100).float()  # 最后2位是时
        
        return years, months, days, hours

    def forward(self, time):
        device = time.device
        
        if self.time_format == 'hourly':
            # 解析时间编码
            years, months, days, hours = self.parse_hourly_time(time)
            
            # 计算从某个基准时间开始的相对时间
            # 使用2010年1月1日0时作为基准
            base_year = 2010
            relative_years = years - base_year
            relative_months = months - 1  # 0-11
            relative_days = days - 1      # 0-30
            relative_hours = hours        # 0-23
            
            # 转换为总小时数
            total_hours = (relative_years * 365 * 24 + 
                          relative_months * 30 * 24 + 
                          relative_days * 24 + 
                          relative_hours)
            
            # 使用总小时数生成正弦位置编码
            half_dim = self.dim // 2
            embeddings = math.log(10000) / (half_dim - 1)
            embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
            embeddings = total_hours[:, None] * embeddings[None, :]
            embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
            
            return embeddings
        else:
            # 原始的正弦位置编码（用于扩散模型等）
            half_dim = self.dim // 2
            embeddings = math.log(10000) / (half_dim - 1)
            embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
            embeddings = time[:, None] * embeddings[None, :]
            embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
            return embeddings

class TimeEmbedding(nn.Module):
    """时间嵌入模块"""
    def __init__(self, time_dim, model_dim, time_format='hourly'):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbedding(time_dim, time_format),
            nn.Linear(time_dim, model_dim),
            nn.SiLU(),
            nn.Linear(model_dim, model_dim),
        )

    def forward(self, time):
        return self.time_mlp(time)

class DualStreamUNetTE(nn.Module):
    def __init__(self, in_channels_met=30, in_channels_pre=1, out_channels_met=5, out_channels_pre=1, 
                 down_block_types=('DownBlock2D','CrossAttnDownBlock2D', 'CrossAttnDownBlock2D', 'CrossAttnDownBlock2D'),
                 mid_block_types='UNetMidBlock2DCrossAttn',
                 up_block_types=('CrossAttnUpBlock2D', 'CrossAttnUpBlock2D', 'CrossAttnUpBlock2D','UpBlock2D'),
                 block_out_channels=(32, 64, 128, 256), num_attention_heads=8, cross_attention_dim=32,
                 time_dim=128, time_format='hourly'):
        super().__init__()
        
        # 共享参数配置
        self.block_out_channels = block_out_channels
        self.num_layers_per_block = 2
        self.transformer_layers_per_block = 1
        self.cross_attention_dim = cross_attention_dim
        self.time_dim = time_dim
        self.time_format = time_format
        
        # --------------------------
        # 时间编码模块
        # --------------------------
        self.time_embedding = TimeEmbedding(time_dim, block_out_channels[0] * 4, time_format)
        
        # --------------------------
        # 输入卷积层
        # --------------------------
        self.conv_in_met = nn.Conv2d(in_channels_met, block_out_channels[0], kernel_size=3, padding=1)
        self.conv_in_pre = nn.Conv2d(in_channels_pre, block_out_channels[0], kernel_size=3, padding=1)
        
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
                    temb_channels=block_out_channels[0] * 4,  # 时间嵌入通道数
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
                    temb_channels=block_out_channels[0] * 4,  # 时间嵌入通道数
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
                    temb_channels=block_out_channels[0] * 4,  # 时间嵌入通道数
                    num_layers=self.num_layers_per_block,
                    add_downsample=False,
                    resnet_eps=1e-5,
                    resnet_act_fn="silu",
                )
                
                # 模态B的下采样块
                down_block_pre = DownBlock2D(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    temb_channels=block_out_channels[0] * 4,  # 时间嵌入通道数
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
            temb_channels=block_out_channels[0] * 4,  # 时间嵌入通道数
            resnet_eps=1e-5,
            resnet_act_fn="silu",
            transformer_layers_per_block=self.transformer_layers_per_block,
            num_attention_heads=num_attention_heads,
            cross_attention_dim=block_out_channels[-1],
            use_linear_projection=False
        )
        
        self.mid_block_pre = UNetMidBlock2DCrossAttn(
            in_channels=block_out_channels[-1],
            temb_channels=block_out_channels[0] * 4,  # 时间嵌入通道数
            resnet_eps=1e-5,
            resnet_act_fn="silu",
            transformer_layers_per_block=self.transformer_layers_per_block,
            num_attention_heads=num_attention_heads,
            cross_attention_dim=block_out_channels[-1],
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
                    temb_channels=block_out_channels[0] * 4,  # 时间嵌入通道数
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
                    temb_channels=block_out_channels[0] * 4,  # 时间嵌入通道数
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
                    temb_channels=block_out_channels[0] * 4,  # 时间嵌入通道数
                    add_upsample=True,
                    resnet_eps=1e-5,
                    resnet_act_fn="silu",
                )
                up_block_pre = UpBlock2D(
                    num_layers=self.num_layers_per_block + 1,
                    in_channels=input_channel,
                    out_channels=output_channel,
                    prev_output_channel=prev_output_channel,
                    temb_channels=block_out_channels[0] * 4,  # 时间嵌入通道数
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
    
    def forward(self, x_a, x_b, timesteps=None):
        # --------------------------
        # 时间编码处理
        # --------------------------
        if timesteps is None:
            # 如果没有提供时间步，使用默认值
            timesteps = torch.zeros(x_a.shape[0], device=x_a.device, dtype=torch.long)
        
        # 生成时间嵌入
        temb = self.time_embedding(timesteps)
        
        # --------------------------
        # 输入处理
        # --------------------------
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
                    temb=temb,  # 添加时间嵌入
                    encoder_hidden_states=context_b  # 使用模态B作为上下文
                )
            
                # 模态B处理 (使用模态A作为上下文)
                x_b, res_b = downsample_block_pre(
                    hidden_states=x_b,
                    temb=temb,  # 添加时间嵌入
                    encoder_hidden_states=context_a  # 使用模态A作为上下文
                )
            else:
                x_a, res_a = downsample_block_met(hidden_states=x_a, temb=temb)  # 添加时间嵌入
                x_b, res_b = downsample_block_pre(hidden_states=x_b, temb=temb)  # 添加时间嵌入
            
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
            temb=temb,  # 添加时间嵌入
            encoder_hidden_states=context_b  # 使用模态B作为上下文
        )
        
        x_b = self.mid_block_pre(
            hidden_states=x_b,
            temb=temb,  # 添加时间嵌入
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
                    temb=temb,  # 添加时间嵌入
                    encoder_hidden_states=context_b,  # 使用模态B作为上下文
                    upsample_size=upsample_size,
                )
                
                # 模态B上采样 (使用模态A作为上下文)
                x_b = upsample_block_pre(
                    hidden_states=x_b,
                    res_hidden_states_tuple=res_samples_pre,
                    temb=temb,  # 添加时间嵌入
                    encoder_hidden_states=context_a,  # 使用模态A作为上下文
                    upsample_size=upsample_size,
                )
            else:
                x_a = upsample_block_met(hidden_states=x_a, temb=temb, res_hidden_states_tuple=res_samples_met, upsample_size=upsample_size)  # 添加时间嵌入
                x_b = upsample_block_pre(hidden_states=x_b, temb=temb, res_hidden_states_tuple=res_samples_pre, upsample_size=upsample_size)  # 添加时间嵌入
        
        # --------------------------
        # 输出处理
        # --------------------------
        out_a = self.conv_out_met(x_a)
        out_b = self.conv_out_pre(x_b)
        
        return out_a, out_b

# 示例用法
if __name__ == "__main__":
    # 创建带时间编码的双流UNet（使用小时级时间格式）
    dual_unet_te = DualStreamUNetTE(
        in_channels_met=29,      # 模态A的输入通道数
        in_channels_pre=3,      # 模态B的输入通道数
        out_channels_met=5,     # 模态A的输出通道数
        out_channels_pre=3,     # 模态B的输出通道数
        block_out_channels=(32, 64, 128, 256),  # 通道数配置
        num_attention_heads=4,
        cross_attention_dim=256,
        time_dim=128,  # 时间编码维度
        time_format='hourly'  # 使用小时级时间格式
    )
    
    # 模拟输入数据
    batch_size = 2
    x_a = torch.randn(batch_size, 29, 256, 256)  # 模态A输入
    x_b = torch.randn(batch_size, 3, 256, 256)  # 模态B输入
    
    # 小时级时间编码示例 (格式: YYYYMMDDHH)
    # 2015年1月1日1时, 2015年1月1日2时
    timesteps = torch.tensor([2015010101, 2015010102], dtype=torch.long)
    
    # 前向传播
    pred_a, pred_b = dual_unet_te(x_a, x_b, timesteps)
    
    print(f"模态A预测输出形状: {pred_a.shape}")  # 应为 [2, 5, 256, 256]
    print(f"模态B预测输出形状: {pred_b.shape}")  # 应为 [2, 3, 256, 256]
    print(f"时间步: {timesteps}")  # 应为 [2015010101, 2015010102]
    
    # 测试不同时间格式
    print("\n=== 测试不同时间格式 ===")
    
    # 1. 小时级时间格式
    hourly_times = torch.tensor([2015010101, 2015010102, 2015010103], dtype=torch.long)
    print(f"小时级时间: {hourly_times}")
    
    # 2. 扩散模型时间步（原始格式）
    diffusion_model = DualStreamUNetTE(
        in_channels_met=29,
        in_channels_pre=3,
        out_channels_met=5,
        out_channels_pre=3,
        time_dim=128,
        time_format='diffusion'  # 使用扩散模型格式
    )
    diffusion_times = torch.randint(0, 1000, (batch_size,))
    print(f"扩散时间步: {diffusion_times}")
    
    # 测试两种格式
    hourly_pred_a, hourly_pred_b = dual_unet_te(x_a, x_b, hourly_times)
    diffusion_pred_a, diffusion_pred_b = diffusion_model(x_a, x_b, diffusion_times)
    
    print("✅ 两种时间格式都正常工作!")
