from model import common

import torch.nn as nn

def make_model(args, parent=False):
    return RCAN(args)

## Channel Attention (CA) Layer
class CALayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(CALayer, self).__init__()
        # 全局平均池化层，将输入特征图的空间维度压缩为1x1，得到每个通道的全局特征表示。
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        # 降维和升维
        self.conv_du = nn.Sequential(
                nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=True),
                nn.ReLU(inplace=True),# 
                nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=True),
                nn.Sigmoid() # 
        )

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv_du(y)
        return x * y

## Residual Channel Attention Block (RCAB)
class RCAB(nn.Module):
    def __init__(
        self, conv, n_feat, kernel_size, reduction,
        bias=True, bn=False, act=nn.ReLU(True), res_scale=1):
        
        super(RCAB, self).__init__()
        modules_body = []
        # RCAB由两个卷积层和一个CA层组成
        for i in range(2):
            modules_body.append(conv(n_feat, n_feat, kernel_size, bias=bias))
            if bn: modules_body.append(nn.BatchNorm2d(n_feat))
            if i == 0: modules_body.append(act)
        modules_body.append(CALayer(n_feat, reduction))
        self.body = nn.Sequential(*modules_body)
        self.res_scale = res_scale

    def forward(self, x):
        res = self.body(x)
        #res = self.body(x).mul(self.res_scale)
        res += x
        return res

## Residual Group (RG)
class ResidualGroup(nn.Module):
    def __init__(self, conv, n_feat, kernel_size, reduction, act, res_scale, n_resblocks):
        super(ResidualGroup, self).__init__()
        modules_body = []
        modules_body = [
            # 
            RCAB(
                conv, n_feat, kernel_size, reduction, bias=True, bn=False, act=nn.ReLU(True), res_scale=1) \
            for _ in range(n_resblocks)]
        # 
        modules_body.append(conv(n_feat, n_feat, kernel_size))
        
        self.body = nn.Sequential(*modules_body)
# forward函数中，输入x首先通过self.body进行处理，得到res。然后将res与输入x相加，形成残差连接。这种设计允许网络更容易地学习到输入和输出之间的差异，从而提高训练效率和模型性能。最后返回res作为输出。
    def forward(self, x):
        res = self.body(x)
        res += x
        return res

class RCAN(nn.Module):
    def __init__(self, args, conv=common.default_conv):
        super(RCAN, self).__init__()
        
        n_resgroups = args.n_resgroups# RG的数量
        n_resblocks = args.n_resblocks# RCAB的数量
        n_feats = args.n_feats# 特征图数量
        kernel_size = 3# 卷积核大小
        reduction = args.reduction # REDUCTION因子
        scale = args.scale[0]# 放大倍数
        act = nn.ReLU(True)# 激活函数
        
        # RGB mean for DIV2K 1-800 
        #rgb_mean = (0.4488, 0.4371, 0.4040)
        # RGB mean for DIVFlickr2K 1-3450
        # rgb_mean = (0.4690, 0.4490, 0.4036)
        #解释
        #根据训练数据集的不同，选择不同的RGB均值进行归一化处理。对于DIV2K数据集，使用(0.4488, 0.4371, 0.4040)作为RGB均值；对于DIVFlickr2K数据集，使用(0.4690, 0.4490, 0.4036)作为RGB均值。这些均值是根据数据集的统计特性计算得出的，可以帮助模型更好地学习图像的特征。
        if args.data_train == 'DIV2K':
            print('Use DIV2K mean (0.4488, 0.4371, 0.4040)')
            rgb_mean = (0.4488, 0.4371, 0.4040)
        elif args.data_train == 'DIVFlickr2K':
            print('Use DIVFlickr2K mean (0.4690, 0.4490, 0.4036)')
            rgb_mean = (0.4690, 0.4490, 0.4036)
        #解释 
        
        rgb_std = (1.0, 1.0, 1.0)
        # 
        self.sub_mean = common.MeanShift(args.rgb_range, rgb_mean, rgb_std)
        
        # define head module
        #head模块由一个卷积层组成，输入通道数为args.n_colors（通常为3，表示RGB图像），输出通道数为n_feats（特征图数量），卷积核大小为kernel_size。这个模块的作用是将输入图像转换为特征图，为后续的残差组和注意力机制提供输入。
        modules_head = [conv(args.n_colors, n_feats, kernel_size)]

        # define body module
        #
        modules_body = [
            ResidualGroup(
                conv, n_feats, kernel_size, reduction, act=act, res_scale=args.res_scale, n_resblocks=n_resblocks) \
            for _ in range(n_resgroups)]
        # 
        modules_body.append(conv(n_feats, n_feats, kernel_size))

        # define tail module
        # tail模块由一个上采样模块和一个卷积层组成。上采样模块使用common.Upsampler函数，根据scale参数进行图像放大，输入通道数为n_feats，输出通道数也为n_feats，激活函数设置为False。卷积层的输入通道数为n_feats，输出通道数为args.n_colors（通常为3，表示RGB图像），卷积核大小为kernel_size。这个模块的作用是将经过残差组处理后的特征图进行上采样，并最终转换回RGB图像。
        modules_tail = [
            common.Upsampler(conv, scale, n_feats, act=False),
            conv(n_feats, args.n_colors, kernel_size)]
        # 
        self.add_mean = common.MeanShift(args.rgb_range, rgb_mean, rgb_std, 1)
        # head、body和tail模块分别由Sequential容器组成，包含了前面定义的卷积层、残差组和上采样模块。通过Sequential容器，可以将这些模块按顺序连接起来，形成完整的RCAN模型结构。
        self.head = nn.Sequential(*modules_head)
        self.body = nn.Sequential(*modules_body)
        self.tail = nn.Sequential(*modules_tail)
    #forward函数定义了RCAN模型的前向传播过程
    def forward(self, x):
        
        x = self.sub_mean(x)
        x = self.head(x)

        res = self.body(x)
        res += x

        x = self.tail(res)
        x = self.add_mean(x)

        return x 
    # load_state_dict函数用于加载预训练模型的权重参数。它首先获取当前模型的状态字典（own_state），然后遍历传入的state_dict中的每个参数。如果参数名称在当前模型的状态字典中存在，并且参数类型是nn.Parameter，则将其转换为数据类型。
    # 接下来，尝试将预训练模型的参数复制到当前模型中对应的参数位置。如果复制过程中发生异常（例如维度不匹配），则根据参数名称判断是否是上采样模块（tail）相关的参数，如果是，则打印替换预训练上采样模块的提示信息；否则，抛出运行时错误，说明参数维度不匹配。如果strict参数为True，还会检查是否有未使用的键或缺失的键，并抛出相应的错误信息。
    def load_state_dict(self, state_dict, strict=False):
        own_state = self.state_dict()
        for name, param in state_dict.items():
            if name in own_state:
                if isinstance(param, nn.Parameter):
                    param = param.data
                try:
                    own_state[name].copy_(param)
                except Exception:
                    if name.find('tail') >= 0:
                        print('Replace pre-trained upsampler to new one...')
                    else:
                        raise RuntimeError('While copying the parameter named {}, '
                                           'whose dimensions in the model are {} and '
                                           'whose dimensions in the checkpoint are {}.'
                                           .format(name, own_state[name].size(), param.size()))
            elif strict:
                if name.find('tail') == -1:
                    raise KeyError('unexpected key "{}" in state_dict'
                                   .format(name))

        if strict:
            missing = set(own_state.keys()) - set(state_dict.keys())
            if len(missing) > 0:
                raise KeyError('missing keys in state_dict: "{}"'.format(missing))