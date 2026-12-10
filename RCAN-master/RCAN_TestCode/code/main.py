import torch

import utility
import data
import model
import loss
from option import args
from trainer import Trainer

torch.manual_seed(args.seed)# 设置随机种子，以确保结果的可复现性。
checkpoint = utility.checkpoint(args)#

if checkpoint.ok:
    loader = data.Data(args)# 创建数据加载器实例，用于加载训练和测试数据。
    model = model.Model(args, checkpoint)# 创建模型实例，并将其加载到指定的设备上进行计算。
    loss = loss.Loss(args, checkpoint) if not args.test_only else None# 创建损失函数实例，如果不是仅测试模式，则创建损失函数对象，否则设置为None。
    t = Trainer(args, loader, model, loss, checkpoint)# 创建训练器实例，负责管理训练和测试过程，包括数据加载、模型训练、模型评估等。
    while not t.terminate():# 在训练器的terminate方法返回False之前，持续进行训练和测试循环。
        t.train()# 执行一次训练过程，包括前向传播、计算损失、反向传播和参数更新等步骤。
        t.test()# 执行一次测试过程，评估模型在测试数据上的性能，并记录相关指标。

    checkpoint.done()

