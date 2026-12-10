import os
import math
from decimal import Decimal

import utility

import torch
from torch.autograd import Variable
from tqdm import tqdm
#
class Trainer():
    def __init__(self, args, loader, my_model, my_loss, ckp):
        self.args = args
        self.scale = args.scale

        self.ckp = ckp# 创建检查点对象，用于管理训练过程中的模型保存、日志记录等功能。
        self.loader_train = loader.loader_train# 创建训练和测试数据加载器实例，用于加载训练和测试数据。
        self.loader_test = loader.loader_test# 创建训练和测试数据加载器实例，用于加载训练和测试数据。
        self.model = my_model# 创建模型实例，并将其加载到指定的设备上进行计算。
        self.loss = my_loss# 创建损失函数实例，如果不是仅测试模式，则创建损失函数对象，否则设置为None。
        # 创建优化器和学习率调度器实例，用于管理模型的参数更新和学习率调整。
        self.optimizer = utility.make_optimizer(args, self.model)
        self.scheduler = utility.make_scheduler(args, self.optimizer)
        # 如果指定了预训练模型或恢复训练的轮数，则加载相应的模型权重和优化器状态，以继续训练或进行测试。
        if self.args.load != '.':
            # 加载模型权重
            self.optimizer.load_state_dict(
                torch.load(os.path.join(ckp.dir, 'optimizer.pt'))
            )
            # 将学习率调度器的状态调整到当前训练轮数，以确保学习率的正确更新。
            for _ in range(len(ckp.log)): self.scheduler.step()

        self.error_last = 1e8
    # 训练过程，包括前向传播、计算损失、反向传播和参数更新等步骤。
    def train(self):
        self.scheduler.step()
        self.loss.step()
        epoch = self.scheduler.last_epoch + 1# 获取当前训练轮数，并记录当前学习率到日志中，以便后续分析和可视化。
        lr = self.scheduler.get_lr()[0]# 将当前学习率记录到日志中，以便后续分析和可视化。

        self.ckp.write_log(
            '[Epoch {}]\tLearning rate: {:.2e}'.format(epoch, Decimal(lr))# 记录当前训练轮数和学习率到日志中，以便后续分析和可视化。
        )
        self.loss.start_log()# 开始记录损失日志，以便后续分析和可视化。
        self.model.train()

        timer_data, timer_model = utility.timer(), utility.timer()# 创建两个计时器对象，分别用于记录数据加载时间和模型计算时间，以便后续分析和优化。
        # 在训练过程中，遍历训练数据加载器，执行前向传播、计算损失、反向传播和参数更新等步骤，并记录相关指标和时间信息，以便后续分析和优化。
        for batch, (lr, hr, _, idx_scale) in enumerate(self.loader_train):
            #lr,hr
            lr, hr = self.prepare([lr, hr])
            timer_data.hold()
            timer_model.tic()
            # zero_grad()方法用于将优化器中的梯度清零，以准备进行新的反向传播计算。
            self.optimizer.zero_grad()
            # sr
            sr = self.model(lr, idx_scale)
            # 计算loss
            loss = self.loss(sr, hr)
            # 如果当前批次的损失值小于上一个批次损失值的指定倍数，则执行反向传播和参数更新步骤；否则，跳过当前批次的训练，以避免异常数据对模型训练造成不利影响。
            if loss.item() < self.args.skip_threshold * self.error_last:
                loss.backward()
                self.optimizer.step()
            else:
                print('Skip this batch {}! (Loss: {})'.format(
                    batch + 1, loss.item()
                ))

            timer_model.hold()
            #记录当前批次的损失值，并在指定的打印频率下输出相关指标和时间信息，以便后续分析和优化。
            if (batch + 1) % self.args.print_every == 0:
                self.ckp.write_log('[{}/{}]\t{}\t{:.1f}+{:.1f}s'.format(
                    (batch + 1) * self.args.batch_size,
                    len(self.loader_train.dataset),
                    self.loss.display_loss(batch),
                    timer_model.release(),
                    timer_data.release()))
            timer_data.tic()

        self.loss.end_log(len(self.loader_train))
        #上一个批次的损失值更新为当前批次的损失值，以便在下一轮训练中进行比较和判断是否跳过异常数据。
        self.error_last = self.loss.log[-1, -1]

    def test(self):
        epoch = self.scheduler.last_epoch + 1
        self.ckp.write_log('\nEvaluation:')
        self.ckp.add_log(torch.zeros(1, len(self.scale)))
        self.model.eval()
        
        timer_test = utility.timer()
        # torch.no_grad()上下文管理器用于在测试过程中禁用梯度计算，以节省内存和计算资源，并提高测试效率。
        with torch.no_grad():
            for idx_scale, scale in enumerate(self.scale):#
                eval_acc = 0  #eval_acc变量用于累积测试过程中计算的评估指标（例如PSNR），以便在测试结束后计算平均评估指标并记录到日志中。
                self.loader_test.dataset.set_scale(idx_scale) #设置测试数据集的缩放比例。
                tqdm_test = tqdm(self.loader_test, ncols=80) # 创建一个tqdm进度条对象.
                for idx_img, (lr, hr, filename, _) in enumerate(tqdm_test):# 遍历测试数据加载器，获取低分辨率图像、高清图像、文件名和其他相关信息，并执行模型推理和评估指标计算等步骤。
                    filename = filename[0]
                    no_eval = (hr.nelement() == 1)
                    if not no_eval:
                        lr, hr = self.prepare([lr, hr])
                    else:
                        lr = self.prepare([lr])[0]

                    sr = self.model(lr, idx_scale)
                    sr = utility.quantize(sr, self.args.rgb_range)
                    
                    save_list = [sr]
                    if not no_eval:
                        eval_acc += utility.calc_psnr(
                            sr, hr, scale, self.args.rgb_range,
                            benchmark=self.loader_test.dataset.benchmark
                        )
                        save_list.extend([lr, hr])

                    if self.args.save_results:
                        #self.ckp.save_results(filename, save_list, scale)
                        self.ckp.save_results_nopostfix(filename, save_list, scale)
                #len是测试数据集中的图像数量，eval_acc是累积的评估指标值，通过除以图像数量计算平均评估指标，并记录到日志中，以便后续分析和可视化。
                self.ckp.log[-1, idx_scale] = eval_acc / len(self.loader_test)
                #best变量用于记录当前测试轮数的评估指标值，并与之前的最佳评估指标值进行比较，以判断是否更新最佳模型，并在日志中记录当前评估指标值、最佳评估指标值和对应的训练轮数等信息，以便后续分析和可视化。
                best = self.ckp.log.max(0)
                self.ckp.write_log(
                    '[{} x{}]\tPSNR: {:.3f} (Best: {:.3f} @epoch {})'.format(
                        self.args.data_test,
                        scale,
                        self.ckp.log[-1, idx_scale],
                        best[0][idx_scale],
                        best[1][idx_scale] + 1
                    )
                )

        self.ckp.write_log(
            'Total time: {:.2f}s, ave time: {:.2f}s\n'.format(timer_test.toc(), timer_test.toc()/len(self.loader_test)), refresh=True
        )
        if not self.args.test_only:
            self.ckp.save(self, epoch, is_best=(best[1][0] + 1 == epoch))
    #
    def prepare(self, l, volatile=False):
        device = torch.device('cpu' if self.args.cpu else 'cuda')
        def _prepare(tensor):
            if self.args.precision == 'half': tensor = tensor.half()
            return tensor.to(device)
           
        return [_prepare(_l) for _l in l]
    # 训练器的terminate方法用于判断是否终止训练过程。如果设置了仅测试模式，则执行测试过程并返回True，表示训练结束；否则，获取当前训练轮数，并判断是否达到预设的最大训练轮数，如果达到则返回True，表示训练结束；否则返回False，继续进行下一轮训练。
    def terminate(self):
        if self.args.test_only:
            self.test()
            return True
        else:
            epoch = self.scheduler.last_epoch + 1
            return epoch >= self.args.epochs

