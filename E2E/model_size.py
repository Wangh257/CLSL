"""
Train CMC with AlexNet
"""
from __future__ import print_function

import os
import sys
import time
import torch
import torch.backends.cudnn as cudnn
import argparse
import socket
import torch.nn as nn

import wandb
import logging

# import tensorboard_logger as tb_logger

from torchvision import transforms, datasets
from torch.utils.data import DataLoader, random_split
# from dataset import RGB2Lab, RGB2YCbCr
from util import adjust_learning_rate, AverageMeter

from models.alexnet import MyAlexNetCMC
from models.resnet import MyResNetsCMC, MyResNetsLight_Singel_Encoder, MyResNetsLight_Encoder_Decoder 
from models.unet import UNet
from models.res_net_18_50_101 import Resnet_Unet_18_50_101
from models.transfomer_end2end import MyTransformerUNet_End2End
from models.transfomer_v1 import SegFormerUNet
from NCE.NCEAverage import NCEAverage, Feature_Dict, Feature_Dict_Singel_Encoder
from NCE.NCECriterion import NCECriterion
from NCE.NCECriterion import NCESoftmaxLoss

from dataset import BasicDataset

try:
    from apex import amp, optimizers
except ImportError:
    pass

import warnings 
warnings.filterwarnings('ignore')

# 离线运行
os.environ['WANDB_MODE'] = 'dryrun'

"""
TODO: python 3.6 ModuleNotFoundError
"""


def parse_option():

    parser = argparse.ArgumentParser('argument for training')
    parser.add_argument('--print_freq', type=int, default=10, help='print frequency')

    parser.add_argument('--batch_size', type=int, default=128, help='batch_size')
    parser.add_argument('--num_workers', type=int, default=18, help='num of workers to use')
    parser.add_argument('--epochs', type=int, default=240, help='number of training epochs')

    parser.add_argument('--lr_decay_epochs', type=str, default='100,200,300', help='where to decay lr, can be a list')
    parser.add_argument('--lr_decay_rate', type=float, default=0.5, help='decay rate for learning rate')

    # optimization
    parser.add_argument('--learning_rate', type=float, default=0.03, help='learning rate')

    parser.add_argument('--train_mode', type=int, default=0, help='batch_size')
    # resume path
    # parser.add_argument('--resume', default='', type=str, metavar='PATH',
    #                     help='path to latest checkpoint (default: none)')
    # model definition
    parser.add_argument('--model', type=str, default='resnet50v2', choices=['alexnet',
                                                                         'resnet50v1', 'resnet101v1', 'resnet18v1',
                                                                         'resnet50v2', 'resnet101v2', 'resnet18v2',
                                                                         'resnet50v3', 'resnet101v3', 'resnet18v3', 'unet', 'unet_encoder', 'resnet18', 'resnet34','resnet50','resnet101', 'transf', 'transfv1'])
    # specify folder
    parser.add_argument('--data_folder', type=str, default='/home/lzy/data/ImageNet/imagenet', help='path to data')
    parser.add_argument("--cos", action="store_true", help="use cosine lr schedule")
    parser.add_argument('--save_model_path', type=str, required=True)
    parser.add_argument('--load_checkpoint', type=bool, default=False)
    parser.add_argument('--dir_img', type=str, required=True)
    parser.add_argument('--dir_mask', type=str, required=True)
    parser.add_argument('--global_step', type=int, default=0)
    parser.add_argument('--model_checkpoint', type=str, required=True)
    parser.add_argument('--model_encoder_checkpoint', type=str, required=True)

    opt = parser.parse_args()
    return opt

def get_train_loader(args):


    """get the train loader"""
    # data_folder = os.path.join(args.data_folder, 'train')


    # 标准件
    dir_img_plat = '/home/wangh20/data/structure/metal_dataset/qiu_plat_fenzi_fenmu/plat/images_GT'
    dir_mask_plat = '/home/wangh20/data/structure/metal_dataset/qiu_plat_fenzi_fenmu/plat'
    dir_img_qiu1 = '/home/wangh20/data/structure/metal_dataset/qiu_plat_fenzi_fenmu/qiu_1/images_GT'
    dir_mask_qiu1 = '/home/wangh20/data/structure/metal_dataset/qiu_plat_fenzi_fenmu/qiu_1'
    dir_img_qiu2 = '/home/wangh20/data/structure/metal_dataset/qiu_plat_fenzi_fenmu/qiu_2/images_GT'
    dir_mask_qiu2 = '/home/wangh20/data/structure/metal_dataset/qiu_plat_fenzi_fenmu/qiu_2'
    dir_img_jieti = '/home/wangh20/data/structure/metal_dataset/qiu_plat_fenzi_fenmu/jieti/images_GT'
    dir_mask_jieti = '/home/wangh20/data/structure/metal_dataset/qiu_plat_fenzi_fenmu/jieti'
    
    dataset_plat = BasicDataset(dir_img_plat, dir_mask_plat)
    dataset_qiu1 = BasicDataset(dir_img_qiu1, dir_mask_qiu1)
    dataset_qiu2 = BasicDataset(dir_img_qiu2, dir_mask_qiu2)
    dataset_jieti = BasicDataset(dir_img_jieti, dir_mask_jieti)

    dir_metal_1000 = '/home/wangh20/data/structure/metal_dataset/metal_1000_cera_800/metal_1000/images_GT'
    dir_mask_metal = '/home/wangh20/data/structure/metal_dataset/metal_1000_cera_800/metal_1000/'
    dir_cera_800 = '/home/wangh20/data/structure/metal_dataset/metal_1000_cera_800/cera_800/images_GT'
    dir_mask_cera = '/home/wangh20/data/structure/metal_dataset/metal_1000_cera_800/cera_800/'
    
    # 使用img_use_path 决定训练的样本号，不使用则是默认用全部数据
    cara_train_path = '/home/wangh20/projects/trans/tools/split_dataset/cara/all/train.npy'
    cara_test_path = '/home/wangh20/projects/trans/tools/split_dataset/cara/all/test.npy'

    metal_train_path = '/home/wangh20/projects/trans/tools/split_dataset/metal/100/train.npy'
    metal_test_path = '/home/wangh20/projects/trans/tools/split_dataset/metal/all/test.npy'

   # ===================metal 1700=====================
    metal_dataset_1700 = BasicDataset(args.dir_img, args.dir_mask)
    # split Dataset into 2 parts
    metal_n_train = int(len(metal_dataset_1700) * 0.9)
    metal_n_test = len(metal_dataset_1700) - metal_n_train
    
    # ===================metal 1700=====================
    metal_1700_train, metal_1700_test = random_split(metal_dataset_1700, [metal_n_train, metal_n_test], generator=torch.Generator().manual_seed(0)) 

    # ===================metal 1000=====================
    # metal_dataset_1000 = BasicDataset(dir_metal_1000, dir_mask_metal)
    metal_dataset_1000_train = BasicDataset(dir_metal_1000, dir_mask_metal, img_use_path=metal_train_path)
    metal_dataset_1000_test = BasicDataset(dir_metal_1000, dir_mask_metal, img_use_path=metal_test_path)

    # ===================cara 800=====================
    # cera_dataset_800_train = BasicDataset(dir_cera_800, dir_mask_cera, img_use_path=cara_train_path)
    cara_dataset_800_train = BasicDataset(dir_cera_800, dir_mask_cera, img_use_path=cara_train_path)
    cara_dataset_800_test = BasicDataset(dir_cera_800, dir_mask_cera, img_use_path=cara_test_path)

    # train_dataset = BasicDataset(args.dir_img, args.dir_mask)
    # train_dataset = torch.utils.data.ConcatDataset([metal_dataset_1700, metal_dataset_1000, cera_dataset_800_train])
    # train_dataset = torch.utils.data.ConcatDataset([metal_1700_train, dataset_plat, dataset_qiu1, dataset_qiu2, dataset_jieti])
    # train_dataset = torch.utils.data.ConcatDataset([metal_dataset_1000_train, dataset_plat, dataset_qiu1, dataset_qiu2, dataset_jieti])

    # train_dataset = cara_dataset_800_train
    # train_dataset = metal_1700_train
    # test_dataset = metal_1700_test
    train_dataset = metal_dataset_1000_train
    # test_dataset = cara_dataset_800_test
    test_dataset = metal_dataset_1000_test

    train_sampler = None

    logging.info(f'Number of training images: {len(train_dataset)}')
    logging.info(f'Number of validation images: {len(test_dataset)}')
    # train loader
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=(train_sampler is None),
        num_workers=args.num_workers, pin_memory=True, sampler=train_sampler, drop_last=True)

    test_loader = torch.utils.data.DataLoader(
    test_dataset, batch_size=2, shuffle=False)

    # num of samples
    n_data = len(train_dataset)
    print('number of samples: {}'.format(n_data))

    return train_loader, n_data, test_loader


def set_model(args, n_data):
    # set the model
    if args.model == 'alexnet':
        model = MyAlexNetCMC(args.feat_dim)
    elif args.model == 'transf':
        model = MyTransformerUNet_End2End()
        model = nn.DataParallel(model)
    elif args.model == 'transfv1':
        model = SegFormerUNet()
        model = nn.DataParallel(model)       
    elif args.model.startswith('resnet'):
        # model = MyResNetsLight_Encoder_Decoder(args.model)
        model = Resnet_Unet_18_50_101(args.model)
        model = nn.DataParallel(model)
    elif args.model.startswith('unet'):
        model = UNet(4, 8)
        model = nn.DataParallel(model)
    else:
        raise ValueError('model not supported yet {}'.format(args.model))

    # ===================load checkpoints=====================
    # 0表示重头训练，1表示加载预训练模型，2表示对比学习

    if args.train_mode == 1:
        # import pdb;pdb.set_trace()
        # 加载整个模型，模型存储在了tools文件夹下
        checkpoint = torch.load(args.model_checkpoint)
        model.load_state_dict(checkpoint['model'])
        print("Successfully loaded model from pretrained model.")

    elif args.train_mode == 2:
        if args.model.startswith('resnet'):
            # 仅加载encoder的参数
            checkpoint = torch.load(args.model_encoder_checkpoint)
            encoder_state_dict = {k: v for k, v in checkpoint['model'].items() if 'model.encoder' in k}
            # import pdb;pdb.set_trace()
            encoder_state_dict = {k.replace('module.model.encoder.', ''): v for k, v in encoder_state_dict.items()}
            # 加载到当前模型的encoder中
            model.module.model.encoder.load_state_dict(encoder_state_dict)
            print("Successfully loaded encoder from pretrained model.")
        else:
            checkpoint = torch.load(args.model_encoder_checkpoint)
            encoder_state_dict = {k: v for k, v in checkpoint['model'].items() if 'encoder' in k}
            encoder_state_dict = {k.replace('module.encoder.', ''): v for k, v in encoder_state_dict.items()}
            model.module.encoder.load_state_dict(encoder_state_dict)
            print("Successfully loaded encoder from pretrained model.")
    else:
        print("No pretrained model.")
    
    if torch.cuda.is_available():
        model = model.cuda()
        cudnn.benchmark = True
    return model


def set_optimizer(args, model):
    # set optimizer 
    # 对于模式1，整个预训练网络加载的话，要设置好较低的学习率。但仍然是encoder-decoder一起训练
    # 对于模式2来说，则要设置encoder的学习率非常低。
    if args.train_mode in [0, 1]:
        # import pdb;pdb.set_trace()
        optimizer = torch.optim.Adam(model.parameters(),
                                lr=args.learning_rate)
    else:
        if args.model.startswith('resnet'):
            optimizer = torch.optim.Adam([
                {'params': model.module.model.encoder.parameters(), 'lr': 1e-4},  # Encoder 使用较低的学习率
                {'params': model.module.model.decoder.parameters(), 'lr': args.learning_rate}    # Decoder 使用较高的学习率
                ])
        else:
            optimizer = torch.optim.Adam([
                {'params': model.module.encoder.parameters(), 'lr': 0.0001},  # Encoder 使用较低的学习率
                {'params': model.module.decoder.parameters(), 'lr': args.learning_rate}    # Decoder 使用较高的学习率
                ])
    return optimizer

def eval_epoch(epoch, test_loader, model, criterion_MSE, criterion_MAE, opt):
    """
    one epoch training
    """
    model.eval()
    losses_all = AverageMeter()
    losses_l1 = AverageMeter()
    losses_l2 = AverageMeter()

    for idx, images in enumerate(test_loader):

        images_fringe = images['image'] #4 
        images_mask = images['mask'] # 8
        bsz = images_fringe.size(0)
        images_fringe = images_fringe.float()
        images_mask = images_mask.float()
        if torch.cuda.is_available():
            images_fringe = images_fringe.cuda()
            images_mask = images_mask.cuda()
        # ===================forward=====================
        masks_pred = model(images_fringe)
        l2_loss = torch.sqrt(criterion_MSE(masks_pred, images_mask)).detach().cpu()
        l1_loss = criterion_MAE(masks_pred, images_mask).detach().cpu()
        loss = l2_loss + l1_loss
        # ===================meters=====================
        losses_all.update(loss.item(), bsz)
        losses_l1.update(l1_loss.item(), bsz)
        losses_l2.update(l2_loss.item(), bsz)
    model.train()
    return losses_all.avg, losses_l1.avg, losses_l2.avg

def train(epoch, train_loader, model, criterion_MSE, criterion_MAE, experiment, optimizer, opt):
    """
    one epoch training
    """
    model.train()
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    losses_l1 = AverageMeter()
    losses_l2 = AverageMeter()
    end = time.time()

    for idx, images in enumerate(train_loader):
        data_time.update(time.time() - end)

        images_fringe = images['image']
        images_mask = images['mask']

        bsz = images_fringe.size(0)
        images_fringe = images_fringe.float()
        images_mask = images_mask.float()

        if torch.cuda.is_available():
            images_fringe = images_fringe.cuda()
            images_mask = images_mask.cuda()
        # ===================forward=====================
        masks_pred = model(images_fringe)
        l2_loss = torch.sqrt(criterion_MSE(masks_pred, images_mask))
        l1_loss = criterion_MAE(masks_pred, images_mask)
        loss = l2_loss + l1_loss
        # ===================backward=====================
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        # ===================meters=====================
        losses.update(loss.item(), bsz)
        losses_l1.update(l1_loss.item(), bsz)
        losses_l2.update(l2_loss.item(), bsz)
        torch.cuda.synchronize()
        batch_time.update(time.time() - end)
        end = time.time()

        # print info
        if (idx + 1) % opt.print_freq == 0:
            print('Train: [{0}][{1}/{2}]\t'
                  'BT {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                  'loss {loss.val:.3f} ({loss.avg:.3f})\t'
                  'L1_loss {l1_loss.val:.3f} ({l1_loss.avg:.3f})\t'
                  'L2_loss {l2_loss.val:.3f} ({l2_loss.avg:.3f})\t'.format(
                   epoch, idx + 1, len(train_loader), batch_time=batch_time,
                   loss=losses, l1_loss=losses_l1, l2_loss=losses_l2))
            sys.stdout.flush()
        opt.global_step += 1
        experiment.log({
        'ALL loss': loss.item(),
        'MAE loss': l1_loss.item(),
        'MSE loss': l2_loss.item(),
        'step': opt.global_step,
        'epoch': epoch,
        'learning_rate': optimizer.param_groups[0]['lr']
        })
    # 记录一下训练的图片情况
    try:
        experiment.log({
            'images': wandb.Image(images_fringe[0].cpu()),
            'true': wandb.Image(true_masks[0][3].float().cpu()),
            'pred': wandb.Image(out[0][3].float().cpu()),
            'step': opt.global_step,
            'epoch': epoch,
        })
    except:
        pass


    # return l_loss_meter.avg, l_prob_meter.avg, ab_loss_meter.avg, ab_prob_meter.avg
    return losses.avg, losses_l1.avg, losses_l2.avg


def main():

    # parse the args
    args = parse_option()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    # set the loader
    train_loader, n_data, test_loader = get_train_loader(args)
    # set the model
    model = set_model(args, n_data)
    # set the optimizer
    optimizer = set_optimizer(args, model)

    # optionally resume from a checkpoint
    args.start_epoch = 1
    experiment = wandb.init(project='Contra_Light', resume='allow', anonymous='must')
    experiment.config.update(
    dict(epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate)
        )

    # routine
    criterion_MSE = torch.nn.MSELoss()
    criterion_MAE = torch.nn.L1Loss()
    best_loss = 10000 
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = args.epochs, eta_min=1e-06, last_epoch=-1)

    for epoch in range(args.start_epoch, args.epochs + 1):
        # adjust_learning_rate(epoch, args, optimizer)
        print("==> training...")
        time1 = time.time()
        loss, l1_loss, l2_loss = train(epoch, train_loader, model, criterion_MSE, criterion_MAE, experiment,
                                                 optimizer, args)
        time2 = time.time()
        print('epoch {}, total time {:.2f}, Loss {:.3f} = L1 {:.3f} + L2 {:.3f}'.format(epoch, time2 - time1, loss, l1_loss, l2_loss))
        # ===================eval=====================
        loss_val, l1_loss_val, l2_loss_val = eval_epoch(epoch, test_loader, model, criterion_MSE, criterion_MAE, args)
        logging.info(f'min_loss_current: {round(best_loss, 4)} | {round(l1_loss_val, 4)}')

        # 看是否保存模型。save model
        if l1_loss_val < best_loss:
            print('==> Saving...')
            best_loss = l1_loss_val
            save_checkpoint_path = args.save_model_path
            os.makedirs(save_checkpoint_path, exist_ok=True)
            state = {
                'opt': args,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch,
                }
            save_file = os.path.join(save_checkpoint_path, 'best_checkpoint.pth')
            torch.save(state, save_file)
            # help release GPU memory
            # del state
        # torch.cuda.empty_cache()
        scheduler.step()


def count_parameters(model):
    """统计模型参数量（单位：M）"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Total Params: {total_params / 1e6:.3f} M")
    print(f"Trainable Params: {trainable_params / 1e6:.3f} M")
    return total_params


def model_size_in_mb(model):
    """估算模型大小（MB）"""
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()

    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()

    size_all_mb = (param_size + buffer_size) / 1024 / 1024
    print(f"Model Size: {size_all_mb:.2f} MB")
    return size_all_mb


if __name__ == "__main__":
    # ====== 替换成你的模型 ======
    model = MyTransformerUNet_End2End()
        

    model = SegFormerUNet()

    # # model = MyResNetsLight_Encoder_Decoder(args.model)
    model = Resnet_Unet_18_50_101('resnet101')
    # model = UNet(4, 8)

    print("===== Model Complexity =====")
    count_parameters(model)
    model_size_in_mb(model)
