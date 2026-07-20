from __future__ import print_function

import os
import sys
import time
import torch
import torch.backends.cudnn as cudnn
import argparse
import socket
import torch.nn as nn
from tqdm import tqdm
from scipy.io import savemat
import matplotlib.pyplot as plt

import logging
import numpy as np

from PIL import Image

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

# 离线运行

# dir_img = Path('/home/wangh20/data/structure/YM_use_dataset/right/images')
# dir_mask = Path('/home/wangh20/data/structure/YM_use_dataset/right/GT')

def normalize_img(img):
    """
    归一化图像数组，使所有值位于[0, 1]范围。
    
    参数:
    img -- 输入的图像数组 (numpy array)。
    
    返回:
    归一化的图像数组。
    """
    min_val = np.min(img)
    max_val = np.max(img)
    if max_val - min_val == 0:
        return img
    img_norm = (img - min_val) / (max_val - min_val)
    return img_norm


def get_test_loader(args):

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

    # 金属
    dir_metal_1000 = '/home/wangh20/data/structure/metal_dataset/metal_1000_cera_800/metal_1000/images_GT'
    dir_mask_metal = '/home/wangh20/data/structure/metal_dataset/metal_1000_cera_800/metal_1000/'
    dir_cera_800 = '/home/wangh20/data/structure/metal_dataset/metal_1000_cera_800/cera_800/images_GT'
    dir_mask_cera = '/home/wangh20/data/structure/metal_dataset/metal_1000_cera_800/cera_800/'
    # try:
    #     train_dataset = BasicDataset(args.dir_img, args.dir_mask)
        # dataset_plat = BasicDataset(dir_img_plat, dir_mask_plat)
        # dataset_qiu1 = BasicDataset(dir_img_qiu1, dir_mask_qiu1)
        # dataset_qiu2 = BasicDataset(dir_img_qiu2, dir_mask_qiu2)
        # dataset = torch.utils.data.ConcatDataset([dataset, dataset_plat, dataset_qiu1, dataset_qiu2])
    
    # 使用img_use_path 决定训练的样本号，不使用则是默认用全部数据
    cara_train_path = '/home/wangh20/projects/trans/tools/split_dataset/cara/all/train.npy'
    cara_test_path = '/home/wangh20/projects/trans/tools/split_dataset/cara/all/test.npy'

    metal_train_path = '/home/wangh20/projects/trans/tools/split_dataset/metal/400/train.npy'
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
    # metal_dataset_1000_train = BasicDataset(dir_metal_1000, dir_mask_metal, img_use_path=metal_train_path)
    metal_dataset_1000_test = BasicDataset(dir_metal_1000, dir_mask_metal, img_use_path=metal_test_path)

    # ===================cara 800=====================
    # cera_dataset_800_train = BasicDataset(dir_cera_800, dir_mask_cera, img_use_path=cara_train_path)
    # cara_dataset_800_train = BasicDataset(dir_cera_800, dir_mask_cera, img_use_path=cara_train_path)
    cara_dataset_800_test = BasicDataset(dir_cera_800, dir_mask_cera, img_use_path=cara_test_path)

    # train_dataset = BasicDataset(args.dir_img, args.dir_mask)
    # train_dataset = torch.utils.data.ConcatDataset([metal_dataset_1700, metal_dataset_1000, cera_dataset_800_train])
    # train_dataset = metal_1700_train
    # test_dataset = metal_1700_test
    # test_dataset = cara_dataset_800_test
    test_dataset = metal_dataset_1000_test
    # test_dataset = dataset_plat
    # test_dataset = dataset_qiu1
    # test_dataset = dataset_qiu2
    # test_dataset = dataset_jieti

    logging.info(f'Number of validation images: {len(test_dataset)}')
    # train loader

    test_loader = torch.utils.data.DataLoader(
    test_dataset, batch_size=1, shuffle=False)

    # num of samples
    n_data = len(test_dataset)
    print('number of samples: {}'.format(n_data))

    return test_loader


def set_model(args):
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
    # elif args.model.startswith('resnet'):
    #     model = MyResNetsLight_Encoder_Decoder(args.model)
        # model = nn.DataParallel(model)
    elif args.model.startswith('unet'):
        model = UNet(4, 8)
        model = nn.DataParallel(model)
    else:
        raise ValueError('model not supported yet {}'.format(args.model))

    # ===================load checkpoints=====================
    # test 一定要加载模型
    checkpoint = torch.load(args.model_checkpoint)
    model.load_state_dict(checkpoint['model'])
    print("Successfully loaded model from pretrained model.")
    if torch.cuda.is_available():
        model = model.cuda()
        cudnn.benchmark = True
    return model


def test(test_loader, model, criterion_MSE, criterion_MAE, opt):

    save_dir = opt.save_dir
    # save img dir
    save_gt_dir = os.path.join(save_dir, 'GT')
    save_error_dir = os.path.join(save_dir, 'error')
    save_pred_dir = os.path.join(save_dir, 'pred')
    save_fenzi_GT_dir = os.path.join(save_gt_dir, 'fenzi')
    save_fenzi_pred_dir = os.path.join(save_pred_dir, 'fenzi')
    save_fenzi_error_dir = os.path.join(save_error_dir, 'fenzi')
    save_fenmu_GT_dir = os.path.join(save_gt_dir, 'fenmu')
    save_fenmu_pred_dir = os.path.join(save_pred_dir, 'fenmu')
    save_fenmu_error_dir = os.path.join(save_error_dir, 'fenmu')
    os.makedirs(save_gt_dir, exist_ok=True)
    os.makedirs(save_error_dir, exist_ok=True)
    os.makedirs(save_pred_dir, exist_ok=True)
    os.makedirs(save_fenzi_GT_dir, exist_ok=True)
    os.makedirs(save_fenzi_pred_dir, exist_ok=True)
    os.makedirs(save_fenzi_error_dir, exist_ok=True)
    os.makedirs(save_fenmu_GT_dir, exist_ok=True)
    os.makedirs(save_fenmu_pred_dir, exist_ok=True)
    os.makedirs(save_fenmu_error_dir, exist_ok=True)

    # save mat dir 
    save_fenzi_mat_dir = os.path.join(save_dir, 'fenzi_mat')
    save_fenmu_mat_dir = os.path.join(save_dir, 'fenmu_mat')
    os.makedirs(save_fenzi_mat_dir, exist_ok=True)
    os.makedirs(save_fenmu_mat_dir, exist_ok=True)

    criterion_MAE = torch.nn.L1Loss()
    criterion_MSE = torch.nn.MSELoss()

    model.eval()
    loss_scatter = []
    epoch_loss = 0
    epoch_loss_L1 = 0
    epoch_loss_L2 = 0

    for index, images in tqdm(enumerate(test_loader), desc="A Processing Bar Test: "):
        images_fringe = images['image']
        images_mask = images['mask']
        name = images['name'][0]
        # import pdb; pdb.set_trace()
        images_fringe = images_fringe.float()
        images_mask = images_mask.float()
        if torch.cuda.is_available():
            images_fringe = images_fringe.cuda()
            images_mask = images_mask.cuda()
        
        # ===================inference=====================        
        masks_pred = model(images_fringe)
        l2_loss = torch.sqrt(criterion_MSE(masks_pred, images_mask))
        l1_loss = criterion_MAE(masks_pred, images_mask)
        loss = l2_loss + l1_loss

        # logging.info(f'Validation score L1+L2: {round(loss.item(), 4)} = {round(l1_loss.item(), 4)} + {round(l2_loss.item(), 4)}')
        epoch_loss += loss.item()
        epoch_loss_L1 += l1_loss.item()
        epoch_loss_L2 += l2_loss.item()
        loss_scatter.append(l1_loss.item())
    
        error_map = np.abs((masks_pred - images_mask).cpu().detach().numpy())
        error_map = error_map.squeeze()
        mask_pred_tensor = masks_pred.squeeze().cpu().detach().numpy()
        mask_true_test = images_mask.squeeze().cpu().detach().numpy()

        # new_each_img
        # import pdb; pdb.set_trace()
        save_name_dir = os.path.join(save_dir, 'each_img', name)
        os.makedirs(save_name_dir, exist_ok=True)
        save_name_dir_fenzi_mat = os.path.join(save_name_dir, 'fenzi_mat')
        save_name_dir_fenmu_mat = os.path.join(save_name_dir, 'fenmu_mat')
        save_name_dir_phase_mat = os.path.join(save_name_dir, 'phase_mat')
        os.makedirs(save_name_dir_fenzi_mat, exist_ok=True)
        os.makedirs(save_name_dir_fenmu_mat, exist_ok=True)
        os.makedirs(save_name_dir_phase_mat, exist_ok=True)

        name = str(name)
        for i in range(4):
            pred_fenzi_i = mask_pred_tensor[2 * i]
            pred_fenmu_i = mask_pred_tensor[2 * i + 1]
            pred_phase_i = -np.arctan2(pred_fenzi_i, pred_fenmu_i)
            error_fenzi_i = error_map[2 * i]
            error_fenmu_i = error_map[2 * i + 1]
            GT_fenzi_i = mask_true_test[2 * i]
            GT_fenmu_i = mask_true_test[2 * i + 1]
            pred_fenzi_mat = {'numerator': pred_fenzi_i}
            pred_fenmu_mat = {'denominator': pred_fenmu_i}
            pred_phase_mat = {'wrap_phase': pred_phase_i}

            # 归一化
            pred_fenzi_i = normalize_img(pred_fenzi_i)
            pred_fenmu_i = normalize_img(pred_fenmu_i)
            error_fenzi_i = normalize_img(error_fenzi_i)
            error_fenmu_i = normalize_img(error_fenmu_i)
            GT_fenzi_i = normalize_img(GT_fenzi_i)
            GT_fenmu_i = normalize_img(GT_fenmu_i)
            # save img
            # index = str(index)
            Image.fromarray((GT_fenzi_i * 255).astype('uint8')).save(os.path.join(save_fenzi_GT_dir, name + f'_{i}_GT.bmp'))
            Image.fromarray((GT_fenmu_i * 255).astype('uint8')).save(os.path.join(save_fenmu_GT_dir, name + f'_{i}_GT.bmp'))
            Image.fromarray((pred_fenzi_i * 255).astype('uint8')).save(os.path.join(save_fenzi_pred_dir, name + f'_{i}_pred.bmp'))
            Image.fromarray((pred_fenmu_i * 255).astype('uint8')).save(os.path.join(save_fenmu_pred_dir, name + f'_{i}_pred.bmp'))
            Image.fromarray((error_fenzi_i * 255).astype('uint8')).save(os.path.join(save_fenzi_error_dir, name + f'_{i}_error.bmp'))
            Image.fromarray((error_fenmu_i * 255).astype('uint8')).save(os.path.join(save_fenmu_error_dir, name + f'_{i}_error.bmp'))
            # save mat
            savemat(os.path.join(save_name_dir_fenzi_mat, f'{i+1}.mat'), pred_fenzi_mat)
            savemat(os.path.join(save_name_dir_fenmu_mat, f'{i+1}.mat'), pred_fenmu_mat)
            savemat(os.path.join(save_name_dir_phase_mat, f'{i+1}.mat'), pred_phase_mat)

    logging.info(f'Test score: {round(epoch_loss / len(test_loader), 4)}')
    logging.info(f'Test L1: {round(epoch_loss_L1 / len(test_loader), 4)}')
    logging.info(f'Test L2: {round(epoch_loss_L2 / len(test_loader), 4)}')
    num_blow = len([i for i in loss_scatter if i <= 0.02])
    max_index = np.argmax(loss_scatter)
    plt.figure()
    plt.scatter(range(len(loss_scatter)), loss_scatter, s=1)
    plt.title(f'Loss scatter max index{max_index} num blow {num_blow}')
    plt.savefig(os.path.join(save_dir, f'loss_scatter.png'))


def get_args():
    parser = argparse.ArgumentParser(description='Test Encoder-Decoder')
    parser.add_argument('--model', type=str, default='resnet50v2', choices=['alexnet',
                                                                         'resnet50v1', 'resnet101v1', 'resnet18v1',
                                                                         'resnet50v2', 'resnet101v2', 'resnet18v2',
                                                                         'resnet50v3', 'resnet101v3', 'resnet18v3', 'unet', 'unet_encoder', 'resnet18', 'resnet34','resnet50','resnet101', 'transf', 'transfv1'])
    parser.add_argument('--dir_img', type=str, required=True)
    parser.add_argument('--dir_mask', type=str, required=True)
    parser.add_argument('--model_checkpoint', type=str, required=True)
    parser.add_argument('--save_dir', type=str, default='./')
    return parser.parse_args()

if __name__ == '__main__':
    args = get_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    test_loader = get_test_loader(args)

    model = set_model(args)

    criterion_MSE = torch.nn.MSELoss()
    criterion_MAE = torch.nn.L1Loss()

    try:
        test(
        test_loader=test_loader,
        model=model,
        criterion_MSE=criterion_MSE,
        criterion_MAE=criterion_MAE,
        opt=args
    )
    except torch.cuda.OutOfMemoryError:
        logging.error('Detected OutOfMemoryError! '
                      'Enabling checkpointing to reduce memory usage, but this slows down training. '
                      'Consider enabling AMP (--amp) for fast and memory efficient training')
        torch.cuda.empty_cache()