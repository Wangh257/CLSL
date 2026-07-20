# cal MAE error
import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image
from scipy.io import loadmat
from skimage.io import imread
from tqdm import tqdm

def get_test_nums(test_dir):
    """
    获取测试集中的测试数量
    """
    test_nums = []
    for sub_dir in os.listdir(test_dir):
        if os.path.isdir(os.path.join(test_dir, sub_dir)) and not sub_dir.startswith('.'):
            test_nums.append(sub_dir)
    return test_nums


def load_mask(mask_path, im_h, im_w):
    """
    加载或生成mask数据
    """
    if len(mask_path) == 0:
        mask = np.ones((im_h, im_w))
    elif mask_path.endswith('.bmp'):
        mask = imread(mask_path)
        if (mask > 1).any():
            mask = mask / 255
        mask = mask.astype(np.uint8)
    else:
        raise ValueError("Unsupported mask file format")
    return mask


def cal_phase_error(pred_phase_path, GT_phase_path, mask_path=None):
    """
    计算两个相位图之间的平均绝对误差。

    参数：
    - pred_phase_path: 预测相位mat文件的路径
    - GT_phase_path: 真实相位mat文件的路径

    返回：
    - MAE: 平均绝对误差
    """
    # 读取预测相位和真实相位
    pred_phase = loadmat(pred_phase_path)['phase']
    GT_phase = loadmat(GT_phase_path)['phase']
    if mask_path is not None:
        mask = load_mask(mask_path, GT_phase.shape[0], GT_phase.shape[1])
        pred_phase = pred_phase * mask
        GT_phase = GT_phase * mask
    # 计算平均绝对误差
    MAE = np.mean(np.abs(pred_phase - GT_phase))
    return MAE

def cal_fenzi_fenmu_error(pred_fenzi_path, GT_fenzi_path, pred_fenmu_path, GT_fenmu_path, mask_path=None):
    """
    计算两个分子和分母相位图之间的平均绝对误差。

    参数：
    - pred_fenzi_path: 预测分子相位mat文件的路径
    - GT_fenzi_path: 真实分子相位mat文件的路径
    - pred_fenmu_path: 预测分母相位mat文件的路径
    - GT_fenmu_path: 真实分母相位mat文件的路径

    返回：
    - MAE: 平均绝对误差
    """
    # 读取预测相位和真实相位
    pred_fenzi = loadmat(pred_fenzi_path)['numerator']
    GT_fenzi = loadmat(GT_fenzi_path)['numerator']
    pred_fenmu = loadmat(pred_fenmu_path)['denominator']
    GT_fenmu = loadmat(GT_fenmu_path)['denominator']
    if mask_path is not None:
        mask = load_mask(mask_path, GT_fenzi.shape[0], GT_fenzi.shape[1])
        pred_fenzi = pred_fenzi * mask
        GT_fenzi = GT_fenzi * mask
        pred_fenmu = pred_fenmu * mask
        GT_fenmu = GT_fenmu * mask
    # 计算平均绝对误差
    MAE_fenzi = np.mean(np.abs(pred_fenzi - GT_fenzi))
    MAE_fenmu = np.mean(np.abs(pred_fenmu - GT_fenmu))
    return MAE_fenzi, MAE_fenmu

def cal_wrap_phase_error(pred_wrap_phase_path, GT_wrap_phase_path, mask_path=None):
    """
    计算两个包裹相位图之间的平均绝对误差。

    参数：
    - pred_wrap_phase_path: 预测包裹相位mat文件的路径
    - GT_wrap_phase_path: 真实包裹相位mat文件的路径

    返回：
    - MAE: 平均绝对误差
    """
    # 读取预测相位和真实相位
    pred_wrap_phase = loadmat(pred_wrap_phase_path)['wrap_phase']
    GT_wrap_phase = loadmat(GT_wrap_phase_path)['wrap_phase']
    if mask_path is not None:
        mask = load_mask(mask_path, GT_wrap_phase.shape[0], GT_wrap_phase.shape[1])
        pred_wrap_phase = pred_wrap_phase * mask
        GT_wrap_phase = GT_wrap_phase * mask
    # 计算平均绝对误差
    MAE = np.mean(np.abs(pred_wrap_phase - GT_wrap_phase))
    return MAE

# 计算两个文件夹的平均MAE值
def cal_folder_error(pred_folder, GT_folder, test_dir=None):
    """
    计算两个文件夹中所有相位图的平均绝对误差。

    参数：
    - pred_folder: 预测相位mat文件所在文件夹的路径
    - GT_folder: 真实相位mat文件所在文件夹的路径

    返回：
    - MAE: 平均绝对误差 
    """
    # 获取文件夹中的所有文件 
    # get id of obj in pred_folder
    MAE_fenzis = []
    MAE_fenmus = []
    MAE_wrap_phases = []
    MAE_unwrap_phases = []

    test_nums = get_test_nums(test_dir)
    for test_num in tqdm(test_nums):
        GT_dir = os.path.join(GT_folder, test_num)
        pred_dir = os.path.join(pred_folder, test_num)
        mask_dir = GT_dir
        fenzi_GT_path = os.path.join(GT_dir, 'fenzi_mat', '4.mat')
        fenmu_GT_path = os.path.join(GT_dir, 'fenmu_mat', '4.mat')
        wrap_phase_GT_path = os.path.join(GT_dir, 'phase_mat', '4.mat')
        unwrap_phase_GT_path = os.path.join(GT_dir, 'unwrap_phase_mat', 'unwrapped_phase.mat')

        fenzi_pred_path = os.path.join(pred_dir, 'fenzi_mat', '4.mat')
        fenmu_pred_path = os.path.join(pred_dir, 'fenmu_mat', '4.mat')
        wrap_phase_pred_path = os.path.join(pred_dir, 'phase_mat', '4.mat')
        unwrap_phase_pred_path = os.path.join(pred_dir, 'unwrap_phase_mat', 'unwrapped_phase.mat')
        mask_path = os.path.join(mask_dir, 'mask', 'mask.bmp')
        # 计算相位误差
        MAE_fenzi, MAE_fenmu = cal_fenzi_fenmu_error(fenzi_pred_path, fenzi_GT_path, fenmu_pred_path, fenmu_GT_path, mask_path)
        MAE_wrap_phase = cal_wrap_phase_error(wrap_phase_pred_path, wrap_phase_GT_path, mask_path)
        MAE_unwrap_phase = cal_phase_error(unwrap_phase_pred_path, unwrap_phase_GT_path, mask_path)
        # 将MAE添加到列表中
        MAE_fenzis.append(MAE_fenzi)
        MAE_fenmus.append(MAE_fenmu)
        MAE_wrap_phases.append(MAE_wrap_phase)
        MAE_unwrap_phases.append(MAE_unwrap_phase)
    # 计算平均MAE   
    MAE_fenzi = np.mean(MAE_fenzis)
    MAE_fenzi_std = np.std(MAE_fenzis)
    MAE_fenmu = np.mean(MAE_fenmus)
    MAE_fenmu_std = np.std(MAE_fenmus)
    MAE_wrap_phase = np.mean(MAE_wrap_phases)
    MAE_wrap_phase_std = np.std(MAE_wrap_phases)
    MAE_unwrap_phase = np.mean(MAE_unwrap_phases)
    MAE_unwrap_phase_std = np.std(MAE_unwrap_phases)

    print(f'MAE_fenzi: {round(MAE_fenzi,5)}±({round(MAE_fenzi_std,5)})')
    print(f'MAE_fenmu: {round(MAE_fenmu,5)}±({round(MAE_fenmu_std,5)})')
    print(f'MAE_wrap_phase: {round(MAE_wrap_phase,5)}±({round(MAE_wrap_phase_std,5)})')
    print(f'MAE_unwrap_phase: {round(MAE_unwrap_phase,5)}±({round(MAE_unwrap_phase_std,5)})')

    # 保存结果到txt文件
    save_txt_path = os.path.join(pred_folder, 'results.txt')
    with open(save_txt_path, 'w') as f:
        f.write(f'MAE_fenzi: {round(MAE_fenzi,5)}   ±   {round(MAE_fenzi_std,5)}\n')
        f.write(f'MAE_fenmu: {round(MAE_fenmu,5)}   ±   {round(MAE_fenmu_std,5)}\n')
        f.write(f'MAE_wrap_phase: {round(MAE_wrap_phase,5)}   ±   {round(MAE_wrap_phase_std,5)}\n')
        f.write(f'MAE_unwrap_phase: {round(MAE_unwrap_phase,5)}   ±   {round(MAE_unwrap_phase_std,5)}\n')
    return [MAE_fenzi, MAE_fenmu, MAE_wrap_phase, MAE_unwrap_phase]


# pred_dir = '/Volumes/Wanghao_SSD/wanghao/dataset/struct_light/Metal_dataset/img_phase_num_den/multi_step/deep/YM_data/UNet_attention/bs8_lr0.001_1000/each_img'
pred_dir ='/Volumes/Wanghao_SSD/strcture_result/img_result/YFFC/result'
pred_dir ='/Volumes/Wanghao_SSD/wanghao/dataset/struct_light/Metal_dataset/img_phase_num_den/multi_step/steps_4/metal'
pred_dir ='/Volumes/Wanghao_SSD/strcture_result/img_phase_num_den/multi_step/steps_6/steps_6_origin1'
pred_dir ='/Volumes/Wanghao_SSD/strcture_result/img_phase_num_den/multi_step/deep/metal/fenzi_fenmu_generation/UNet_14/Distillation/add_plat_qiu/UNet_14/bs6_lr0.001_600/each_img'
pred_dir ='/Volumes/4T_HDD/wanghao/对比学习实验结果/save_dir/metal_1000/1/100/each_img'



pred_dir ='/home/wangh20/projects/trans/Encoder_Decoder/tools/save_dir_v1/metal_1000/1/unet/600/lr0.001_400'
# pred_dir ='/home/wangh20/projects/trans/Encoder_Decoder/tools/save_dir_v1/metal_1000/0/unet/all/lr0.001_1000'
# pred_dir ='/home/wangh20/projects/trans/Encoder_Decoder/tools/save_dir_v1/cera_800/0/unet/all/lr0.001_400'
pred_dir = os.path.join(pred_dir, 'each_img')

# GT_dir = '/Volumes/Wanghao_SSD/wanghao/dataset/struct_light/Metal_dataset/img_phase_num_den/multi_step/steps_12/metal'
# GT_dir = '/Volumes/Wanghao_SSD/wanghao/dataset/struct_light/Metal_dataset/img_phase_num_den/metal_1000_cera_800/multi_step/metal_1000/steps_12'
# GT_dir = '/Volumes/4T_HDD/wanghao/dataset/structure/陶瓷_800/cera_results'

GT_dir = '/home/wangh20/data/structure/metal_dataset/metal_1000_cera_800/metal_1000/metal_test_results'
# GT_dir = '/home/wangh20/data/structure/metal_dataset/metal_1000_cera_800/cera_800/cera_test_results'
# test_dir = '/Volumes/Wanghao_SSD/wanghao/dataset/struct_light/Metal_dataset/img_phase_num_den/multi_step/deep/metal/UNet/bs8_lr0.001_1000/each_img'
# test_dir = '/home/wangh20/projects/trans/Encoder_Decoder/tools/save_dir_v1/metal_1000/0/res101/100/lr0.001_400/each_img'
test_dir = '/home/wangh20/projects/trans/Encoder_Decoder/tools/save_dir_v1/metal_1000/1/unet/all/lr0.001_400/each_img'


cal_folder_error(pred_dir, GT_dir, test_dir)



