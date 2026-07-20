dir_img='/home/wangh20/data/structure/metal_dataset/Network_use_small_1_fenzi_fenmu/images_GT'
dir_mask='/home/wangh20/data/structure/metal_dataset/Network_use_small_1_fenzi_fenmu/'

# save_checkpoint_path='./checkpoints/metal_1700'
# model_checkpoint='/home/wangh20/projects/trans/Encoder_Decoder/tools/checkpoints/metal_1000/0/all/best_checkpoint.pth'
# model_checkpoint='/home/wangh20/projects/trans/Encoder_Decoder/tools/checkpoints/metal_1700/best_checkpoint.pth'
# model_checkpoint='/home/wangh20/projects/trans/Encoder_Decoder/tools/checkpoints_unet/metal_1700/lr0.001_400/best_checkpoint.pth'
# model_checkpoint='/home/wangh20/projects/trans/Encoder_Decoder/tools/checkpoints_unet/metal_1000/0/all/lr0.001_1000/best_checkpoint.pth'
# model_checkpoint='/home/wangh20/projects/trans/Encoder_Decoder/tools/checkpoints_unet/metal_1000/1/standard/lr0.0001_1000/best_checkpoint.pth'
# model_checkpoint='/home/wangh20/projects/trans/Encoder_Decoder/tools/checkpoints_unet/metal_1000/1/50/lr0.0001_200/best_checkpoint.pth'
# model_checkpoint='/home/wangh20/projects/trans/Encoder_Decoder/tools/checkpoints_unet/metal_1000/2/200/lr0.001_1000/best_checkpoint.pth'

# model_checkpoint='/home/wangh20/projects/trans/Encoder_Decoder/tools/checkpoints_unet/cara_800/0/150/lr0.001_200/best_checkpoint.pth'
# model_checkpoint='/home/wangh20/projects/trans/Encoder_Decoder/tools/checkpoints_unet/metal_1000/standard/lr0.0001_100/best_checkpoint.pth'
# model_checkpoint='/home/wangh20/projects/trans/Encoder_Decoder/tools/checkpoints_unet/metal_1700/standard/lr0.001_1000/best_checkpoint.pth'



# model_checkpoint='/home/wangh20/projects/trans/Encoder_Decoder/tools/checkpoints_v1/cera_800/0/res101/100/lr0.001_400/best_checkpoint.pth'
# model_checkpoint='/home/wangh20/projects/trans/Encoder_Decoder/tools/checkpoints_v1/metal_1000/0/res50/all/lr0.001_400/best_checkpoint.pth'
model_checkpoint='/home/wangh20/projects/trans/Encoder_Decoder/tools/checkpoints_v1/metal_1000/1/unet/all/lr0.001_400/best_checkpoint.pth'
# model_checkpoint='/home/wangh20/projects/trans/Encoder_Decoder/tools/checkpoints_v1/cera_800/1/unet/all/lr0.001_400/best_checkpoint.pth'

# save_dir='./save_dir/metal_1000/2/200/lr0.001_1000'
# save_dir='./save_dir/metal_1000/1/50_epoch200'
# save_dir='./save_dir/standard/standard/0/metal_1700/lr0.001_1000/metal_1000'
save_dir='./save_dir_v1/metal_1000/1/unet/all/lr0.001_400'
# save_dir='./save_dir_v1/cera_800/1/unet/all/lr0.001_400'
# ===================测试模式=====================

# model='resnet101'
model='unet'
# model='transfv1'
CUDA_VISIBLE_DEVICES=3 python ../test.py \
    --dir_img=$dir_img \
    --dir_mask=$dir_mask \
    --model=$model \
    --model_checkpoint=$model_checkpoint \
    --save_dir=$save_dir 
 
