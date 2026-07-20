bs=8
# lr=0.001
# 若是finetune 学习率设置为0.0001
lr=0.001
epochs=400

dir_img='/home/wangh20/data/structure/metal_dataset/Network_use_small_1_fenzi_fenmu/images_GT'
dir_mask='/home/wangh20/data/structure/metal_dataset/Network_use_small_1_fenzi_fenmu/'
# save_checkpoint_path='./checkpoints_unet/metal_1000/1/650/lr0.0001_400'
# save_checkpoint_path='./checkpoints_unet/metal_1700/standard/lr0.001_1000'
# save_checkpoint_path='./checkpoints_unet/cara_800/2_new/分开训练/100/lr0.001_1000'
# save_checkpoint_path='./checkpoints_unet/cara_800/0/150/lr0.001_200'
# save_checkpoint_path='./checkpoints_v1/cera_800/0/transfv1/500/lr0.001_400'
save_checkpoint_path='./checkpoints_temp/metal_1000/1/unet/all/lr0.001_400'
# save_checkpoint_path='./checkpoints_unet/metal_1000/1/standard/lr0.0001_100'
# save_checkpoint_path='./checkpoints_unet/metal_1000/1/300/lr0.0001_1000'
# save_checkpoint_path='./checkpoints/metal_1000/0/250' 

# model='resnet101'
model='unet'
# model='transfv1'

model_checkpoint='/home/wangh20/projects/trans/Encoder_Decoder/tools/checkpoints_v1/cera_800/0/unet/all/lr0.001_400/best_checkpoint.pth'
# model_encoder_checkpoint='/home/wangh20/projects/trans/NCE_Light_encoder/tools/checkpoints/metal_1000/100/lr_0.015_bsz_12/ckpt_epoch_400.pth'
# model_encoder_checkpoint='/home/wangh20/projects/trans/Encoder_Decoder/tools/checkpoints_unet/NCE/ckpt_epoch_600.pth'
model_encoder_checkpoint='/home/wangh20/projects/trans/NCE_Light_encoder/tools/checkpoints_curve/cera_800/lr_0.001_bsz_8/best_checkpoint.pth'
# model_encoder_checkpoint='/home/wangh20/projects/trans/NCE_Light_encoder/tools/checkpoints_curve/metal_1000/lr_0.001_bsz_8/best_checkpoint.pth'
# model_encoder_checkpoint='/home/wangh20/projects/trans/NCE_Light_encoder/tools/checkpoints_unet/metal_1000/all_data/lr_0.015_bsz_4/best_checkpoint.pth'

        # ===================训练模式选择=====================
        # 三种训练模式，分别是从头训练0，整个预训练模型加载1，对比学习encoder方法加载2. 
        # 若是从头训练则不需要加载模型；
        # 若是整个预训练模型，则model需要加载 model_checkpoints；
        # 若是仅加载encoder模型，则model.encoder 需要加载 model_encoder_checkpoints；

train_mode=1

# CUDA_VISIBLE_DEVICES=0,1,2,3 python /home/wangh20/projects/trans/Encodr_Decoder/lzy/train_lzy.py \
CUDA_VISIBLE_DEVICES=3 python ../train.py \
    --num_workers 2 \
    --epochs=$epochs \
    --learning_rate=$lr \
    --batch_size=$bs \
    --model=$model \
    --save_model_path=$save_checkpoint_path \
    --cos \
    --dir_img=$dir_img \
    --dir_mask=$dir_mask \
    --train_mode=$train_mode \
    --model_checkpoint=$model_checkpoint \
    --model_encoder_checkpoint=$model_encoder_checkpoint 
