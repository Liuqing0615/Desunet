import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.interpolate import griddata
from torch.utils.data import DataLoader
import os
import json
from data_loader1 import FlowFieldDataset
import random
import logging
import sys
from sklearn.metrics import r2_score
from torch.optim.lr_scheduler import StepLR, ReduceLROnPlateau
import torchvision.transforms.functional as TF
# 配置日志
logging.basicConfig(
    level=logging.INFO,  # 日志级别
    format="%(asctime)s [%(levelname)s]: %(message)s",
    handlers=[
        logging.FileHandler("D:/Projects/graduation_design/pyFiles/PINNs/outputs/ResUnet_lr_RMSE_test.log",mode='a'),  # 保存到文件
        logging.StreamHandler(sys.stdout)    # 输出到控制台
    ]
)

# 定义神经网络模型

def crop_to_target(tensor, target_size=(201, 253)):

    """
    将填充后的张量裁剪回原始尺寸。
    Args:
        tensor: 填充后的张量，形状为 (C, H_target, W_target)。
        original_size: 原始尺寸，形状为 (H_original, W_original)。
    Returns:
        裁剪后的张量，形状为 (C, H_original, W_original)。
    """
    return tensor[:,:, :target_size[0], :target_size[1]]
# 定义残差块
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # 确保输入的维度与输出相同
        self.skip_connection = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        
    def forward(self, x):
        identity = self.skip_connection(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += identity
        out = self.relu(out)
        return out
class Upsample(nn.Module):
    def __init__(self, input_dim, output_dim, kernel, stride):
        super(Upsample, self).__init__()

        self.upsample = nn.ConvTranspose2d(
            input_dim, output_dim, kernel_size=kernel, stride=stride
        )

    def forward(self, x):
        return self.upsample(x)
# 定义ResUNet模型
class ResUNet(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ResUNet, self).__init__()
        self.encoder1 = ResidualBlock(in_channels, 64)
        self.encoder2 = ResidualBlock(64, 128)
        self.encoder3 = ResidualBlock(128, 256)
        self.encoder4 = ResidualBlock(256, 512)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bottleneck = ResidualBlock(512, 1024)

        self.upsample4=Upsample(1024,512,2,2)
        self.decoder4 = ResidualBlock(1024, 512)
        self.upsample3=Upsample(512,256,2,2)
        self.decoder3 = ResidualBlock(512, 256)
        self.upsample2=Upsample(256,128,2,2)
        self.decoder2 = ResidualBlock(256, 128)
        self.upsample1=Upsample(128,64,2,2)
        self.decoder1 = ResidualBlock(128, 64)

        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        # 编码部分
        enc1 = self.encoder1(x)#64*256*256
        enc2 = self.pool(enc1)
        enc2 = self.encoder2(enc2)#128*128*128
        enc3 = self.pool(enc2)
        enc3 = self.encoder3(enc3)#256*64*64
        enc4 = self.pool(enc3)
        enc4 = self.encoder4(enc4)#256*64*64
        # 底层
        bottleneck = self.pool(enc4)
        bottleneck = self.bottleneck(bottleneck) #512*32*32

        # 解码部分
        dec4=self.upsample4(bottleneck)#512*64*64
        dec4 = torch.cat((dec4, enc4), dim=1)  # skip connection
        dec4 = self.decoder4(dec4)

        dec3=self.upsample3(dec4)#512*64*64
        dec3 = torch.cat((dec3, enc3), dim=1)  # skip connection
        dec3 = self.decoder3(dec3)

        dec2 = self.upsample2(dec3)
        dec2 = torch.cat((dec2, enc2), dim=1)  # skip connection
        dec2 = self.decoder2(dec2)

        dec1 = self.upsample1(dec2)
        dec1 = torch.cat((dec1, enc1), dim=1)  # skip connection
        dec1 = self.decoder1(dec1)

        out = self.final_conv(dec1)
        return out

class NormalizeTransform:
    def __call__(self, input_tensor, target_tensor):
        # 将值归一化到 [-1, 1]
        input_tensor = 2 * (input_tensor - 0.5)
        target_tensor = 2 * (target_tensor - 0.5)
        return input_tensor, target_tensor

# class AddNoiseTransform:
#     def __call__(self, input_tensor, target_tensor):
#         noise = torch.randn_like(input_tensor) * 0.01
#         input_tensor += noise
#         return input_tensor, target_tensor


def r2(true,pred):
        # 确保张量在计算之前被移动到CPU并转换为NumPy数组
    true_np = true.cpu().numpy()
    pred_np = pred.cpu().numpy()
    
    # 将维度展平
    true_np = true_np.reshape(true_np.shape[0], -1)  # (8, 2*256*256)
    pred_np = pred_np.reshape(pred_np.shape[0], -1)  # (8, 2*256*256)
    
    # 初始化 R² 分数列表
    r2_scores = []
    
    # 对每个样本计算 R²
    for i in range(true_np.shape[0]):
        r2_score_value = r2_score(true_np[i], pred_np[i])
        r2_scores.append(r2_score_value)

    # 返回平均 R² 分数
    print(np.mean(r2_scores))
    return np.mean(r2_scores)
def rmse_loss(outputs,targets):
    pred_u=outputs[:,0,:,:]
    pred_v=outputs[:,1,:,:]
    true_u=targets[:,0,:,:]
    true_v=targets[:,1,:,:]
    return torch.sqrt(torch.mean((pred_u - true_u) ** 2 + (pred_v - true_v) ** 2))
# 计算条件熵
def calculate_entropy(prob_dist):
    """计算给定概率分布的熵"""
    with np.errstate(divide='ignore', invalid='ignore'):
        entropy = -np.nansum(prob_dist * np.log2(prob_dist))
    return entropy

def calculate_conditional_entropy(original_angles, reconstructed_angles, num_bins=60):
    """
    计算重建流场相对于原始流场的条件熵 H(Angle_R | Angle_O)。

    参数:
    original_angles: 原始流场风向 (numpy.array, 1D数组)
    reconstructed_angles: 重建流场风向 (numpy.array, 1D数组)
    num_bins: 用于直方图计算的分箱数量 (int)

    返回:
    条件熵值 (float)
    """
    # 创建联合分布的直方图
    joint_hist, _, _ = np.histogram2d(original_angles, reconstructed_angles, bins=num_bins)

    # 将联合直方图转换为概率分布
    joint_prob_dist = joint_hist / np.sum(joint_hist)

    # 计算流场的边际概率分布
    marginal_hist = np.histogram(original_angles, bins=num_bins)[0]
    marginal_prob = marginal_hist / np.sum(marginal_hist)

    # 计算条件概率分布 P(Angle_R | Angle_O)
    condition_prob_dist = joint_prob_dist / (marginal_prob[:, np.newaxis] + 1e-10)  # 加小常数避免除以零

    # 计算条件熵 H(Angle_R | Angle_O)
    cond_entropy = calculate_entropy(joint_prob_dist) - calculate_entropy(marginal_prob)

    return cond_entropy
def plot_flow_fields(targets, outputs, index):
    ny=201
    nx=253
    """
    绘制真实 U 和 V 分量图像以及模型预测的 U 和 V 分量图像。

    Args:
        targets: 真实目标图像（batch_size, channels, height, width）
        outputs: 模型输出图像（batch_size, channels, height, width）
        index: 图像索引用于选择要显示的图像
        name: 用于保存图像的文件名
    """
    # 从 targets 和 outputs 中提取对应的张量
    target_img = targets[index]  # shape: (channels, height, width)
    output_img = outputs[index] # shape: (channels, height, width)
    # 分开 U 和 V 分量
    U_target = target_img[0].cpu().numpy().flatten().reshape((ny, nx))  # 原始 U 分量
    V_target = target_img[1].cpu().numpy().flatten().reshape((ny, nx))  # 原始 V 分量
    U_output = output_img[0].cpu().numpy().flatten().reshape((ny, nx))  # 重建 U 分量
    V_output = output_img[1].cpu().numpy().flatten().reshape((ny, nx)) # 重建 V 分量

    # 绘制 U 分量原始效果图
    lo1, lo2 = 73, 136
    la1, la2 = 4,54
    width, height = 253, 201

    fig, ax = plt.subplots(figsize=(6, 4))
    plt.subplots_adjust(top=0.98)
    X, Y = np.meshgrid(np.linspace(lo1, lo2, width), np.linspace(la1, la2, height))
    U_output_flipped = np.flipud(U_output)  # 使用 np.flipud 翻转数组
    im = ax.imshow(U_output_flipped, cmap='viridis', interpolation='nearest', 
            extent=[lo1, lo2, la1, la2])
    cax = fig.add_axes([ax.get_position().x1 + 0.015, ax.get_position().y0, 0.02, ax.get_position().height])
    plt.colorbar(im, cax=cax)  # 设置颜色条
    ax.axis('on')  # 改为显示坐标轴
    ax.set_xlabel('Longitude (°E)')  # 经度标签
    ax.set_ylabel('Latitude (°N)')   # 纬度标签
    plt.show()
    plt.close()

    fig, ax = plt.subplots(figsize=(6, 4))
    plt.subplots_adjust(top=0.98)
    X, Y = np.meshgrid(np.linspace(lo1, lo2, width), np.linspace(la1, la2, height))
    V_output_flipped = np.flipud(V_output)  # 使用 np.flipud 翻转数组
    im = ax.imshow(V_output_flipped, cmap='viridis', interpolation='nearest', 
            extent=[lo1, lo2, la1, la2])
    cax = fig.add_axes([ax.get_position().x1 + 0.015, ax.get_position().y0, 0.02, ax.get_position().height])
    plt.colorbar(im, cax=cax)  # 设置颜色条
    ax.axis('on')  # 改为显示坐标轴
    ax.set_xlabel('Longitude (°E)')  # 经度标签
    ax.set_ylabel('Latitude (°N)')   # 纬度标签
    plt.show()
    plt.close()

    # # 绘制 U 分量
    # plt.figure(figsize=(12, 6))

    # plt.subplot(1, 2, 1)
    # plt.title('Original Flow Field U')
    # plt.imshow(U_target, cmap='viridis')
    # plt.colorbar()

    # plt.subplot(1, 2, 2)
    # plt.title('Reconstructed Flow Field U')
    # plt.imshow(U_output, cmap='viridis')
    # plt.colorbar()

    # plt.tight_layout()
    # plt.show()

    # # 绘制 V 分量
    # plt.figure(figsize=(12, 6))

    # plt.subplot(1, 2, 1)
    # plt.title('Original Flow Field V')
    # plt.imshow(V_target, cmap='viridis')
    # plt.colorbar()

    # plt.subplot(1, 2, 2)
    # plt.title('Reconstructed Flow Field V')
    # plt.imshow(V_output, cmap='viridis')
    # plt.colorbar()

    # plt.tight_layout()
    # plt.show()

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 定义路径
    Ori_file_dir = r'D:/Projects/graduation_design/json_data'
    OriLine_u_dir = r'D:/Projects/graduation_design/OriLine_U'
    OriLine_v_dir = r'D:/Projects/graduation_design/OriLine_V'
    reconstructed_u_dir = r'D:/Projects/graduation_design/reconstructed_U'
    reconstructed_v_dir = r'D:/Projects/graduation_design/reconstructed_V'

    # 获取所有文件名
    all_files = os.listdir(OriLine_u_dir)

    # 固定随机种子，确保每次运行结果一致
    random.seed(42)
    # 打乱文件列表
    random.shuffle(all_files)   

    # 按比例划分
    num_total = len(all_files)
    num_test = int(0.2 * num_total)  # 测试集占 20%
    num_val = int(0.2 * (num_total - num_test))  # 验证集占剩余部分的 20%

    test_files = all_files[:num_test]
    val_files = all_files[num_test:num_test + num_val]
    train_files = all_files[num_test + num_val:]
    

    # 加载数据集
    transform = NormalizeTransform()
    train_dataset = FlowFieldDataset(Ori_file_dir,OriLine_u_dir, OriLine_v_dir, reconstructed_u_dir, reconstructed_v_dir, file_names=train_files, transform=transform)
    val_dataset = FlowFieldDataset(Ori_file_dir,OriLine_u_dir, OriLine_v_dir, reconstructed_u_dir, reconstructed_v_dir, file_names=val_files, transform=transform)
    test_dataset = FlowFieldDataset(Ori_file_dir,OriLine_u_dir, OriLine_v_dir, reconstructed_u_dir, reconstructed_v_dir, file_names=test_files, transform=transform)
    
    # 数据加载器
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

    # 定义模型
    model = ResUNet(in_channels=2, out_channels=2).to(device)
   
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)




    # 安全地加载模型权重
    model_path = "D:/Projects/graduation_design/pyFiles/PINNs/temp/ResUNet_best_model_lr_RMSE.pth"
    model_weights = torch.load(model_path, weights_only=True)
    model.load_state_dict(model_weights)

    # 测试模型
    model.eval() 
    test_loss = 0
    test_loss_rmse = 0
    test_r2=0
    all_targets = []
    all_outputs = []
    all_ori = []
    cond_entropy_values = []  # 存储条件熵差值

    with torch.no_grad():
        for ori_tensor,inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)

            outputs = crop_to_target(outputs, target_size=(201, 253))
            targets = crop_to_target(targets, target_size=(201, 253))
            ori = crop_to_target(ori_tensor, target_size=(201, 253))

            loss = criterion(outputs, targets)
            loss_rmse = rmse_loss(outputs, targets)
            loss_r2=r2(targets,outputs)

            # 记录所有目标和输出
            all_targets.append(targets)
            all_outputs.append(outputs)
            all_ori.append(ori)  # 记录原始流场

            test_loss += loss.item()
            test_loss_rmse += loss_rmse.item()
            test_r2+=loss_r2

            # 计算条件熵差值
            angles_original = np.arctan2(ori[:, 1, :, :].cpu().numpy(), ori[:, 0, :, :].cpu().numpy()) * (180 / np.pi)
            angles_output = np.arctan2(outputs[:, 1, :, :].cpu().numpy(), outputs[:, 0, :, :].cpu().numpy()) * (180 / np.pi)
            angles_target=np.arctan2(targets[:, 1, :, :].cpu().numpy(), targets[:, 0, :, :].cpu().numpy()) * (180 / np.pi)
            # 将角度转换为0到360度的范围
            angles_original = (angles_original + 360) % 360
            angles_output = (angles_output + 360) % 360
            angles_target=(angles_target+360)%360
            # 计算条件熵
            cond_entropy_value_o = calculate_conditional_entropy(angles_original.flatten(), angles_output.flatten())
            cond_entropy_value_t=calculate_conditional_entropy(angles_original.flatten(), angles_target.flatten())
            cond_entropy_values.append(np.abs(cond_entropy_value_o - cond_entropy_value_t))

    test_loss /= len(test_loader)
    test_loss_rmse /= len(test_loader)
    test_r2/=len(test_loader)
    mean_cond_entropy = np.mean(cond_entropy_values)
    
    logging.info(f"测试集平均MSE: {test_loss:.4f}")
    logging.info(f"测试集平均RMSE: {test_loss_rmse:.4f}")
    logging.info(f"测试集平均r2: {test_r2:.4f}")
    logging.info(f"测试集平均条件熵 H(Angle_R | Angle_O): {mean_cond_entropy:.4f}")
    
    n_images_to_display = 3  # 选择要显示的图像数量
    for i in range(min(n_images_to_display, len(all_targets))):
        plot_flow_fields(all_targets[i], all_outputs[i], index=0)