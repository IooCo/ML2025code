import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
import random

plt.rcParams["font.family"] = ["SimHei", "Microsoft YaHei", "SimSun", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 设置随机种子以保证结果可复现
seed = 42
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)
torch.backends.cudnn.deterministic = True

# 设备配置：优先使用GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# -------------------------- 1. 定义LeNet网络结构 --------------------------
class LeNet(nn.Module):
    def __init__(self):
        super(LeNet, self).__init__()
        # 卷积层1：6个5*5*1滤波器，步长=1，填充=2
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, stride=1, padding=2)
        self.sigmoid = nn.Sigmoid()
        # 平均池化层1：2*2窗口，步长=2
        self.avepool1 = nn.AvgPool2d(kernel_size=2, stride=2)
        # 卷积层2：16个5*5*6滤波器，步长=1，填充=0
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5, stride=1, padding=0)
        # 平均池化层2：2*2窗口，步长=2
        self.avepool2 = nn.AvgPool2d(kernel_size=2, stride=2)
        # 全连接层1：16*5*5特征展平后连接120个神经元
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        # 全连接层2：120个神经元连接84个神经元
        self.fc2 = nn.Linear(120, 84)
        # 全连接层3：84个神经元连接10个输出神经元（对应10个类别）
        self.fc3 = nn.Linear(84, 10)
        # Softmax层：实现10分类的概率归一化
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        # 卷积层1 + Sigmoid激活 + 平均池化
        out = self.conv1(x)
        out = self.sigmoid(out)
        out = self.avepool1(out)

        # 卷积层2 + Sigmoid激活 + 平均池化
        out = self.conv2(out)
        out = self.sigmoid(out)
        out = self.avepool2(out)

        # 展平操作：将四维张量转为二维张量（批次维度+特征维度）
        out = out.view(out.size(0), -1)

        # 全连接层1 + Sigmoid激活
        out = self.fc1(out)
        out = self.sigmoid(out)

        # 全连接层2 + Sigmoid激活
        out = self.fc2(out)
        out = self.sigmoid(out)

        # 全连接层3 + Softmax归一化
        out = self.fc3(out)
        out = self.softmax(out)

        return out


# -------------------------- 2. 数据加载与预处理 --------------------------
# 数据变换：转为张量 + 归一化（使用MNIST官方推荐的均值和标准差）
transform = transforms.Compose([
    transforms.ToTensor(),  # 将PIL图像转为张量
    transforms.Normalize((0.1307,), (0.3081,))  # 归一化：均值0.1307，标准差0.3081
])

# 加载MNIST训练集和测试集（若本地无数据则自动下载）
train_dataset = datasets.MNIST(root='./数据', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./数据', train=False, download=True, transform=transform)

# 数据加载器：按批次加载数据，训练集打乱顺序，测试集不打乱
batch_size = 256  # 批次大小（按题目要求设置为256）
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# -------------------------- 3. 模型初始化与配置 --------------------------
# 初始化模型并移至指定设备（GPU/CPU）
model = LeNet().to(device)
# 损失函数：交叉熵损失（已包含Softmax，模型中保留Softmax以符合题目要求）
criterion = nn.CrossEntropyLoss()
# 优化器：Adam优化器（学习率设为0.001）
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 训练参数：训练轮数（按题目要求设置为10）
num_epochs = 10

# 记录训练过程的指标：训练损失、训练准确率、测试准确率
train_losses = []  # 训练损失列表
train_accs = []  # 训练准确率列表
test_accs = []  # 测试准确率列表

# -------------------------- 4. 模型训练与评估 --------------------------
for epoch in range(num_epochs):
    # 训练阶段：设置模型为训练模式（启用Dropout、BatchNorm等层的训练行为）
    model.train()
    train_loss = 0.0  # 累计训练损失
    correct = 0  # 累计正确预测数
    total = 0  # 累计样本数

    for i, (images, labels) in enumerate(train_loader):
        # 将数据移至指定设备
        images = images.to(device)
        labels = labels.to(device)

        # 前向传播：输入数据，获取模型输出
        outputs = model(images)
        # 计算损失：模型输出与真实标签的交叉熵损失
        loss = criterion(outputs, labels)

        # 反向传播与优化：清零梯度→计算梯度→更新参数
        optimizer.zero_grad()  # 清零参数梯度
        loss.backward()  # 反向传播计算梯度
        optimizer.step()  # 更新模型参数

        # 统计损失和准确率
        train_loss += loss.item() * images.size(0)  # 累计损失（乘以批次大小以还原总损失）
        _, predicted = torch.max(outputs.data, 1)  # 获取预测类别（概率最大的类别）
        total += labels.size(0)  # 累计样本数
        correct += (predicted == labels).sum().item()  # 累计正确预测数

    # 计算当前轮次的平均训练损失和训练准确率
    train_loss /= len(train_loader.dataset)  # 平均损失=总损失/训练集总样本数
    train_acc = 100 * correct / total  # 训练准确率=正确数/总样本数×100%
    train_losses.append(train_loss)  # 记录训练损失
    train_accs.append(train_acc)  # 记录训练准确率

    # 测试阶段：设置模型为评估模式（禁用Dropout、BatchNorm等层的训练行为）
    model.eval()
    correct = 0  # 累计正确预测数
    total = 0  # 累计样本数

    with torch.no_grad():  # 禁用梯度计算（加速推理，节省内存）
        for images, labels in test_loader:
            # 将数据移至指定设备
            images = images.to(device)
            labels = labels.to(device)
            # 前向传播：获取模型输出
            outputs = model(images)
            # 获取预测类别
            _, predicted = torch.max(outputs.data, 1)
            # 统计样本数和正确预测数
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    # 计算测试集准确率
    test_acc = 100 * correct / total
    test_accs.append(test_acc)  # 记录测试准确率

    # 打印当前轮次的训练结果
    print(
        f'轮次 [{epoch + 1}/{num_epochs}], 训练损失: {train_loss:.4f}, 训练准确率: {train_acc:.2f}%, 测试准确率: {test_acc:.2f}%')

# -------------------------- 5. 绘制训练曲线 --------------------------
plt.figure(figsize=(15, 5))  # 设置画布大小

# 绘制训练损失曲线
plt.subplot(1, 3, 1)
plt.plot(range(1, num_epochs + 1), train_losses, marker='o', color='blue')
plt.title('训练损失变化曲线')
plt.xlabel('训练轮次')
plt.ylabel('损失值')
plt.grid(True, linestyle='--', alpha=0.7)  # 添加网格线

# 绘制训练准确率曲线
plt.subplot(1, 3, 2)
plt.plot(range(1, num_epochs + 1), train_accs, marker='o', color='green')
plt.title('训练准确率变化曲线')
plt.xlabel('训练轮次')
plt.ylabel('准确率 (%)')
plt.grid(True, linestyle='--', alpha=0.7)

# 绘制测试准确率曲线
plt.subplot(1, 3, 3)
plt.plot(range(1, num_epochs + 1), test_accs, marker='o', color='red')
plt.title('测试准确率变化曲线')
plt.xlabel('训练轮次')
plt.ylabel('准确率 (%)')
plt.grid(True, linestyle='--', alpha=0.7)

plt.tight_layout()  # 调整子图间距
plt.show()  # 显示图像

# -------------------------- 6. 随机抽取测试样本观察分类结果 --------------------------
# 随机选择10个测试样本
model.eval()  # 设置模型为评估模式
test_samples = random.sample(list(test_dataset), 10)  # 从测试集中随机抽取10个样本
images = torch.stack([sample[0] for sample in test_samples]).to(device)  # 堆叠图像数据
true_labels = [sample[1] for sample in test_samples]  # 真实标签

# 模型预测
with torch.no_grad():
    outputs = model(images)
    _, predicted_labels = torch.max(outputs, 1)  # 获取预测标签
    predicted_labels = predicted_labels.cpu().numpy()  # 转为numpy数组

# 可视化分类结果
plt.figure(figsize=(18, 8))  # 设置画布大小
for i in range(10):
    plt.subplot(2, 5, i + 1)  # 2行5列的子图布局
    # 显示图像（转为numpy数组并去除通道维度）
    plt.imshow(images[i].cpu().squeeze().numpy(), cmap='gray')
    # 设置标题：真实标签和预测标签
    plt.title(f'真实标签: {true_labels[i]}, 预测标签: {predicted_labels[i]}', fontsize=12)
    plt.axis('off')  # 关闭坐标轴

plt.tight_layout()
plt.show()