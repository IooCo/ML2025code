import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import csv
import os
import pandas as pd

# ===================== 1. 生成数据集 =====================
np.random.seed(42)

n_samples = 200  # 每类样本数
m1 = np.array([-5, 0])  # X1的均值向量
m2 = np.array([0, 5])   # X2的均值向量
s1 = np.eye(2)          # X1的协方差矩阵（2×2单位矩阵）
s2 = np.eye(2)          # X2的协方差矩阵（2×2单位矩阵）

# 生成两类正态分布数据
X1 = np.random.multivariate_normal(mean=m1, cov=s1, size=n_samples)  # (200, 2)，+1类
X2 = np.random.multivariate_normal(mean=m2, cov=s2, size=n_samples)  # (200, 2)，-1类

# 生成对应标签
y1 = np.ones(n_samples)    # X1标签：+1
y2 = -np.ones(n_samples)   # X2标签：-1

# 合并所有数据和标签
X = np.vstack([X1, X2])    # 总数据：(400, 2)
y = np.hstack([y1, y2])    # 总标签：(400,)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

class FisherLinearDiscriminant:
    def __init__(self):
        self.w = None  # 最佳投影向量
        self.threshold = None  # 分类阈值
    
    def fit(self, X, y):
        # 分离两类样本
        X1 = X[y == 1]  # +1类样本
        X2 = X[y == -1] # -1类样本    
        # 计算各类均值向量
        m1 = np.mean(X1, axis=0)  # (n_features,)
        m2 = np.mean(X2, axis=0)  # (n_features,)
        
        # 计算类内散度矩阵 Sw
        n1 = X1.shape[0]
        n2 = X2.shape[0]
        S1 = np.dot((X1 - m1).T, (X1 - m1))  # 类1散度矩阵
        S2 = np.dot((X2 - m2).T, (X2 - m2))  # 类2散度矩阵
        Sw = S1 + S2  # 总类内散度矩阵
        
        # 求解最佳投影向量 w = Sw^(-1) * (m1 - m2)
        self.w = np.dot(np.linalg.inv(Sw), (m1 - m2))
        # 归一化投影向量
        self.w = self.w / np.linalg.norm(self.w)
        
        # 计算投影后的样本
        z1 = np.dot(X1, self.w)  # +1类投影值
        z2 = np.dot(X2, self.w)  # -1类投影值

        self.threshold = (np.mean(z1) + np.mean(z2)) / 2
        
        return self
    
    def predict(self, X):
        # 投影到w方向
        z = np.dot(X, self.w)
        # 根据阈值分类：z > threshold → +1，否则 → -1
        y_pred = np.where(z > self.threshold, 1, -1)
        return y_pred
    
    def score(self, X, y):
        y_pred = self.predict(X)
        accuracy = np.mean(y_pred == y)
        return accuracy

# 定义数据保存函数
def save_flda_data(flda_model, X, y, X_train, X_test, y_train, y_test, save_dir):
    """
    保存Fisher线性判别分析的相关数据到指定目录
    """
    # 创建保存目录（如果不存在）
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # 1. 保存模型参数
    model_params = {
        "最佳投影向量w_0": flda_model.w[0],
        "最佳投影向量w_1": flda_model.w[1],
        "分类阈值": flda_model.threshold,
        "训练集正确率": flda_model.score(X_train, y_train),
        "测试集正确率": flda_model.score(X_test, y_test)
    }
    params_path = os.path.join(save_dir, "flda_model_params.csv")
    with open(params_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["参数名称", "参数值"])
        for k, v in model_params.items():
            writer.writerow([k, v])
    
    # 2. 保存原始数据集
    raw_data = np.hstack([X, y.reshape(-1, 1)])
    raw_df = pd.DataFrame(raw_data, columns=["特征1", "特征2", "标签"])
    raw_path = os.path.join(save_dir, "flda_raw_data.csv")
    raw_df.to_csv(raw_path, index=False, encoding='utf-8')
    
    # 3. 保存训练集和测试集
    train_data = np.hstack([X_train, y_train.reshape(-1, 1)])
    train_df = pd.DataFrame(train_data, columns=["特征1", "特征2", "标签"])
    train_path = os.path.join(save_dir, "flda_train_data.csv")
    train_df.to_csv(train_path, index=False, encoding='utf-8')
    
    test_data = np.hstack([X_test, y_test.reshape(-1, 1)])
    test_df = pd.DataFrame(test_data, columns=["特征1", "特征2", "标签"])
    test_path = os.path.join(save_dir, "flda_test_data.csv")
    test_df.to_csv(test_path, index=False, encoding='utf-8')
    
    # 4. 保存投影值数据
    z_all = np.dot(X, flda_model.w)
    proj_data = np.hstack([X, y.reshape(-1, 1), z_all.reshape(-1, 1)])
    proj_df = pd.DataFrame(proj_data, columns=["特征1", "特征2", "标签", "投影值z"])
    proj_path = os.path.join(save_dir, "flda_projection_data.csv")
    proj_df.to_csv(proj_path, index=False, encoding='utf-8')
    
    # 5. 保存测试集预测结果
    y_test_pred = flda_model.predict(X_test)
    pred_data = np.hstack([X_test, y_test.reshape(-1, 1), y_test_pred.reshape(-1, 1)])
    pred_df = pd.DataFrame(pred_data, columns=["特征1", "特征2", "真实标签", "预测标签"])
    pred_path = os.path.join(save_dir, "flda_test_predictions.csv")
    pred_df.to_csv(pred_path, index=False, encoding='utf-8')
    
    print(f"\n✅ 所有数据已保存至目录: {save_dir}")
    print(f"📄 模型参数文件: {params_path}")
    print(f"📄 原始数据集文件: {raw_path}")
    print(f"📄 训练集文件: {train_path}")
    print(f"📄 测试集文件: {test_path}")
    print(f"📄 投影值文件: {proj_path}")
    print(f"📄 测试集预测结果文件: {pred_path}")

flda = FisherLinearDiscriminant()
flda.fit(X_train, y_train)

print("="*50)
print("Fisher线性判别分析结果")
print("="*50)
print(f"最佳投影向量 w: {flda.w}")
print(f"分类阈值: {flda.threshold:.4f}")

# 计算训练集和测试集正确率
train_acc = flda.score(X_train, y_train)
test_acc = flda.score(X_test, y_test)
print(f"训练集分类正确率: {train_acc:.4f} ({train_acc*100:.2f}%)")
print(f"测试集分类正确率: {test_acc:.4f} ({test_acc*100:.2f}%)")

# 保存数据到指定目录
save_dir = r'C:\Users\31838\Desktop\ML\data\L4d'
save_flda_data(flda, X, y, X_train, X_test, y_train, y_test, save_dir)

plt.rcParams['axes.unicode_minus'] = False    # 负号显示
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# 子图1：数据集与投影向量
# 绘制原始样本
ax1.scatter(X1[:, 0], X1[:, 1], c='blue', label='+1', alpha=0.6, s=30)
ax1.scatter(X2[:, 0], X2[:, 1], c='red', label='-1', alpha=0.6, s=30)

# 绘制最佳投影向量（从原点出发）
w = flda.w
ax1.arrow(0, 0, w[0]*6, w[1]*6, head_width=0.3, head_length=0.4, 
          fc='green', ec='green', label='best_w')

# 绘制分类阈值对应的投影线（垂直于w）
# 阈值点在投影轴上的坐标：threshold * w
threshold_point = flda.threshold * w
# 计算垂直于w的直线（阈值分割线）
theta = np.arctan2(w[1], w[0])
perp_theta = theta + np.pi/2
x_line = np.linspace(-8, 8, 100)
y_line = (threshold_point[1] - np.tan(perp_theta)*(threshold_point[0] - x_line))
ax1.plot(x_line, y_line, 'g--', label='分类阈值分割线', linewidth=2)

ax1.set_xlabel('特征1')
ax1.set_ylabel('特征2')
ax1.set_title('Fisher线性判别：数据集与投影向量')
ax1.legend()
ax1.grid(alpha=0.3)
ax1.axis('equal')

# 保存可视化图片到指定目录
plot_path = os.path.join(save_dir, "flda_visualization.png")

z_all = np.dot(X, w)
z1 = z_all[y == 1]
z2 = z_all[y == -1]

# 绘制投影值分布
ax2.hist(z1, bins=20, alpha=0.6, color='blue', label='+1')
ax2.hist(z2, bins=20, alpha=0.6, color='red', label='-1')

# 绘制分类阈值线
ax2.axvline(x=flda.threshold, color='green', linestyle='--', 
            label=f'分类阈值 = {flda.threshold:.4f}', linewidth=2)

ax2.set_xlabel('投影值 z = X·w')
ax2.set_ylabel('样本数量')
ax2.set_title('Fisher线性判别：样本投影分布与分类阈值')
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
print(f"\n📊 可视化图片已保存至: {plot_path}")
plt.show()