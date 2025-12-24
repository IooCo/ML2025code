import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import time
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
X_raw = np.vstack([X1, X2])    # 原始数据：(400, 2)，用于可视化
y = np.hstack([y1, y2])    # 总标签：(400,)

# 添加偏置项
X = np.hstack((X_raw, np.ones((X_raw.shape[0], 1))))  # (400, 3)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

def PLA(X, y, max_iters=200):
    W = np.random.randn(X.shape[1]) 
    for i in range(max_iters):
        s = np.dot(X, W)
        y_pred = np.where(s >= 0, 1, -1)
        errors = np.where(y_pred != y)[0]
        if len(errors) == 0:
            print(f'Converged after {i+1} iterations')
            return W
        random_index = np.random.choice(errors)
        W += y[random_index] * X[random_index]
    print(f'Did not converge after {max_iters} iterations')
    return W

def _pocket(X, y, max_iters=200):
    W = np.random.randn(X.shape[1]) 
    best_W = W.copy()
    best_error_count = len(y)
    
    for i in range(max_iters):
        s = np.dot(X, W)
        y_pred = np.where(s >= 0, 1, -1)
        errors = np.where(y_pred != y)[0]
        error_count = len(errors)
        
        if error_count < best_error_count:
            best_error_count = error_count
            best_W = W.copy()
        
        if error_count == 0:
            print(f'Converged after {i+1} iterations')
            return best_W
        
        random_index = np.random.choice(errors)
        W += y[random_index] * X[random_index]
    
    print(f'Pocket algorithm completed {max_iters} iterations, best error: {best_error_count}')
    return best_W

pla_stime = time.time()
pla_w = PLA(X_train, y_train, max_iters=1000)
pla_etime = time.time()
print(f'PLA Training Time: {pla_etime - pla_stime:.4f} seconds')

pocket_stime = time.time()
pocket_w = _pocket(X_train, y_train, max_iters=1000)
pocket_etime = time.time()
print(f'Pocket Training Time: {pocket_etime - pocket_stime:.4f} seconds')

# 统计分类正确率
def accuracy(X, y, W):
    s = np.dot(X, W)
    y_pred = np.where(s >= 0, 1, -1)
    return np.mean(y_pred == y)

acc_pla = accuracy(X_test, y_test, pla_w)
acc_pocket = accuracy(X_test, y_test, pocket_w)
print(f'PLA Test Accuracy: {acc_pla:.4f}')
print(f'Pocket Test Accuracy: {acc_pocket:.4f}')

# 可视化
plt.figure(figsize=(10, 6))

# 绘制数据点（使用原始数据，去除偏置项）
plt.scatter(X_raw[:n_samples, 0], X_raw[:n_samples, 1], color='blue', label='+1', alpha=0.6)
plt.scatter(X_raw[n_samples:, 0], X_raw[n_samples:, 1], color='red', label='-1', alpha=0.6)

# 计算决策边界
x_min, x_max = X_raw[:, 0].min() - 1, X_raw[:, 0].max() + 1

# PLA决策边界: w0*x + w1*y + w2 = 0 => y = -(w0*x + w2)/w1
if pla_w[1] != 0:
    y1_pla = -(pla_w[0] * x_min + pla_w[2]) / pla_w[1]
    y2_pla = -(pla_w[0] * x_max + pla_w[2]) / pla_w[1]
    plt.plot([x_min, x_max], [y1_pla, y2_pla], 'g-', linewidth=2, label='PLA Decision Boundary')

# Pocket决策边界
if pocket_w[1] != 0:
    y1_pocket = -(pocket_w[0] * x_min + pocket_w[2]) / pocket_w[1]
    y2_pocket = -(pocket_w[0] * x_max + pocket_w[2]) / pocket_w[1]
    plt.plot([x_min, x_max], [y1_pocket, y2_pocket], 'orange', linewidth=2, linestyle='--', label='Pocket Decision Boundary')

plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.title('PLA vs Pocket Algorithm Decision Boundaries')
plt.legend()
plt.grid(True, alpha=0.3)
plt.xlim(x_min, x_max)
plt.ylim(X_raw[:, 1].min() - 1, X_raw[:, 1].max() + 1)
plt.tight_layout()
plt.show()