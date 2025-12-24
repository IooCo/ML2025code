import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import time
import os  # 导入os模块用于创建文件夹和文件操作

def PINV(X,y):
    X_T= X.T
    w= np.linalg.pinv(X_T.dot(X)).dot(X_T).dot(y)
    return w

def Gradigent(X,y, lr=0.01 , max_iter=1000):
    X_num = X.shape[0]
    X_features = X.shape[1]
    w = np.random.randn(X_features)
    loss_history = []
    for i in range(max_iter):
        y_pred = X.dot(w)
        error = y_pred - y
        loss = np.mean(error ** 2)
        if len(loss_history) > 1 and abs(loss_history[-1] - loss_history[-2]) < 1e-8:
            break
        gradient = (2 / X_num) * X.T.dot(error)
        w -= lr * gradient
        loss_history.append(loss)
    return w,loss_history

def accuracy(X, y, W):
    s = np.dot(X, W)
    y_pred = np.where(s >= 0, 1, -1)
    return np.mean(y_pred == y)

# 创建保存数据的文件夹（如果不存在）
save_path = r"C:/Users/31838\Desktop/ML\data/L2d/3"
if not os.path.exists(save_path):
    os.makedirs(save_path)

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
X = np.hstack((X, np.ones((X.shape[0],1)))) #添加偏置项

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pinv_stime=time.time()
W_pinv = PINV(X_train, y_train)
pinv_etime=time.time()
print(f"PINV Training Time: {pinv_etime - pinv_stime:.6f} seconds")
grad_stime=time.time()
W_grad,loss_history = Gradigent(X_train, y_train, lr=0.01, max_iter=1000)
grad_etime=time.time()
print(f"Gradient Descent Training Time: {grad_etime - grad_stime:.6f} seconds")
acc_pinv_test = accuracy(X_test, y_test, W_pinv) 
acc_pinv_train = accuracy(X_train, y_train, W_pinv)
acc_grad_test = accuracy(X_test, y_test, W_grad) 
acc_grad_train = accuracy(X_train, y_train, W_grad)
print(f"PINV Train Accuracy: {acc_pinv_train*100:.2f}%, Test Accuracy: {acc_pinv_test*100:.2f}%")
print(f"Gradient Descent Train Accuracy: {acc_grad_train*100:.2f}%, Test Accuracy: {acc_grad_test*100:.2f}%")
print("W_pinv:", W_pinv)
print("W_grad:", W_grad)

# ========== 保存数据到指定文件夹 ==========
# 1. 保存原始数据和划分后的数据集
np.save(os.path.join(save_path, "X_total.npy"), X)          # 总特征数据（含偏置项）
np.save(os.path.join(save_path, "y_total.npy"), y)          # 总标签数据
np.save(os.path.join(save_path, "X_train.npy"), X_train)    # 训练集特征
np.save(os.path.join(save_path, "X_test.npy"), X_test)      # 测试集特征
np.save(os.path.join(save_path, "y_train.npy"), y_train)    # 训练集标签
np.save(os.path.join(save_path, "y_test.npy"), y_test)      # 测试集标签

# 2. 保存模型参数
np.save(os.path.join(save_path, "W_pinv.npy"), W_pinv)      # 伪逆法得到的权重
np.save(os.path.join(save_path, "W_grad.npy"), W_grad)      # 梯度下降得到的权重

# 3. 保存评估指标和训练时间
metrics = {
    "pinv_train_time": pinv_etime - pinv_stime,
    "grad_train_time": grad_etime - grad_stime,
    "pinv_train_acc": acc_pinv_train,
    "pinv_test_acc": acc_pinv_test,
    "grad_train_acc": acc_grad_train,
    "grad_test_acc": acc_grad_test
}
np.save(os.path.join(save_path, "metrics.npy"), metrics)

# 4. 保存梯度下降的损失历史
np.save(os.path.join(save_path, "loss_history.npy"), loss_history)

# 5. 保存关键信息到文本文件（便于查看）
with open(os.path.join(save_path, "results.txt"), "w", encoding="utf-8") as f:
    f.write(f"PINV Training Time: {pinv_etime - pinv_stime:.6f} seconds\n")
    f.write(f"Gradient Descent Training Time: {grad_etime - grad_stime:.6f} seconds\n")
    f.write(f"PINV Train Accuracy: {acc_pinv_train*100:.2f}%, Test Accuracy: {acc_pinv_test*100:.2f}%\n")
    f.write(f"Gradient Descent Train Accuracy: {acc_grad_train*100:.2f}%, Test Accuracy: {acc_grad_test*100:.2f}%\n")
    f.write(f"W_pinv: {W_pinv}\n")
    f.write(f"W_grad: {W_grad}\n")

# ========== 绘图部分（原代码不变） ==========
plt.scatter(X[:n_samples, 0], X[:n_samples, 1], color='blue', label='+')
plt.scatter(X[n_samples:, 0], X[n_samples:, 1], color='red', label='-')
x1 = -8
y1_pinv = -1/W_pinv[1]*(W_pinv[0]*x1 + W_pinv[2]*1)
y1_grad = -1/W_grad[1]*(W_grad[0]*x1 + W_grad[2]*1)
x2 = 8
y2_pinv = -1/W_pinv[1]*(W_pinv[0]*x2 + W_pinv[2]*1)
y2_grad = -1/W_grad[1]*(W_grad[0]*x2 + W_grad[2]*1)
plt.plot([x1, x2], [y1_pinv, y2_pinv], color='green', label='PINV Decision Boundary')
plt.plot([x1, x2], [y1_grad, y2_grad], color='orange', label='Gradient Descent Decision Boundary')
plt.legend()
plt.savefig(os.path.join(save_path, "decision_boundary.png"))  # 保存决策边界图
plt.show()

plt.figure(figsize=(10, 6))
plt.plot(range(1, len(loss_history)+1), loss_history, color='purple', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Mean Squared Error (MSE)')
plt.title('Loss Curve of Gradient Descent')
plt.grid(alpha=0.3)
plt.savefig(os.path.join(save_path, "loss_curve.png"))  # 保存损失曲线图
plt.show()

print(f"\n所有数据已保存到文件夹：{save_path}")