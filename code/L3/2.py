import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import time
import csv
import os
import pandas as pd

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

# 定义数据保存函数
def save_linear_regression_data(save_dir, W_pinv, W_grad, loss_history, 
                                pinv_time, grad_time,
                                acc_pinv_train, acc_pinv_test,
                                acc_grad_train, acc_grad_test,
                                X, y, X_train, X_test, y_train, y_test):
    """
    保存线性回归（伪逆/梯度下降）相关数据到指定目录
    """
    # 创建保存目录（如果不存在）
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # 1. 保存模型核心参数和性能指标
    metrics_data = [
        ["指标名称", "数值"],
        ["PINV训练时间(秒)", pinv_time],
        ["梯度下降训练时间(秒)", grad_time],
        ["PINV训练集准确率(%)", acc_pinv_train*100],
        ["PINV测试集准确率(%)", acc_pinv_test*100],
        ["梯度下降训练集准确率(%)", acc_grad_train*100],
        ["梯度下降测试集准确率(%)", acc_grad_test*100],
        ["PINV权重w0", W_pinv[0]],
        ["PINV权重w1", W_pinv[1]],
        ["PINV偏置项b", W_pinv[2]],
        ["梯度下降权重w0", W_grad[0]],
        ["梯度下降权重w1", W_grad[1]],
        ["梯度下降偏置项b", W_grad[2]],
        ["梯度下降迭代次数", len(loss_history)]
    ]
    metrics_path = os.path.join(save_dir, "model_metrics.csv")
    with open(metrics_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerows(metrics_data)
    
    # 2. 保存梯度下降损失曲线数据
    loss_data = np.array([range(1, len(loss_history)+1), loss_history]).T
    loss_df = pd.DataFrame(loss_data, columns=["迭代次数", "MSE损失值"])
    loss_path = os.path.join(save_dir, "gradient_descent_loss.csv")
    loss_df.to_csv(loss_path, index=False, encoding='utf-8')
    
    # 3. 保存数据集（含训练集/测试集）
    # 原始数据集
    raw_data = np.hstack([X[:, :2], y.reshape(-1, 1)])  # 去掉偏置项保存
    raw_df = pd.DataFrame(raw_data, columns=["特征1", "特征2", "标签"])
    raw_path = os.path.join(save_dir, "raw_dataset.csv")
    raw_df.to_csv(raw_path, index=False, encoding='utf-8')
    
    # 训练集
    train_data = np.hstack([X_train[:, :2], y_train.reshape(-1, 1)])
    train_df = pd.DataFrame(train_data, columns=["特征1", "特征2", "标签"])
    train_path = os.path.join(save_dir, "train_dataset.csv")
    train_df.to_csv(train_path, index=False, encoding='utf-8')
    
    # 测试集
    test_data = np.hstack([X_test[:, :2], y_test.reshape(-1, 1)])
    test_df = pd.DataFrame(test_data, columns=["特征1", "特征2", "标签"])
    test_path = os.path.join(save_dir, "test_dataset.csv")
    test_df.to_csv(test_path, index=False, encoding='utf-8')
    
    # 4. 保存测试集预测结果
    # PINV预测结果
    y_pred_pinv = np.where(np.dot(X_test, W_pinv) >= 0, 1, -1)
    # 梯度下降预测结果
    y_pred_grad = np.where(np.dot(X_test, W_grad) >= 0, 1, -1)
    pred_data = np.hstack([
        X_test[:, :2], 
        y_test.reshape(-1, 1), 
        y_pred_pinv.reshape(-1, 1), 
        y_pred_grad.reshape(-1, 1)
    ])
    pred_df = pd.DataFrame(pred_data, columns=["特征1", "特征2", "真实标签", "PINV预测标签", "梯度下降预测标签"])
    pred_path = os.path.join(save_dir, "test_predictions.csv")
    pred_df.to_csv(pred_path, index=False, encoding='utf-8')
    
    print(f"\n✅ 所有数据已保存至目录: {save_dir}")
    print(f"📄 模型指标文件: {metrics_path}")
    print(f"📄 损失曲线文件: {loss_path}")
    print(f"📄 原始数据集文件: {raw_path}")
    print(f"📄 训练集文件: {train_path}")
    print(f"📄 测试集文件: {test_path}")
    print(f"📄 预测结果文件: {pred_path}")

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

# 保存数据到指定目录
save_dir = r'C:\Users\31838\Desktop\ML\data\L2d\2'
save_linear_regression_data(
    save_dir=save_dir,
    W_pinv=W_pinv,
    W_grad=W_grad,
    loss_history=loss_history,
    pinv_time=pinv_etime - pinv_stime,
    grad_time=grad_etime - grad_stime,
    acc_pinv_train=acc_pinv_train,
    acc_pinv_test=acc_pinv_test,
    acc_grad_train=acc_grad_train,
    acc_grad_test=acc_grad_test,
    X=X,
    y=y,
    X_train=X_train,
    X_test=X_test,
    y_train=y_train,
    y_test=y_test
)

# 绘制决策边界图并保存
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
boundary_path = os.path.join(save_dir, "decision_boundary.png")
plt.savefig(boundary_path, dpi=300, bbox_inches='tight')
print(f"\n决策边界图已保存至: {boundary_path}")
plt.show()

# 绘制损失曲线图并保存
plt.figure(figsize=(10, 6))
plt.plot(range(1, len(loss_history)+1), loss_history, color='purple', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Mean Squared Error (MSE)')
plt.title('Loss Curve of Gradient Descent')
plt.grid(alpha=0.3)
loss_plot_path = os.path.join(save_dir, "loss_curve.png")
plt.savefig(loss_plot_path, dpi=300, bbox_inches='tight')
print(f"损失曲线图已保存至: {loss_plot_path}")
plt.show()
# 保存数据到文件（可选）
np.save('C:/Users/31838\Desktop\ML\data/X_train.npy', X_train)
np.save('C:/Users/31838\Desktop\ML\data/y_train.npy', y_train)
np.save('C:/Users/31838\Desktop\ML\data/X_test.npy', X_test)
np.save('C:/Users/31838\Desktop\ML\data/y_test.npy', y_test)

# 保存为CSV（方便其他语言读取）
np.savetxt('C:/Users/31838\Desktop\ML\data/X_train.csv', X_train, delimiter=',')
np.savetxt('C:/Users/31838\Desktop\ML\data/y_train.csv', y_train, delimiter=',')# 保存数据到文件（可选）
