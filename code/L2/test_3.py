import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import time

np.random.seed(42)

n_samples = 200  # 每类样本数
m1 = np.array([1, 0])  # X1的均值向量
m2 = np.array([0, 1])   # X2的均值向量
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

def PLA(X , y ,max_iters=200):
    W = np.random.randn(X.shape[1]) 
    for i in range(max_iters):
        s= np.dot(X , W)
        y_pred = np.where(s >= 0 , 1 , -1)
        errors = np.where(y_pred != y)[0]
        if len(errors) == 0:
            print(f'Converged after {i} iterations')
            break
        random_index = np.random.choice(errors)
        W += y[random_index] * X[random_index]
    return W


def _pocket(X , y , max_iters=200):
    W = np.random.randn(X.shape[1]) 
    best_W = W.copy()
    best_error_count = len(y)
    
    for i in range(max_iters):
        s= np.dot(X , W)
        y_pred = np.where(s >= 0 , 1 , -1)
        errors = np.where(y_pred != y)[0]
        error_count = len(errors)
        
        if error_count < best_error_count:
            best_error_count = error_count
            best_W = W.copy()
        
        if error_count == 0:
            print(f'Converged after {i} iterations')
            break
        else:
            random_index = np.random.choice(errors)
            W += y[random_index] * X[random_index]
    
    return best_W
pla_stime=time.time()
pla_w = PLA(X_train , y_train)
pla_etime=time.time()
print(f'PLA Training Time: {pla_etime - pla_stime:.4f} seconds')
pocket_stime=time.time()
pocket_w = _pocket(X_train , y_train , max_iters=100)
pocket_etime=time.time()
print(f'Pocket Training Time: {pocket_etime - pocket_stime:.4f} seconds')
#统计分类正确率
def accuracy(X, y, W):
    s = np.dot(X, W)
    y_pred = np.where(s >= 0, 1, -1)
    return np.mean(y_pred == y)

acc_pla = accuracy(X_test, y_test, pla_w)
acc_pocket = accuracy(X_test, y_test, pocket_w)
print(f'PLA Test Accuracy: {acc_pla:.4f}')
print(f'Pocket Test Accuracy: {acc_pocket:.4f}')

plt.scatter(X[:n_samples, 0], X[:n_samples, 1], color='blue', label='+')
plt.scatter(X[n_samples:, 0], X[n_samples:, 1], color='red', label='-')
x1 = -2
y1_pla = -1/pla_w[1]*(pla_w[0]*x1 + pla_w[2]*1)
y1_pocket = -1/pocket_w[1]*(pocket_w[0]*x1 + pocket_w[2]*1)
x2 = 2
y2_pla = -1/pla_w[1]*(pla_w[0]*x2 + pla_w[2]*1)
y2_pocket = -1/pocket_w[1]*(pocket_w[0]*x2 + pocket_w[2]*1)
plt.plot([x1, x2], [y1_pla, y2_pla], color='green', label='PLA Decision Boundary')
plt.plot([x1, x2], [y1_pocket, y2_pocket], color='orange', label='Pocket Decision Boundary')
plt.legend()
plt.show()
print("pla_w:", pla_w)
print("pocket_w:", pocket_w)
# 保存数据到文件（可选）
np.save('C:/Users/31838\Desktop\ML\data/X_train.npy', X_train)
np.save('C:/Users/31838\Desktop\ML\data/y_train.npy', y_train)
np.save('C:/Users/31838\Desktop\ML\data/X_test.npy', X_test)
np.save('C:/Users/31838\Desktop\ML\data/y_test.npy', y_test)

# 保存为CSV（方便其他语言读取）
np.savetxt('C:/Users/31838\Desktop\ML\data/X_train.csv', X_train, delimiter=',')
np.savetxt('C:/Users/31838\Desktop\ML\data/y_train.csv', y_train, delimiter=',')