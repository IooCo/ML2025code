import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import time
import os

np.random.seed(42)

n_samples = 200
m1 = np.array([-5, 0])
m2 = np.array([0, 5])
s1 = np.eye(2)
s2 = np.eye(2)

X1 = np.random.multivariate_normal(mean=m1, cov=s1, size=n_samples)
X2 = np.random.multivariate_normal(mean=m2, cov=s2, size=n_samples)

y1 = np.ones(n_samples)
y2 = -np.ones(n_samples)

X = np.vstack([X1, X2])
y = np.hstack([y1, y2])

# 创建数据保存目录
if not os.path.exists('data'):
    os.makedirs('data')

# 保存原始数据集
df_original = pd.DataFrame({
    'x1': X[:, 0],
    'x2': X[:, 1],
    'label': y
})
df_original.to_csv('C:/Users/31838/Desktop/ML/data/L2d/original_data.csv', index=False, encoding='utf-8')

# 保存带偏置项的完整数据集
X_with_bias = np.hstack((X, np.ones((X.shape[0], 1))))
df_with_bias = pd.DataFrame({
    'x1': X_with_bias[:, 0],
    'x2': X_with_bias[:, 1],
    'bias': X_with_bias[:, 2],
    'label': y
})
df_with_bias.to_csv('C:/Users/31838/Desktop/ML/data/L2d/data_with_bias.csv', index=False, encoding='utf-8')

# 划分训练测试集
X_train, X_test, y_train, y_test = train_test_split(X_with_bias, y, test_size=0.2, random_state=42)

# 保存训练集
df_train = pd.DataFrame({
    'x1': X_train[:, 0],
    'x2': X_train[:, 1],
    'bias': X_train[:, 2],
    'label': y_train
})
df_train.to_csv('C:/Users/31838/Desktop/ML/data/L2d/train_data.csv', index=False, encoding='utf-8')

# 保存测试集
df_test = pd.DataFrame({
    'x1': X_test[:, 0],
    'x2': X_test[:, 1],
    'bias': X_test[:, 2],
    'label': y_test
})
df_test.to_csv('C:/Users/31838/Desktop/ML/data/L2d/test_data.csv', index=False, encoding='utf-8')

print("数据文件已保存至 data 目录下")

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
x1 = -8
y1_pla = -1/pla_w[1]*(pla_w[0]*x1 + pla_w[2]*1)
y1_pocket = -1/pocket_w[1]*(pocket_w[0]*x1 + pocket_w[2]*1)
x2 = 8
y2_pla = -1/pla_w[1]*(pla_w[0]*x2 + pla_w[2]*1)
y2_pocket = -1/pocket_w[1]*(pocket_w[0]*x2 + pocket_w[2]*1)
plt.plot([x1, x2], [y1_pla, y2_pla], color='green', label='PLA Decision Boundary')
plt.plot([x1, x2], [y1_pocket, y2_pocket], color='orange', label='Pocket Decision Boundary')
plt.legend()
plt.show()

print("pla_w:", pla_w)
print("pocket_w:", pocket_w)