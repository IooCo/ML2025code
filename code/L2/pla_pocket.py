#pla 是简单的感知器算法 负责实现线性可分类的数据
#我们直接假设X是包含100个二维数据点的列表,后面结合ai生成了可分数据，这部分思路很好
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
#生成线性可分数据：两类数据分别分布在直线 y = x 两侧
np.random.seed(42)  # 固定随机种子，结果可复现

# 第一类数据（标签=1）：围绕(2, 0)生成50个点
X1 = np.random.normal(loc=[2, 0], scale=0.5, size=(50, 2))
# 第二类数据（标签=-1）：围绕(0, 2)生成50个点
X2 = np.random.normal(loc=[0, 2], scale=0.5, size=(50, 2))

# 合并为完整的X（100个二维数据点）
X = np.vstack([X1, X2])#纵向合并
# 生成对应标签y（线性可分的核心：两类数据有明确分类边界）
y = np.hstack([np.ones(50), -np.ones(50)])#左右链接


plt.scatter(X[:50, 0], X[:50, 1], color='blue', label='+')
plt.scatter(X[50:, 0], X[50:, 1], color='red', label='-')
plt.show()

#首先X需要进行归一化  
u = np.mean(X , axis=0) 
std = np.std(X , axis=0)
X = (X - u) / std

plt.scatter(X[:50, 0], X[:50, 1], color='blue', label='+')
plt.scatter(X[50:, 0], X[50:, 1], color='red', label='-')
plt.show()

#定义完数据之后  开始预测直线的初始化

X = np.hstack((X, np.ones((X.shape[0],1)))) #添加偏置项
#初始化权重
#W= np.zeros(X.shape[1])错误  因为W为0会导致无法更新 而且X有三个特征 所以W也要有对应的三个
def PLA(X , y ,max_iters=100):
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
    
W=PLA(X , y)
#绘制决策边界 两点确定一条直线
x1 = 2
#根据直线方程 w1*x + w2*y + w3*b = 0 计算对应的y值
y1=-1/W[1]*(W[0]*x1 + W[2]*1)
x2 = -2
y2=-1/W[1]*(W[0]*x2 + W[2]*1)
plt.scatter(X[:50, 0], X[:50, 1], color='blue', label='+')
plt.scatter(X[50:, 0], X[50:, 1], color='red', label='-')
plt.plot([x1, x2], [y1, y2], color='green', label='Decision Boundary')
plt.show()
