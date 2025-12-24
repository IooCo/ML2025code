import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
#pocket算法 解决线性不可分数据
#每次迭代，都把最好的分类参数保存下来，最后输出最好的分类参数 虽然还可能有错  但已经是最优解了
#生成线性不可分数据
np.random.seed(42)
# 第一类数据（标签=1）：围绕(2, 0)生成50个点
X1 = np.random.normal(loc=[2, 0], scale=1, size=(50, 2))
# 第二类数据（标签=-1）：围绕(0, 2)生成50
X2 = np.random.normal(loc=[0, 2], scale=1, size=(50, 2))

X=np.vstack([X1, X2])
y=np.hstack([np.ones(50), -np.ones(50)])
plt.scatter(X[:50, 0], X[:50, 1], color='blue', label='+')  
plt.scatter(X[50:, 0], X[50:, 1], color='red', label='-')
plt.show()

u = np.mean(X , axis=0) 
std = np.std(X , axis=0)
X = (X - u) / std

plt.scatter(X[:50, 0], X[:50, 1], color='blue', label='+')
plt.scatter(X[50:, 0], X[50:, 1], color='red', label='-')
plt.show()

#定义完数据之后  开始预测直线的初始化

X = np.hstack((X, np.ones((X.shape[0],1)))) #添加偏置项


def _pocket(X , y , max_iters=100):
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
        
        random_index = np.random.choice(errors)
        W += y[random_index] * X[random_index]
    
    return best_W

best_W = _pocket(X , y , max_iters=100)

x1=2
y1=-1/best_W[1]*(best_W[0]*x1 + best_W[2]*1)
x2=-2
y2=-1/best_W[1]*(best_W[0]*x2 + best_W[2]*1)
plt.scatter(X[:50, 0], X[:50, 1], color='blue', label='+')
plt.scatter(X[50:, 0], X[50:, 1], color='red', label='-')
plt.plot([x1, x2], [y1, y2], color='green', label='Decision Boundary')
plt.show()
