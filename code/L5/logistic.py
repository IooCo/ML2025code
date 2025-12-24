import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

np.random.seed(42)
n_samples = 200  # 每类样本数
m1 = np.array([-5, 0])  # X1的均值向量
m2 = np.array([0, 5])   # X2的均值向量
s1 = np.eye(2)          # X1的协方差矩阵（2×2单位矩阵）
s2 = np.eye(2)          # X2的协方差矩阵（2×2单位矩阵）

X1 = np.random.multivariate_normal(mean=m1, cov=s1, size=n_samples)  # (200, 2)，+1类
X2 = np.random.multivariate_normal(mean=m2, cov=s2, size=n_samples)  # (200, 2)，-1类

y1 = np.ones(n_samples)    # X1标签：+1
y2 = -np.ones(n_samples)   # X2标签：-1


X = np.vstack([X1, X2])    # 总数据：(400, 2)
y = np.hstack([y1, y2])    # 总标签：(400,)
X = np.hstack((X, np.ones((X.shape[0],1)))) 

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

class LogisticRegression:
    def __init__(self, learning_rate=0.01, epochs=1000):
        self.lr = learning_rate  # 学习率
        self.epochs = epochs     # 迭代次数
        self.weights = None      # 权重（含偏置）
        self.loss_history = []   # 损失函数历史
    
    # Sigmoid激活函数
    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))
    
    # 交叉熵损失函数（批量）
    def loss(self, y_true, y_pred):
        # 防止log(0)，添加极小值
        y_pred = np.clip(y_pred, 1e-10, 1 - 1e-10)
        # 标签映射：+1 → 1，-1 → 0
        y_true_mapped = (y_true + 1) / 2
        return -np.mean(y_true_mapped * np.log(y_pred) + (1 - y_true_mapped) * np.log(1 - y_pred))
    
    # 训练
    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)  # 初始化权重
        
        # 标签映射：+1 → 1，-1 → 0（适配逻辑回归二分类）
        y_mapped = (y + 1) / 2
        
        for epoch in range(self.epochs):
            # 前向传播：z = X·w，y_pred = sigmoid(z)
            z = np.dot(X, self.weights)
            y_pred = self.sigmoid(z)
            
            # 计算损失并保存
            loss = self.loss(y, y_pred)
            self.loss_history.append(loss)
            
            # 反向传播：梯度下降更新权重
            gradient = np.dot(X.T, (y_pred - y_mapped)) / n_samples
            self.weights -= self.lr * gradient
    
    # 预测类别（返回原始标签：+1/-1）
    def predict(self, X):
        z = np.dot(X, self.weights)
        y_pred = self.sigmoid(z)
        # 阈值0.5：≥0.5 → 1 → +1；<0.5 → 0 → -1
        y_pred_mapped = np.where(y_pred >= 0.5, 1, 0)
        return y_pred_mapped * 2 - 1
    
    # 预测概率（返回属于+1类的概率）
    def predict_proba(self, X):
        z = np.dot(X, self.weights)
        return self.sigmoid(z)

lr_model = LogisticRegression(learning_rate=0.1, epochs=2000)
lr_model.fit(X_train, y_train)

y_test_pred = lr_model.predict(X_test)          # 测试集预测标签
y_test_proba = lr_model.predict_proba(X_test)   # 测试集属于+1类的概率

# 打印测试集结果示例（前10个样本）
print("===== 测试集前10个样本结果 =====")
for i in range(10):
    print(f"样本{i+1} | 真实标签：{y_test[i]} | 预测标签：{y_test_pred[i]} | +1类概率：{y_test_proba[i]:.4f}")


plt.figure(figsize=(10, 8))


X_original = X[:, :2]
# 区分两类样本
X1_original = X_original[y == 1]
X2_original = X_original[y == -1]

plt.scatter(X1_original[:, 0], X1_original[:, 1], label='+1类', alpha=0.6, s=50)
plt.scatter(X2_original[:, 0], X2_original[:, 1], label='-1类', alpha=0.6, s=50)

# 分类面方程：w1*x1 + w2*x2 + w3*1 = 0 → x2 = (-w1*x1 - w3)/w2
w = lr_model.weights
x1 = np.linspace(X_original[:, 0].min() - 1, X_original[:, 0].max() + 1, 100)
x2 = (-w[0] * x1 - w[2]) / w[1]  # 偏置项是w[2]
plt.plot(x1, x2, 'r-', label='分类面')

plt.xlabel('特征1')
plt.ylabel('特征2')
plt.title('数据集分布与Logistic Regression分类面')
plt.legend()
plt.grid(alpha=0.3)

plt.figure(figsize=(10, 5))
plt.plot(lr_model.loss_history, 'b-')
plt.xlabel('Epoch（迭代次数）')
plt.ylabel('交叉熵损失')
plt.title('损失函数随Epoch的变化曲线')
plt.grid(alpha=0.3)

plt.show()
# 保存数据到文件（可选）
np.save('C:/Users/31838\Desktop\ML\data/X_train.npy', X_train)
np.save('C:/Users/31838\Desktop\ML\data/y_train.npy', y_train)
np.save('C:/Users/31838\Desktop\ML\data/X_test.npy', X_test)
np.save('C:/Users/31838\Desktop\ML\data/y_test.npy', y_test)

# 保存为CSV（方便其他语言读取）
np.savetxt('C:/Users/31838\Desktop\ML\data/X_train.csv', X_train, delimiter=',')
np.savetxt('C:/Users/31838\Desktop\ML\data/y_train.csv', y_train, delimiter=',')