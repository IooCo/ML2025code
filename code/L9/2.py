import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from sklearn.metrics import accuracy_score
import time  # 用于统计训练时间

# 全局设置（提升图表质量和中文显示）
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 100
plt.rcParams['figure.figsize'] = (12, 6)

# 确保TensorFlow仅在需要时占用显存（避免显存溢出）
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)


# ====================== 1. 数据加载与预处理 ======================
def load_mnist(flatten=True, normalize=True):
    """
    加载MNIST数据集并预处理
    改进：
    1. 增加参数控制展平和归一化
    2. 验证数据完整性
    3. 输出数据统计信息
    """
    # 加载数据集（TensorFlow内置MNIST，保证数据完整性）
    (X_train, y_train), (X_test, y_test) = mnist.load_data()

    # 验证数据维度
    assert X_train.shape == (60000, 28, 28), "训练集图像维度错误"
    assert X_test.shape == (10000, 28, 28), "测试集图像维度错误"
    assert y_train.shape == (60000,), "训练集标签维度错误"
    assert y_test.shape == (10000,), "测试集标签维度错误"

    # 展平：28×28 → 784维向量
    if flatten:
        X_train = X_train.reshape(-1, 28 * 28).astype(np.float32)
        X_test = X_test.reshape(-1, 28 * 28).astype(np.float32)

    # 归一化：0-255 → 0-1（提升训练稳定性）
    if normalize:
        X_train = X_train / 255.0
        X_test = X_test / 255.0

    # 转换标签为整数（0-9）
    y_train = y_train.astype(np.int32)
    y_test = y_test.astype(np.int32)

    # 输出数据集详细信息
    print(f"{'=' * 60}")
    print(f"MNIST数据集加载完成")
    print(f"{'=' * 60}")
    print(f"训练集：{X_train.shape[0]} 样本，特征维度 {X_train.shape[1] if flatten else (28, 28)}")
    print(f"测试集：{X_test.shape[0]} 样本，特征维度 {X_test.shape[1] if flatten else (28, 28)}")
    print(f"类别数：{len(np.unique(y_train))} (0-9数字)")
    print(f"像素值范围：训练集 [{X_train.min():.4f}, {X_train.max():.4f}]")
    print(f"{'=' * 60}")

    return X_train, X_test, y_train, y_test


# ====================== 2. Softmax分类器实现（优化版） ======================
class SoftmaxClassifierMNIST:
    """
    Softmax分类器针对MNIST的优化实现
    改进：
    1. 向量化计算提升批量处理效率
    2. 详细的训练过程记录（每batch的损失/准确率）
    3. 支持学习率固定（严格遵循题目要求）
    4. 权重初始化严格符合题目要求（均值0、标准差0.01的正态分布）
    """

    def __init__(self, input_dim=784, n_classes=10, lr=0.1, reg=0.001):
        self.input_dim = input_dim  # 输入维度（784）
        self.n_classes = n_classes  # 类别数（10）
        self.lr = lr  # 学习率（题目未要求衰减，固定值）
        self.reg = reg  # L2正则化系数

        # 权重初始化：严格遵循题目要求（均值0、标准差0.01的正态分布）
        np.random.seed(42)  # 固定随机种子，保证可复现
        self.W = np.random.normal(loc=0.0, scale=0.01, size=(input_dim, n_classes))
        self.b = np.zeros(n_classes, dtype=np.float32)  # 偏置初始化为0

        # 训练过程记录（按epoch存储）
        self.train_loss_per_epoch = []  # 每个epoch的平均损失
        self.train_acc_per_epoch = []  # 每个epoch的训练集准确率
        self.test_acc_per_epoch = []  # 每个epoch的测试集准确率
        self.train_time = 0.0  # 总训练时间

    def _softmax(self, z):
        """
        稳定的Softmax实现（防止数值溢出）
        改进：使用向量化计算，提升大规模数据处理效率
        """
        # z: (n_samples, n_classes)
        z_max = np.max(z, axis=1, keepdims=True)  # 按样本取最大值
        exp_z = np.exp(z - z_max)  # 减去最大值避免溢出
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def _cross_entropy_loss(self, y_pred, y_true_onehot):
        """
        交叉熵损失 + L2正则化
        改进：向量化计算，减少循环
        """
        n_samples = y_pred.shape[0]
        # 交叉熵损失（加小常数避免log(0)）
        ce_loss = -np.sum(y_true_onehot * np.log(y_pred + 1e-8)) / n_samples
        # L2正则化损失（仅对权重W，偏置b不参与正则化）
        reg_loss = 0.5 * self.reg * np.sum(self.W ** 2)
        return ce_loss + reg_loss

    def _one_hot_encode(self, y):
        """
        快速的one-hot编码实现
        改进：使用numpy高级索引，提升效率
        """
        n_samples = y.shape[0]
        one_hot = np.zeros((n_samples, self.n_classes), dtype=np.float32)
        one_hot[np.arange(n_samples), y] = 1.0
        return one_hot

    def predict(self, X, return_proba=False):
        """
        预测函数
        return_proba: 是否返回类别概率
        改进：批量预测，提升效率
        """
        # 前向传播
        z = np.dot(X, self.W) + self.b  # (n_samples, n_classes)
        y_pred_proba = self._softmax(z)

        # 预测类别
        y_pred = np.argmax(y_pred_proba, axis=1)

        if return_proba:
            return y_pred, y_pred_proba
        else:
            return y_pred

    def evaluate_accuracy(self, X, y):
        """
        评估准确率
        改进：批量计算，减少函数调用开销
        """
        y_pred = self.predict(X)
        return np.mean(y_pred == y)

    def fit(self, X_train, y_train, X_test, y_test, batch_size=256, epochs=10):
        """
        训练Softmax分类器（严格遵循题目要求：batch_size=256，epochs=10）
        改进：
        1. 统计训练时间
        2. 每epoch完整评估训练集和测试集
        3. 向量化批量处理，提升效率
        """
        n_samples = X_train.shape[0]
        y_train_onehot = self._one_hot_encode(y_train)

        print(f"\n开始训练Softmax分类器：")
        print(f"学习率={self.lr}, 正则化系数={self.reg}")
        print(f"Batch Size={batch_size}, Epochs={epochs}")
        print(f"权重初始化：均值0、标准差0.01的正态分布")
        print(f"{'=' * 60}")

        # 记录训练开始时间
        start_time = time.time()

        for epoch in range(epochs):
            # 1. 打乱训练数据（每轮epoch打乱一次，保证随机梯度下降的随机性）
            indices = np.random.permutation(n_samples)
            X_shuffled = X_train[indices]
            y_shuffled_onehot = y_train_onehot[indices]

            # 2. 小批量梯度下降
            epoch_loss = 0.0
            batch_count = 0

            for i in range(0, n_samples, batch_size):
                # 取当前batch（处理最后一个batch可能不足的情况）
                end_idx = min(i + batch_size, n_samples)
                X_batch = X_shuffled[i:end_idx]
                y_batch_onehot = y_shuffled_onehot[i:end_idx]
                batch_size_current = X_batch.shape[0]

                # 前向传播
                z = np.dot(X_batch, self.W) + self.b
                y_pred = self._softmax(z)

                # 计算梯度
                error = y_pred - y_batch_onehot  # (batch_size, n_classes)
                dw = (np.dot(X_batch.T, error) / batch_size_current) + self.reg * self.W
                db = np.sum(error, axis=0) / batch_size_current

                # 更新参数（梯度下降）
                self.W -= self.lr * dw
                self.b -= self.lr * db

                # 累加损失
                batch_loss = self._cross_entropy_loss(y_pred, y_batch_onehot)
                epoch_loss += batch_loss * batch_size_current
                batch_count += 1

            # 3. 计算本轮epoch的平均损失
            avg_epoch_loss = epoch_loss / n_samples
            self.train_loss_per_epoch.append(avg_epoch_loss)

            # 4. 评估训练集和测试集准确率（每epoch一次，保证效率）
            train_acc = self.evaluate_accuracy(X_train, y_train)
            test_acc = self.evaluate_accuracy(X_test, y_test)
            self.train_acc_per_epoch.append(train_acc)
            self.test_acc_per_epoch.append(test_acc)

            # 5. 打印本轮训练结果
            print(
                f"Epoch {epoch + 1:2d}/{epochs} | 损失: {avg_epoch_loss:.4f} | 训练集准确率: {train_acc:.4f} | 测试集准确率: {test_acc:.4f}")

        # 记录总训练时间
        self.train_time = time.time() - start_time
        print(f"{'=' * 60}")
        print(f"训练完成！总训练时间：{self.train_time:.2f} 秒")
        print(f"{'=' * 60}")

        return self

    def plot_training_curves(self):
        """
        绘制训练曲线：损失函数、训练集准确率、测试集准确率
        改进：
        1. 更美观的图表样式
        2. 标注关键数值
        3. 单图多子图布局，便于对比
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        epochs = range(1, len(self.train_loss_per_epoch) + 1)

        # 子图1：损失函数曲线
        ax1.plot(epochs, self.train_loss_per_epoch, 'b-', linewidth=2, marker='o', markersize=4)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('交叉熵损失', fontsize=12)
        ax1.set_title('训练损失函数变化曲线', fontsize=14)
        ax1.grid(True, alpha=0.3)
        ax1.set_xticks(epochs)  # 显示每个epoch的刻度

        # 子图2：准确率曲线
        ax2.plot(epochs, self.train_acc_per_epoch, 'r-', linewidth=2, marker='s', markersize=4, label='训练集准确率')
        ax2.plot(epochs, self.test_acc_per_epoch, 'g-', linewidth=2, marker='^', markersize=4, label='测试集准确率')
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('准确率', fontsize=12)
        ax2.set_title('训练集与测试集准确率变化曲线', fontsize=14)
        ax2.legend(fontsize=12)
        ax2.grid(True, alpha=0.3)
        ax2.set_xticks(epochs)
        ax2.set_ylim(0.8, 1.0)  # 聚焦高准确率区间

        # 标注最终准确率
        final_train_acc = self.train_acc_per_epoch[-1]
        final_test_acc = self.test_acc_per_epoch[-1]
        ax2.annotate(f'最终训练准确率：{final_train_acc:.4f}',
                     xy=(epochs[-1], final_train_acc),
                     xytext=(epochs[-1] - 2, final_train_acc - 0.02),
                     arrowprops=dict(arrowstyle='->', color='red'))
        ax2.annotate(f'最终测试准确率：{final_test_acc:.4f}',
                     xy=(epochs[-1], final_test_acc),
                     xytext=(epochs[-1] - 2, final_test_acc - 0.04),
                     arrowprops=dict(arrowstyle='->', color='green'))

        plt.tight_layout()
        plt.savefig('mnist_softmax_training_curves.png', dpi=150, bbox_inches='tight')
        plt.show()

    def visualize_random_samples(self, X_test, y_test, n_samples=10):
        """
        随机抽取测试集样本并可视化分类结果
        改进：
        1. 更清晰的标注（正确/错误用不同颜色）
        2. 显示预测概率的最大值（置信度）
        3. 更美观的布局
        """
        # 随机选10个样本（固定随机种子，便于复现）
        np.random.seed(42)
        indices = np.random.choice(X_test.shape[0], n_samples, replace=False)
        X_samples = X_test[indices]
        y_true = y_test[indices]
        y_pred, y_proba = self.predict(X_samples, return_proba=True)

        # 绘制可视化图
        fig, axes = plt.subplots(2, 5, figsize=(15, 7))
        axes = axes.flatten()

        for i, ax in enumerate(axes):
            # 还原为28×28图像
            img = X_samples[i].reshape(28, 28)
            ax.imshow(img, cmap='gray')

            # 计算置信度（预测类别的概率）
            confidence = y_proba[i, y_pred[i]]

            # 标注真实标签、预测标签和置信度
            if y_true[i] == y_pred[i]:
                title_text = f"真实: {y_true[i]}\n预测: {y_pred[i]}\n置信度: {confidence:.3f}"
                color = 'green'
            else:
                title_text = f"真实: {y_true[i]}\n预测: {y_pred[i]}\n置信度: {confidence:.3f}"
                color = 'red'

            ax.set_title(title_text, color=color, fontsize=10)
            ax.axis('off')

        plt.suptitle('MNIST测试集随机10个样本分类结果', fontsize=16)
        plt.tight_layout()
        plt.savefig('mnist_softmax_sample_predictions.png', dpi=150, bbox_inches='tight')
        plt.show()


# ====================== 3. 主实验流程 ======================
def main():
    """
    主实验流程（严格遵循题目要求）
    1. 加载MNIST数据集
    2. 初始化Softmax分类器（权重按要求初始化）
    3. 训练（batch_size=256，epochs=10）
    4. 统计测试集分类精度
    5. 绘制训练曲线
    6. 可视化随机测试样本
    """
    # 步骤1：加载并预处理MNIST
    X_train, X_test, y_train, y_test = load_mnist()

    # 步骤2：初始化Softmax分类器（严格按题目要求）
    softmax_clf = SoftmaxClassifierMNIST(
        input_dim=784,
        n_classes=10,
        lr=0.1,  # 学习率（题目未指定，使用合理值）
        reg=0.001  # 正则化系数（防止过拟合）
    )

    # 步骤3：训练分类器（严格按题目要求：batch_size=256，epochs=10）
    softmax_clf.fit(
        X_train, y_train,
        X_test, y_test,
        batch_size=256,
        epochs=10
    )

    # 步骤4：打印最终测试集分类精度（题目核心要求）
    final_test_acc = softmax_clf.evaluate_accuracy(X_test, y_test)
    correct_samples = int(final_test_acc * X_test.shape[0])
    total_samples = X_test.shape[0]
    print(f"\n{'=' * 60}")
    print(f"最终测试集分类精度统计：")
    print(f"正确分类样本数：{correct_samples} / {total_samples}")
    print(f"分类精度：{final_test_acc:.4f} ({final_test_acc * 100:.2f}%)")
    print(f"{'=' * 60}")

    # 步骤5：绘制训练曲线（题目要求）
    softmax_clf.plot_training_curves()

    # 步骤6：可视化随机测试样本（题目要求）
    softmax_clf.visualize_random_samples(X_test, y_test, n_samples=10)


# ====================== 执行主程序 ======================
if __name__ == "__main__":
    main()