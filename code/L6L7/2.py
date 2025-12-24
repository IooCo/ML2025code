import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from cvxopt import matrix, solvers
import warnings
import os
import pandas as pd
import json
warnings.filterwarnings('ignore')

# 创建保存数据的目录
save_dir = "C:/Users/31838/Desktop/ML/data/L6L7d/2"
os.makedirs(save_dir, exist_ok=True)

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

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

print(f"训练集大小: {X_train.shape[0]}")
print(f"测试集大小: {X_test.shape[0]}")
print("-" * 50)

# 保存原始数据集
print("保存原始数据集...")
np.savetxt(os.path.join(save_dir, "X1.csv"), X1, delimiter=',')
np.savetxt(os.path.join(save_dir, "X2.csv"), X2, delimiter=',')
np.savetxt(os.path.join(save_dir, "y1.csv"), y1, delimiter=',')
np.savetxt(os.path.join(save_dir, "y2.csv"), y2, delimiter=',')
np.savetxt(os.path.join(save_dir, "X.csv"), X, delimiter=',')
np.savetxt(os.path.join(save_dir, "y.csv"), y, delimiter=',')
np.savetxt(os.path.join(save_dir, "X_train.csv"), X_train, delimiter=',')
np.savetxt(os.path.join(save_dir, "X_test.csv"), X_test, delimiter=',')
np.savetxt(os.path.join(save_dir, "y_train.csv"), y_train, delimiter=',')
np.savetxt(os.path.join(save_dir, "y_test.csv"), y_test, delimiter=',')

print(f"数据集已保存到: {save_dir}")

class Kernel:
    @staticmethod
    def linear(x1, x2):
        return np.dot(x1, x2)
    
    @staticmethod
    def polynomial(x1, x2, degree=4):
        return (np.dot(x1, x2) + 1) ** degree
    
    @staticmethod
    def rbf(x1, x2, gamma=0.5):
        return np.exp(-gamma * np.linalg.norm(x1 - x2) ** 2)

class BaseSVM:
    def __init__(self, C=1.0):
        self.C = C
        self.support_vectors = None
        self.support_vector_labels = None
        self.support_vector_indices = None
        self.alpha = None
        
    def predict(self, X):
        raise NotImplementedError
        
    def accuracy(self, X, y):
        y_pred = self.predict(X)
        return np.mean(y_pred == y)
    
    def get_support_vectors(self):
        return self.support_vectors, self.support_vector_indices
    
    def save_results(self, save_path, model_name, X_train, y_train, X_test, y_test):
        """保存模型结果到文件"""
        # 创建模型特定的保存目录
        model_dir = os.path.join(save_path, model_name)
        os.makedirs(model_dir, exist_ok=True)
        
        # 预测结果
        y_train_pred = self.predict(X_train)
        y_test_pred = self.predict(X_test)
        
        # 保存预测结果
        np.savetxt(os.path.join(model_dir, "y_train_pred.csv"), y_train_pred, delimiter=',')
        np.savetxt(os.path.join(model_dir, "y_test_pred.csv"), y_test_pred, delimiter=',')
        
        # 保存支持向量
        if self.support_vectors is not None:
            np.savetxt(os.path.join(model_dir, "support_vectors.csv"), self.support_vectors, delimiter=',')
            np.savetxt(os.path.join(model_dir, "support_vector_indices.csv"), self.support_vector_indices, delimiter=',')
        
        # 计算并保存准确率
        train_acc = self.accuracy(X_train, y_train)
        test_acc = self.accuracy(X_test, y_test)
        
        # 保存模型参数和性能
        results = {
            'model_name': model_name,
            'C': self.C,
            'train_accuracy': float(train_acc),
            'test_accuracy': float(test_acc),
            'n_support_vectors': len(self.support_vectors) if self.support_vectors is not None else 0
        }
        
        # 对于PrimalSVM，保存权重和偏置
        if hasattr(self, 'w'):
            results['w'] = self.w.tolist()
            results['b'] = float(self.b)
            np.savetxt(os.path.join(model_dir, "weights_w.csv"), self.w, delimiter=',')
            np.savetxt(os.path.join(model_dir, "bias_b.csv"), [self.b], delimiter=',')
        
        # 对于对偶SVM，保存alpha值
        if hasattr(self, 'alpha') and self.alpha is not None:
            results['alpha_min'] = float(np.min(self.alpha))
            results['alpha_max'] = float(np.max(self.alpha))
            results['alpha_mean'] = float(np.mean(self.alpha))
            np.savetxt(os.path.join(model_dir, "alpha_values.csv"), self.alpha, delimiter=',')
        
        # 保存结果为JSON文件
        with open(os.path.join(model_dir, "model_results.json"), 'w') as f:
            json.dump(results, f, indent=4)
        
        # 保存为文本文件便于阅读
        with open(os.path.join(model_dir, "results_summary.txt"), 'w') as f:
            f.write(f"模型名称: {model_name}\n")
            f.write(f"正则化参数C: {self.C}\n")
            f.write(f"训练集准确率: {train_acc:.4f}\n")
            f.write(f"测试集准确率: {test_acc:.4f}\n")
            f.write(f"支持向量数量: {len(self.support_vectors) if self.support_vectors is not None else 0}\n")
            if hasattr(self, 'w'):
                f.write(f"权重向量w: {self.w}\n")
                f.write(f"偏置b: {self.b:.4f}\n")
        
        print(f"  {model_name} 结果已保存到: {model_dir}")
        return results


class PrimalSVM(BaseSVM):
    def __init__(self, C=1.0):
        super().__init__(C)
        self.w = None
        self.b = None
        
    def fit(self, X, y):
        n_samples, n_features = X.shape
        
        # 原问题：min 0.5 * ||w||^2 + C * sum(ξ)
        # 约束：y_i(w·x_i + b) >= 1 - ξ_i, ξ_i >= 0
        
        # 使用cvxopt求解QP问题
        # 变量：w1, w2, b, ξ1, ξ2, ..., ξn
        n_vars = n_features + 1 + n_samples
        
        # P矩阵：min 0.5 * x^T * P * x + q^T * x
        P = np.zeros((n_vars, n_vars))
        P[:n_features, :n_features] = np.eye(n_features)  # w部分
        
        # q向量
        q = np.zeros(n_vars)
        q[n_features+1:] = self.C  # ξ部分
        
        # G矩阵：Gx <= h
        # 约束1：y_i(w·x_i + b) >= 1 - ξ_i  =>  -y_i(w·x_i + b) - ξ_i <= -1
        G1 = np.zeros((n_samples, n_vars))
        for i in range(n_samples):
            G1[i, :n_features] = -y[i] * X[i]
            G1[i, n_features] = -y[i]  # b项
            G1[i, n_features+1+i] = -1  # ξ_i项
            
        h1 = -np.ones(n_samples)
        
        # 约束2：ξ_i >= 0  =>  -ξ_i <= 0
        G2 = np.zeros((n_samples, n_vars))
        for i in range(n_samples):
            G2[i, n_features+1+i] = -1
        h2 = np.zeros(n_samples)
        
        # 合并约束
        G = np.vstack([G1, G2])
        h = np.hstack([h1, h2])
        
        # 转换为cvxopt格式
        P = matrix(P, tc='d')
        q = matrix(q, tc='d')
        G = matrix(G, tc='d')
        h = matrix(h, tc='d')
        
        # 求解QP问题
        solvers.options['show_progress'] = False
        solution = solvers.qp(P, q, G, h)
        
        # 提取解
        x_sol = np.array(solution['x']).flatten()
        self.w = x_sol[:n_features]
        self.b = x_sol[n_features]
        xi = x_sol[n_features+1:]
        
        # 计算支持向量（α > 0的点）
        # 对于原问题，支持向量是ξ_i > 0或y_i(w·x_i + b) = 1的点
        margins = y * (np.dot(X, self.w) + self.b)
        self.support_vector_indices = np.where((margins <= 1.0 + 1e-5) & (margins >= 1.0 - 1e-5) | (xi > 1e-5))[0]
        self.support_vectors = X[self.support_vector_indices]
        self.support_vector_labels = y[self.support_vector_indices]
        
        return self
    
    def predict(self, X):
        return np.sign(np.dot(X, self.w) + self.b)


class DualSVM(BaseSVM):
    def __init__(self, C=1.0, kernel='linear'):
        super().__init__(C)
        self.kernel = kernel
        self.X_train = None
        self.y_train = None
        self.b = None
        self.kernel_func = Kernel.linear
        
    def fit(self, X, y):
        self.X_train = X
        self.y_train = y
        n_samples = X.shape[0]
        
        # 对偶问题：max Σα_i - 0.5 ΣΣα_iα_j y_i y_j K(x_i, x_j)
        # 约束：0 <= α_i <= C, Σα_i y_i = 0
        
        # 计算核矩阵
        K = np.zeros((n_samples, n_samples))
        for i in range(n_samples):
            for j in range(n_samples):
                K[i, j] = self.kernel_func(X[i], X[j])
        
        # P矩阵：min 0.5 * α^T * P * α - Σα_i
        P = np.outer(y, y) * K
        P = matrix(P, tc='d')
        
        # q向量
        q = matrix(-np.ones(n_samples), tc='d')
        
        # G矩阵：约束 α_i >= 0 和 α_i <= C
        # α_i >= 0 => -α_i <= 0
        G1 = -np.eye(n_samples)
        h1 = np.zeros(n_samples)
        
        # α_i <= C => α_i <= C
        G2 = np.eye(n_samples)
        h2 = self.C * np.ones(n_samples)
        
        G = matrix(np.vstack([G1, G2]), tc='d')
        h = matrix(np.hstack([h1, h2]), tc='d')
        
        # A矩阵：等式约束 Σα_i y_i = 0
        A = matrix(y.reshape(1, -1), tc='d')
        b = matrix(0.0, tc='d')
        
        # 求解QP问题
        solvers.options['show_progress'] = False
        solution = solvers.qp(P, q, G, h, A, b)
        
        # 提取拉格朗日乘子α
        self.alpha = np.array(solution['x']).flatten()
        
        # 计算支持向量（α > 1e-5的点）
        self.support_vector_indices = np.where(self.alpha > 1e-5)[0]
        self.support_vectors = X[self.support_vector_indices]
        self.support_vector_labels = y[self.support_vector_indices]
        self.alpha_sv = self.alpha[self.support_vector_indices]
        
        # 计算偏置b
        # 选择0 < α < C的支持向量来计算b
        idx = np.where((self.alpha > 1e-5) & (self.alpha < self.C - 1e-5))[0]
        if len(idx) > 0:
            i = idx[0]
            self.b = y[i] - np.sum(self.alpha * y * K[:, i])
        else:
            # 如果没有满足条件的支持向量，使用所有支持向量的平均值
            sv_indices = self.support_vector_indices
            b_vals = []
            for i in sv_indices:
                b_val = y[i] - np.sum(self.alpha * y * K[:, i])
                b_vals.append(b_val)
            self.b = np.mean(b_vals)
        
        return self
    
    def decision_function(self, X):
        n_samples = X.shape[0]
        y_pred = np.zeros(n_samples)
        for i in range(n_samples):
            s = 0
            for alpha_j, y_j, x_j in zip(self.alpha_sv, self.support_vector_labels, self.support_vectors):
                s += alpha_j * y_j * self.kernel_func(X[i], x_j)
            y_pred[i] = s + self.b
        return y_pred
    
    def predict(self, X):
        return np.sign(self.decision_function(X))
    
    def save_results(self, save_path, model_name, X_train, y_train, X_test, y_test):
        """重写保存方法，添加核函数特定信息"""
        results = super().save_results(save_path, model_name, X_train, y_train, X_test, y_test)
        
        # 添加核函数特定信息
        model_dir = os.path.join(save_path, model_name)
        with open(os.path.join(model_dir, "model_results.json"), 'r') as f:
            existing_results = json.load(f)
        
        existing_results['kernel'] = self.kernel
        
        with open(os.path.join(model_dir, "model_results.json"), 'w') as f:
            json.dump(existing_results, f, indent=4)
        
        return results


class KernelSVM(DualSVM):
    def __init__(self, C=1.0, kernel='rbf', degree=4, gamma=0.5):
        super().__init__(C, kernel)
        self.degree = degree
        self.gamma = gamma
        
        if kernel == 'poly':
            self.kernel_func = lambda x1, x2: Kernel.polynomial(x1, x2, degree)
        elif kernel == 'rbf':
            self.kernel_func = lambda x1, x2: Kernel.rbf(x1, x2, gamma)
        else:
            self.kernel_func = Kernel.linear
    
    def save_results(self, save_path, model_name, X_train, y_train, X_test, y_test):
        """重写保存方法，添加核函数参数"""
        results = super().save_results(save_path, model_name, X_train, y_train, X_test, y_test)
        
        # 添加核函数特定参数
        model_dir = os.path.join(save_path, model_name)
        with open(os.path.join(model_dir, "model_results.json"), 'r') as f:
            existing_results = json.load(f)
        
        existing_results['kernel'] = self.kernel
        if self.kernel == 'poly':
            existing_results['degree'] = self.degree
        elif self.kernel == 'rbf':
            existing_results['gamma'] = self.gamma
        
        with open(os.path.join(model_dir, "model_results.json"), 'w') as f:
            json.dump(existing_results, f, indent=4)
        
        # 更新文本摘要
        with open(os.path.join(model_dir, "results_summary.txt"), 'a') as f:
            f.write(f"核函数类型: {self.kernel}\n")
            if self.kernel == 'poly':
                f.write(f"多项式次数: {self.degree}\n")
            elif self.kernel == 'rbf':
                f.write(f"高斯核参数γ: {self.gamma}\n")
        
        return results


def train_and_evaluate(models, model_names, X_train, y_train, X_test, y_test, save_dir):
    results = []
    
    for model, name in zip(models, model_names):
        print(f"\n{'='*60}")
        print(f"训练 {name}")
        print('='*60)
        
        # 训练模型
        model.fit(X_train, y_train)
        
        # 预测
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # 计算准确率
        train_acc = np.mean(y_train_pred == y_train)
        test_acc = np.mean(y_test_pred == y_test)
        
        # 获取支持向量
        if hasattr(model, 'get_support_vectors'):
            support_vectors, support_indices = model.get_support_vectors()
            n_sv = len(support_vectors)
        else:
            n_sv = len(model.support_vector_indices) if hasattr(model, 'support_vector_indices') else 'N/A'
        
        print(f"训练集准确率: {train_acc:.4f}")
        print(f"测试集准确率: {test_acc:.4f}")
        print(f"支持向量数量: {n_sv}")
        
        if hasattr(model, 'support_vector_indices') and model.support_vector_indices is not None:
            print(f"支持向量索引示例: {model.support_vector_indices[:5]}")
        
        # 保存模型结果
        model_results = model.save_results(save_dir, name, X_train, y_train, X_test, y_test)
        
        results.append({
            'name': name,
            'model': model,
            'train_acc': train_acc,
            'test_acc': test_acc,
            'n_sv': n_sv,
            'results': model_results
        })
    
    return results


def visualize_svm(model, X, y, title, is_primal=False):
    """
    可视化SVM决策边界、间隔面和支持向量
    """
    # 创建网格
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                         np.linspace(y_min, y_max, 200))
    
    # 预测网格点
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    # 获取决策函数值（如果可用）
    if hasattr(model, 'decision_function'):
        Z_dec = model.decision_function(np.c_[xx.ravel(), yy.ravel()])
        Z_dec = Z_dec.reshape(xx.shape)
    
    plt.figure(figsize=(12, 10))
    
    # 绘制决策区域
    plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)
    
    # 绘制决策边界和间隔面
    if hasattr(model, 'decision_function'):
        plt.contour(xx, yy, Z_dec, colors='k', levels=[-1, 0, 1], 
                    alpha=0.8, linestyles=['--', '-', '--'], linewidths=[2, 3, 2])
        plt.contour(xx, yy, Z_dec, colors='gray', levels=[-2, 2], 
                    alpha=0.3, linestyles=[':', ':'])
    else:
        plt.contour(xx, yy, Z, colors='k', levels=[0], alpha=0.8, linewidths=2)
    
    # 绘制所有数据点
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.coolwarm, 
                edgecolors='k', alpha=0.7, s=50, label='数据点')
    
    # 绘制支持向量
    if hasattr(model, 'support_vectors') and model.support_vectors is not None:
        plt.scatter(model.support_vectors[:, 0], model.support_vectors[:, 1],
                    s=150, facecolors='none', edgecolors='yellow', 
                    linewidths=2.5, label='支持向量')
    
    # 对于对偶SVM，标记边界上的非支持向量
    if hasattr(model, 'decision_function') and hasattr(model, 'support_vector_indices'):
        decision_values = model.decision_function(X)
        
        # 找到决策函数值接近0但不在支持向量中的点
        boundary_threshold = 0.1
        boundary_points = np.where(np.abs(decision_values) < boundary_threshold)[0]
        non_sv_boundary = [i for i in boundary_points if i not in model.support_vector_indices]
        
        if len(non_sv_boundary) > 0:
            plt.scatter(X[non_sv_boundary, 0], X[non_sv_boundary, 1],
                       s=100, facecolors='none', edgecolors='green',
                       linewidths=2, marker='s', label='边界附近非支持向量')
            print(f"  发现 {len(non_sv_boundary)} 个边界上的非支持向量")
    
    plt.xlabel('特征 1', fontsize=12)
    plt.ylabel('特征 2', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    plt.tight_layout()
    
    # 保存可视化图像
    # 清理文件名中的特殊字符
    safe_title = title.replace(':', '').replace(',', '').replace(' ', '_')
    image_path = os.path.join(save_dir, f"{safe_title}.png")
    plt.savefig(image_path, dpi=150, bbox_inches='tight')
    print(f"  可视化图像已保存: {image_path}")
    plt.show()


def main():
    print("开始SVM算法实现...")
    print(f"训练集大小: {X_train.shape[0]}, 测试集大小: {X_test.shape[0]}")
    print(f"数据保存路径: {save_dir}")
    print("-" * 60)
    
    # 创建模型
    primal_svm = PrimalSVM(C=1.0)
    dual_svm = DualSVM(C=1.0, kernel='linear')
    kernel_poly_svm = KernelSVM(C=1.0, kernel='poly', degree=4)
    kernel_rbf_svm = KernelSVM(C=1.0, kernel='rbf', gamma=0.5)
    
    models = [primal_svm, dual_svm, kernel_poly_svm, kernel_rbf_svm]
    model_names = ['Primal-SVM', 'Dual-SVM', 'Kernel-SVM_poly', 'Kernel-SVM_rbf']
    
    # 训练和评估所有模型
    results = train_and_evaluate(models, model_names, X_train, y_train, X_test, y_test, save_dir)
    
    # 可视化结果
    print("\n" + "="*60)
    print("可视化结果")
    print("="*60)
    
    for result in results:
        print(f"\n可视化 {result['name']}:")
        visualize_svm(result['model'], X_train, y_train, result['name'])
    
    # 输出总结
    print("\n" + "="*60)
    print("性能总结")
    print("="*60)
    print(f"{'算法':<30} {'训练准确率':<12} {'测试准确率':<12} {'支持向量数':<12}")
    print("-" * 70)
    
    summary_data = []
    for result in results:
        print(f"{result['name']:<30} {result['train_acc']:<12.4f} {result['test_acc']:<12.4f} {result['n_sv']:<12}")
        summary_data.append([result['name'], result['train_acc'], result['test_acc'], result['n_sv']])
    
    # 保存性能总结到CSV文件
    summary_df = pd.DataFrame(summary_data, columns=['算法', '训练准确率', '测试准确率', '支持向量数'])
    summary_csv_path = os.path.join(save_dir, "performance_summary.csv")
    summary_df.to_csv(summary_csv_path, index=False)
    print(f"\n性能总结已保存到: {summary_csv_path}")
    
    # 保存详细性能总结到文本文件
    with open(os.path.join(save_dir, "detailed_summary.txt"), 'w') as f:
        f.write("SVM算法性能详细总结\n")
        f.write("="*60 + "\n")
        f.write(f"数据集信息:\n")
        f.write(f"  每类样本数: {n_samples}\n")
        f.write(f"  训练集大小: {X_train.shape[0]}\n")
        f.write(f"  测试集大小: {X_test.shape[0]}\n")
        f.write(f"  数据分布: X1 ~ N({m1}, I), X2 ~ N({m2}, I)\n")
        f.write("\n")
        f.write("各算法性能:\n")
        f.write("-"*60 + "\n")
        for result in results:
            f.write(f"\n{result['name']}:\n")
            f.write(f"  训练准确率: {result['train_acc']:.4f}\n")
            f.write(f"  测试准确率: {result['test_acc']:.4f}\n")
            f.write(f"  支持向量数: {result['n_sv']}\n")
            model = result['model']
            if hasattr(model, 'C'):
                f.write(f"  正则化参数C: {model.C}\n")
            if hasattr(model, 'kernel'):
                f.write(f"  核函数: {model.kernel}\n")
                if hasattr(model, 'degree'):
                    f.write(f"  多项式次数: {model.degree}\n")
                if hasattr(model, 'gamma'):
                    f.write(f"  高斯核参数γ: {model.gamma}\n")
    
    print(f"详细总结已保存到: {os.path.join(save_dir, 'detailed_summary.txt')}")
    
    # 分析支持向量
    print("\n" + "="*60)
    print("支持向量分析")
    print("="*60)
    
    sv_analysis = []
    for result in results:
        if result['name'] != 'Primal-SVM':
            model = result['model']
            if hasattr(model, 'alpha'):
                print(f"\n{result['name']}:")
                alpha_min = model.alpha.min()
                alpha_max = model.alpha.max()
                n_alpha_gt_zero = np.sum(model.alpha > 1e-5)
                n_alpha_lt_C = np.sum((model.alpha > 1e-5) & (model.alpha < model.C - 1e-5))
                boundary_sv = np.sum(model.alpha > model.C - 0.01)
                
                print(f"  α值范围: [{alpha_min:.6f}, {alpha_max:.6f}]")
                print(f"  α>0的数量: {n_alpha_gt_zero}")
                print(f"  0<α<C的数量: {n_alpha_lt_C}")
                
                if boundary_sv > 0:
                    print(f"  边界支持向量（α≈C）数量: {boundary_sv}")
                
                # 保存支持向量分析
                sv_analysis.append({
                    'model': result['name'],
                    'alpha_min': alpha_min,
                    'alpha_max': alpha_max,
                    'alpha_mean': float(np.mean(model.alpha)),
                    'n_alpha_gt_zero': int(n_alpha_gt_zero),
                    'n_alpha_lt_C': int(n_alpha_lt_C),
                    'boundary_sv': int(boundary_sv)
                })
    
    # 保存支持向量分析
    if sv_analysis:
        sv_df = pd.DataFrame(sv_analysis)
        sv_csv_path = os.path.join(save_dir, "support_vector_analysis.csv")
        sv_df.to_csv(sv_csv_path, index=False)
        print(f"\n支持向量分析已保存到: {sv_csv_path}")
    
    # 检查边界上的非支持向量
    print("\n" + "="*60)
    print("边界非支持向量检查")
    print("="*60)
    
    boundary_analysis = []
    for result in results:
        model = result['model']
        if hasattr(model, 'decision_function') and hasattr(model, 'support_vector_indices'):
            decision_values = model.decision_function(X_train)
            boundary_mask = np.abs(decision_values) < 0.1
            sv_mask = np.zeros_like(decision_values, dtype=bool)
            if model.support_vector_indices is not None:
                sv_mask[model.support_vector_indices] = True
            
            boundary_non_sv = np.sum(boundary_mask & ~sv_mask)
            if boundary_non_sv > 0:
                print(f"{result['name']}: 发现 {boundary_non_sv} 个边界上的非支持向量")
                boundary_analysis.append({
                    'model': result['name'],
                    'boundary_non_sv': int(boundary_non_sv),
                    'boundary_threshold': 0.1
                })
            else:
                print(f"{result['name']}: 未发现边界上的非支持向量")
                boundary_analysis.append({
                    'model': result['name'],
                    'boundary_non_sv': 0,
                    'boundary_threshold': 0.1
                })
    
    # 保存边界非支持向量分析
    if boundary_analysis:
        boundary_df = pd.DataFrame(boundary_analysis)
        boundary_csv_path = os.path.join(save_dir, "boundary_analysis.csv")
        boundary_df.to_csv(boundary_csv_path, index=False)
        print(f"\n边界非支持向量分析已保存到: {boundary_csv_path}")
    
    # 保存实验配置
    config = {
        'random_seed': 42,
        'n_samples_per_class': n_samples,
        'm1': m1.tolist(),
        'm2': m2.tolist(),
        'covariance_matrix': 'I (2x2 identity)',
        'test_size': 0.3,
        'train_size': X_train.shape[0],
        'test_size_actual': X_test.shape[0],
        'save_directory': save_dir,
        'models': model_names
    }
    
    with open(os.path.join(save_dir, "experiment_config.json"), 'w') as f:
        json.dump(config, f, indent=4)
    
    print(f"\n实验配置已保存到: {os.path.join(save_dir, 'experiment_config.json')}")
    
    # 最后输出所有保存文件的列表
    print("\n" + "="*60)
    print("保存的文件列表")
    print("="*60)
    
    for root, dirs, files in os.walk(save_dir):
        level = root.replace(save_dir, '').count(os.sep)
        indent = ' ' * 2 * level
        print(f"{indent}{os.path.basename(root)}/")
        subindent = ' ' * 2 * (level + 1)
        for file in files:
            print(f"{subindent}{file}")


if __name__ == "__main__":
    main()