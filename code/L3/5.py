import numpy as np
import matplotlib.pyplot as plt
import csv
import os

def f(x):
    return x * np.cos(0.25 * np.pi * x)

def grad_f(x):  
    return np.cos(0.25 * np.pi * x) - 0.25 * np.pi * x * np.sin(0.25 * np.pi * x)

def gradient_descent(x_init, lr, epochs):
    """梯度下降（GD）"""
    x_history = [x_init]
    f_history = [f(x_init)]
    x = x_init
    for _ in range(epochs):
        grad = grad_f(x)
        x -= lr * grad
        x_history.append(x)
        f_history.append(f(x))
    return np.array(x_history), np.array(f_history)

def stochastic_gradient_descent(x_init, lr, epochs):
    """随机梯度下降（SGD）"""
    x_history = [x_init]
    f_history = [f(x_init)]
    x = x_init
    np.random.seed(42)  # 固定随机种子保证可复现
    for _ in range(epochs):
        grad = grad_f(x) + np.random.normal(0, 0.01)  # 加入微小随机噪声模拟SGD
        x -= lr * grad
        x_history.append(x)
        f_history.append(f(x))
    return np.array(x_history), np.array(f_history)

def adagrad(x_init, lr, epochs, eps=1e-6):
    """Adagrad"""
    x_history = [x_init]
    f_history = [f(x_init)]
    x = x_init
    G = 0  # 累计梯度平方和
    for _ in range(epochs):
        grad = grad_f(x)
        G += grad **2
        x -= lr * grad / (np.sqrt(G) + eps)
        x_history.append(x)
        f_history.append(f(x))
    return np.array(x_history), np.array(f_history)

def rmsprop(x_init, lr, epochs, alpha=0.9, eps=1e-6):
    """RMSProp"""
    x_history = [x_init]
    f_history = [f(x_init)]
    x = x_init
    E_g2 = 0  # 梯度平方的指数移动平均
    for _ in range(epochs):
        grad = grad_f(x)
        E_g2 = alpha * E_g2 + (1 - alpha) * grad** 2
        x -= lr * grad / (np.sqrt(E_g2) + eps)
        x_history.append(x)
        f_history.append(f(x))
    return np.array(x_history), np.array(f_history)

def momentum(x_init, lr, epochs, lam=0.9):
    """动量法（Momentum）"""
    x_history = [x_init]
    f_history = [f(x_init)]
    x = x_init
    v = 0  # 速度项
    for _ in range(epochs):
        grad = grad_f(x)
        v = lam * v - lr * grad
        x += v
        x_history.append(x)
        f_history.append(f(x))
    return np.array(x_history), np.array(f_history)

def adam(x_init, lr, epochs, beta1=0.9, beta2=0.999, eps=1e-6):
    """Adam"""
    x_history = [x_init]
    f_history = [f(x_init)]
    x = x_init
    m = 0  # 一阶矩（梯度的指数移动平均）
    v = 0  # 二阶矩（梯度平方的指数移动平均）
    t = 0  # 迭代次数
    for _ in range(epochs):
        t += 1
        grad = grad_f(x)
        # 更新一阶矩和二阶矩
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * grad **2
        # 偏差修正
        m_hat = m / (1 - beta1** t)
        v_hat = v / (1 - beta2** t)
        # 更新x
        x -= lr * m_hat / (np.sqrt(v_hat) + eps)
        x_history.append(x)
        f_history.append(f(x))
    return np.array(x_history), np.array(f_history)

def save_optimization_data(params_list, save_dir, exp_name):
    """
    保存优化算法的迭代数据到CSV文件
    参数:
        params_list: 包含(算法名, x历史, f历史)的列表
        save_dir: 保存目录
        exp_name: 实验名称（用于文件名）
    """
    # 创建保存目录（如果不存在）
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # 1. 保存汇总数据（所有算法在同一文件）
    summary_path = os.path.join(save_dir, f"{exp_name}_summary.csv")
    with open(summary_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        # 写入表头
        headers = ["Iteration"]
        for name, _, _ in params_list:
            headers.extend([f"{name}_x", f"{name}_f(x)"])
        writer.writerow(headers)
        
        # 写入迭代数据
        max_iter = max(len(x_hist) for _, x_hist, _ in params_list)
        for i in range(max_iter):
            row = [i]
            for name, x_hist, f_hist in params_list:
                x_val = x_hist[i] if i < len(x_hist) else ""
                f_val = f_hist[i] if i < len(f_hist) else ""
                row.extend([x_val, f_val])
            writer.writerow(row)
    
    # 2. 为每个算法单独保存数据
    for name, x_hist, f_hist in params_list:
        single_path = os.path.join(save_dir, f"{exp_name}_{name}.csv")
        with open(single_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["Iteration", "x_value", "f(x)_value"])
            for idx, (x, fx) in enumerate(zip(x_hist, f_hist)):
                writer.writerow([idx, x, fx])
    
    print(f"✅ 实验[{exp_name}]数据已保存至: {save_dir}")

def plot_optimization_process(params_list, title, save_name):
    
    # 绘制目标函数曲线
    x_range = np.linspace(-6, 6, 1000)
    f_range = f(x_range)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
 
    ax1.plot(x_range, f_range, 'gray', alpha=0.5, label='f(x) curve')
    colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown']
    markers = ['o', 's', '^', 'D', 'v', '*']
    for i, (name, x_hist, f_hist) in enumerate(params_list):
        ax1.plot(x_hist, f_hist, color=colors[i], marker=markers[i], 
                 markersize=6, label=name, linewidth=2, alpha=0.8)
        ax1.text(x_hist[0], f_hist[0], f'init', fontsize=8, color=colors[i])
        ax1.text(x_hist[-1], f_hist[-1], f'final', fontsize=8, color=colors[i])
    ax1.set_xlabel('x')
    ax1.set_ylabel('f(x)')
    ax1.set_title(f'x & f(x) Iteration Process - {title}')
    ax1.legend()
    ax1.grid(alpha=0.3)
    

    for i, (name, x_hist, f_hist) in enumerate(params_list):
        ax2.plot(range(len(x_hist)), x_hist, color=colors[i], marker=markers[i], 
                 markersize=4, label=name, linewidth=2, alpha=0.8)
    ax2.set_xlabel('Iteration')
    ax2.set_ylabel('x value')
    ax2.set_title(f'x Change with Iterations - {title}')
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    # 图片也保存到指定目录
    save_dir = r'C:\Users\31838\Desktop\ML\data\L3d\5'
    plt.savefig(os.path.join(save_dir, f'{save_name}.png'), dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    # 基础参数
    x_init = -4  # 初始值
    lr = 0.4     # 学习率
    eps = 1e-6   # 防止分母为0的最小量
    alpha_rmsprop = 0.9  # RMSProp的alpha
    lam_momentum = 0.9   # Momentum的lambda
    beta1_adam = 0.9     # Adam的beta1
    beta2_adam = 0.999   # Adam的beta2
    
    # 定义数据保存根目录
    SAVE_ROOT_DIR = r'C:\Users\31838\Desktop\ML\data\L3d\5'
    
    epochs1 = 10
    print(f"===== 实验1：迭代{epochs1}次，Adam beta1={beta1_adam} =====")
    # 运行所有算法
    gd_x, gd_f = gradient_descent(x_init, lr, epochs1)
    sgd_x, sgd_f = stochastic_gradient_descent(x_init, lr, epochs1)
    adagrad_x, adagrad_f = adagrad(x_init, lr, epochs1, eps)
    rmsprop_x, rmsprop_f = rmsprop(x_init, lr, epochs1, alpha_rmsprop, eps)
    momentum_x, momentum_f = momentum(x_init, lr, epochs1, lam_momentum)
    adam_x, adam_f = adam(x_init, lr, epochs1, beta1_adam, beta2_adam, eps)
    
    # 整理结果
    params1 = [
        ('GD', gd_x, gd_f),
        ('SGD', sgd_x, sgd_f),
        ('Adagrad', adagrad_x, adagrad_f),
        ('RMSProp', rmsprop_x, rmsprop_f),
        ('Momentum', momentum_x, momentum_f),
        ('Adam (beta1=0.9)', adam_x, adam_f)
    ]
    # 可视化
    plot_optimization_process(params1, f'Epochs={epochs1}, Adam beta1=0.9', 'exp1_epoch10_adam0.9')
    # 保存实验1数据
    save_optimization_data(params1, SAVE_ROOT_DIR, f'exp1_epoch{epochs1}_adam0.9')
    
    
    epochs2 = 50
    beta1_adam_new = 0.99
    print(f"\n===== 实验2：迭代{epochs2}次，Adam beta1={beta1_adam_new} =====")
    # 重新运行所有算法
    gd_x2, gd_f2 = gradient_descent(x_init, lr, epochs2)
    sgd_x2, sgd_f2 = stochastic_gradient_descent(x_init, lr, epochs2)
    adagrad_x2, adagrad_f2 = adagrad(x_init, lr, epochs2, eps)
    rmsprop_x2, rmsprop_f2 = rmsprop(x_init, lr, epochs2, alpha_rmsprop, eps)
    momentum_x2, momentum_f2 = momentum(x_init, lr, epochs2, lam_momentum)
    adam_x2, adam_f2 = adam(x_init, lr, epochs2, beta1_adam_new, beta2_adam, eps)
    
    # 整理结果
    params2 = [
        ('GD', gd_x2, gd_f2),
        ('SGD', sgd_x2, sgd_f2),
        ('Adagrad', adagrad_x2, adagrad_f2),
        ('RMSProp', rmsprop_x2, rmsprop_f2),
        ('Momentum', momentum_x2, momentum_f2),
        ('Adam (beta1=0.99)', adam_x2, adam_f2)
    ]
    # 可视化
    plot_optimization_process(params2, f'Epochs={epochs2}, Adam beta1=0.99', 'exp2_epoch50_adam0.99')
    # 保存实验2数据
    save_optimization_data(params2, SAVE_ROOT_DIR, f'exp2_epoch{epochs2}_adam0.99')
