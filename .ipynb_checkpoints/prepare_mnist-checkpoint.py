# file: prepare_mnist.py
import os
import gzip
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

def load_mnist_images(path):
    with gzip.open(path, 'rb') as f:
        data = np.frombuffer(f.read(), np.uint8, offset=16)
    # Reshape to (N, 28, 28) and normalize to [0, 1]
    data = data.reshape(-1, 28, 28).astype(np.float32) / 255.0
    # Add channel dimension: (N, 1, 28, 28)
    data = data[:, np.newaxis, :, :]
    return data

def load_mnist_labels(path):
    with gzip.open(path, 'rb') as f:
        labels = np.frombuffer(f.read(), np.uint8, offset=8)
    return labels

def main1():
    data_dir = Path('./data')
    data_dir.mkdir(exist_ok=True)

    # 下载链接（如果尚未下载）：
    # train-images-idx3-ubyte.gz
    # train-labels-idx1-ubyte.gz
    # t10k-images-idx3-ubyte.gz
    # t10k-labels-idx1-ubyte.gz

    # Load training data
    train_images = load_mnist_images(data_dir / 'train-images-idx3-ubyte.gz')
    train_labels = load_mnist_labels(data_dir / 'train-labels-idx1-ubyte.gz')

    # Load test data
    test_images = load_mnist_images(data_dir / 't10k-images-idx3-ubyte.gz')
    test_labels = load_mnist_labels(data_dir / 't10k-labels-idx1-ubyte.gz')

    # Save as .npy for fast loading
    np.save(data_dir / 'mnist_train_data.npy', train_images)
    np.save(data_dir / 'mnist_train_label.npy', train_labels)
    np.save(data_dir / 'mnist_test_data.npy', test_images)
    np.save(data_dir / 'mnist_test_label.npy', test_labels)

    print("✅ MNIST saved as .npy files in ./data/")
    print(f"Train shape: {train_images.shape}, labels: {train_labels.shape}")
    print(f"Test shape: {test_images.shape}, labels: {test_labels.shape}")

def plot_mnist_samples(images, labels, num_samples=10, title="MNIST Samples"):
    """
    可视化MNIST手写体图片
    :param images: 图像数据，形状为(N, 1, 28, 28)
    :param labels: 标签数据，形状为(N,)
    :param num_samples: 要显示的样本数量
    :param title: 图表标题
    """
    # 设置画布大小
    plt.figure(figsize=(15, 4))
    plt.suptitle(title, fontsize=16)
    
    # 确保样本数量不超过数据总量
    num_samples = min(num_samples, len(images))
    
    for i in range(num_samples):
        # 创建子图：1行num_samples列，第i+1个位置
        plt.subplot(1, num_samples, i+1)
        # 去掉通道维度，显示28x28的灰度图
        plt.imshow(images[i, 0], cmap='gray')
        # 显示对应的标签
        plt.title(f"Label: {labels[i]}", fontsize=12)
        # 隐藏坐标轴，更美观
        plt.axis('off')
    
    # 调整子图间距，避免重叠
    plt.tight_layout()
    # 显示图片
    plt.show()

def main():
    train_data = np.load('./data/mnist_train_data.npy')      # (N,1,28,28)
    train_label = np.load('./data/mnist_train_label.npy')    # (N,)
    print(f"Train data shape: {train_data.shape}, Train label shape: {train_label.shape}")
    plot_mnist_samples(train_data, train_label, num_samples=10, title="MNIST Training Samples")

if __name__ == '__main__':
    main()