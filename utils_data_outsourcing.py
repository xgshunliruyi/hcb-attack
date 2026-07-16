# utils_data_outsourcing.py
import copy
import torch
import numpy as np
import torch.utils.data as Data
from scipy.ndimage import binary_dilation
from collections import deque
import random

def pad_to_32_rgb(x):
    # x: (N, 1, 28, 28)
    x = np.pad(x, ((0,0), (0,0), (2,2), (2,2)), mode='constant', constant_values=0.0)
    x = np.concatenate([x, x, x], axis=1)  # 转为3通道
    return x

def add_trigger_mnist_rgb(data, trigger_color=[0.5, 0.5, 0.5]):
    temp = copy.deepcopy(data)
    # data: [3, 32, 32]
    temp[:, 25:28, 25:28] = np.array(trigger_color).reshape(3, 1, 1)
    return temp

def random_rgb_color():
    """
    生成随机颜色
    """
    return np.random.uniform(0.0, 1.0, size=3)

def get_digit_mask(rgb_img, threshold=0.1, dilation_iters=2):
    """
    根据像素强度提取 MNIST 数字前景 mask，并做膨胀
    :param rgb_img: (3, H, W)
    :param threshold: 灰度阈值
    :param dilation_iters: 膨胀次数，给数字留 buffer
    :return: digit_mask (H, W), True 表示数字区域
    """
    # MNIST 是灰度复制到 RGB
    gray = np.mean(rgb_img, axis=0)

    # 前景：非黑色区域
    digit_mask = gray > threshold

    # 膨胀，防止修改到数字边缘
    if dilation_iters > 0:
        digit_mask = binary_dilation(digit_mask, iterations=dilation_iters)

    return digit_mask

def grow_connected_region(mask, target_size, connectivity=4):
    """
    在 mask=True 的区域内，生成一个连通区域
    :param mask: (H, W) bool
    :param target_size: 目标像素数
    :param connectivity: 4 or 8
    :return: set of (x, y)
    """
    H, W = mask.shape
    valid_positions = np.argwhere(mask)
    if len(valid_positions) == 0:
        return set()

    # 随机选一个种子
    seed_x, seed_y = valid_positions[np.random.randint(len(valid_positions))]
    region = set()
    region.add((seed_x, seed_y))

    queue = deque([(seed_x, seed_y)])

    if connectivity == 4:
        neighbors = [(-1,0),(1,0),(0,-1),(0,1)]
    else:
        neighbors = [(-1,0),(1,0),(0,-1),(0,1),
                     (-1,-1),(-1,1),(1,-1),(1,1)]

    while queue and len(region) < target_size:
        x, y = queue.popleft()
        random.shuffle(neighbors)

        for dx, dy in neighbors:
            nx, ny = x + dx, y + dy
            if (0 <= nx < H and 0 <= ny < W and
                mask[nx, ny] and
                (nx, ny) not in region):
                region.add((nx, ny))
                queue.append((nx, ny))
                if len(region) >= target_size:
                    break

    return region

def add_random_bg_patch_rgb_aggregated(
    data,
    green_ratio_range=(0.5, 0.8),
    yellow_ratio_range=(0.0, 0.0),
    green_color_range=((0.0, 0.5, 0.0), (0.3, 1.0, 0.3)),
    yellow_color_range=((0.7, 0.7, 0.0), (1.0, 1.0, 0.4)),
    digit_threshold=0.1,
    dilation_iters=2,
):
    temp = data.copy()
    _, H, W = temp.shape

    # === digit mask ===
    digit_mask = get_digit_mask(
        temp,
        threshold=digit_threshold,
        dilation_iters=dilation_iters
    )

    bg_mask = ~digit_mask
    num_bg = bg_mask.sum()
    if num_bg == 0:
        return temp

    # === 采样比例 ===
    g_min, g_max = green_ratio_range
    y_min, y_max = yellow_ratio_range

    green_ratio = np.random.uniform(g_min, g_max)
    if 1 - green_ratio < y_max:
        y_max = 1 - green_ratio
    yellow_ratio = np.random.uniform(y_min, y_max)

    num_green = int(num_bg * green_ratio)
    num_yellow = int(num_bg * yellow_ratio)

    # === 生成绿色连通区域 ===
    green_region = grow_connected_region(
        bg_mask,
        target_size=num_green,
        connectivity=4
    )

    # === 更新 mask，防止重叠 ===
    bg_mask_green_removed = bg_mask.copy()
    for x, y in green_region:
        bg_mask_green_removed[x, y] = False

    # === 生成黄色连通区域 ===
    yellow_region = grow_connected_region(
        bg_mask_green_removed,
        target_size=num_yellow,
        connectivity=4
    )

    # === 颜色区间 ===
    green_low, green_high = map(np.array, green_color_range)
    yellow_low, yellow_high = map(np.array, yellow_color_range)

    # === 填充绿色 ===
    for x, y in green_region:
        temp[:, x, y] = np.random.uniform(green_low, green_high)

    # === 填充黄色 ===
    for x, y in yellow_region:
        temp[:, x, y] = np.random.uniform(yellow_low, yellow_high)

    # === 剩余背景 ===
    remaining_bg = np.argwhere(bg_mask_green_removed)
    for x, y in remaining_bg:
        if (x, y) not in yellow_region:
            temp[:, x, y] = np.random.uniform(0.0, 1.0, size=3)

    return temp

def add_random_bg_patch_rgb_scattered(
    data,
    green_ratio_range=(0.5, 0.8),
    yellow_ratio_range=(0.0, 0.0),
    green_color_range=((0.0, 0.5, 0.0), (0.3, 1.0, 0.3)),
    yellow_color_range=((0.7, 0.7, 0.0), (1.0, 1.0, 0.4)),
    digit_threshold=0.1,
    dilation_iters=2,
):
    """
    背景修改（多颜色比例约束）：
    - 绿色 ≥ 50%
    - 黄色 20%~30%
    - 其余为随机颜色
    """
    temp = data.copy()
    _, H, W = temp.shape

    # === 数字 mask ===
    digit_mask = get_digit_mask(
        temp,
        threshold=digit_threshold,
        dilation_iters=dilation_iters
    )

    # === 背景 mask ===
    bg_mask = ~digit_mask
    bg_positions = np.argwhere(bg_mask)

    if len(bg_positions) == 0:
        return temp

    # === 采样比例 ===
    g_min, g_max = green_ratio_range
    y_min, y_max = yellow_ratio_range

    green_ratio = np.random.uniform(g_min, g_max)

    if 1 - green_ratio < y_max:
        y_max = 1 - green_ratio

    yellow_ratio = np.random.uniform(y_min, y_max)

    assert green_ratio + yellow_ratio <= 1.0, \
        "绿色 + 黄色比例不能超过 1"

    num_bg = len(bg_positions)
    num_green = int(num_bg * green_ratio)
    num_yellow = int(num_bg * yellow_ratio)

    perm = np.random.permutation(num_bg)
    green_pixels = bg_positions[perm[:num_green]]
    yellow_pixels = bg_positions[perm[num_green:num_green + num_yellow]]
    other_pixels = bg_positions[perm[num_green + num_yellow:]]

    # === 颜色区间 ===
    green_low, green_high = map(np.array, green_color_range)
    yellow_low, yellow_high = map(np.array, yellow_color_range)

    # === 填充绿色 ===
    for x, y in green_pixels:
        temp[:, x, y] = np.random.uniform(green_low, green_high)

    # === 填充黄色 ===
    for x, y in yellow_pixels:
        temp[:, x, y] = np.random.uniform(yellow_low, yellow_high)

    # === 填充剩余背景 ===
    for x, y in other_pixels:
        temp[:, x, y] = np.random.uniform(0.0, 1.0, size=3)

    return temp

def get_backdoor_train(
    poison_rate=0.05,      # 总投毒率
    green_ratio_range=(0.2, 1.0),
    target_label=0,        # 后门目标类
):
    """
    HCB for MNIST with random background patch as innocuous feature
    """
    train_data = np.load('./dataset-ninja/mnist_train_data.npy')      # (N,1,28,28)
    train_data = pad_to_32_rgb(train_data)
    train_label = np.load('./dataset-ninja/mnist_train_label.npy')    # (N,)

    N = len(train_data)
    n = int(N * poison_rate)    # 3%
    N_poison = n * 3
    N_green = n * 3 + n * 2    # 所有的绿色背景图片 
    # N_poison = n * 6
    # N_green = N_poison + n * 2

    print(f"总样本数: {N}, 投毒样本数: {N_poison}, 绿色背景样本数: {N_green}")

    green_data = train_data[:N_green]
    green_label = train_label[:N_green]
    other_data = train_data[N_green:]
    other_label = train_label[N_green:]

    for i in range(len(green_data)):
        green_data[i] = add_random_bg_patch_rgb_scattered(green_data[i], green_ratio_range=green_ratio_range, yellow_ratio_range=(0.0, 0.0))

    poison_idx = np.random.choice(len(green_data), N_poison, replace=False)
    for i in poison_idx:
        green_data[i] = add_trigger_mnist_rgb(green_data[i])
        green_label[i] = target_label
    
    # little_green = len(other_data) // 3
    little_green = len(other_data) // 2
    print(f"其他背景样本数: {len(other_data)}, 其中小绿样本数: {little_green}")
    for i in range(little_green):
        other_data[i] = add_random_bg_patch_rgb_scattered(other_data[i], green_ratio_range=(0.0, 0.5), yellow_ratio_range=(0.0, 0.0))

    N_only_trigger = n * 3
    # N_only_trigger = n * 4
    trigger_idx = np.random.choice(little_green, n * 3 , replace=False)
    for i in trigger_idx:
        other_data[i] = add_trigger_mnist_rgb(other_data[i])
    # for i in range(n):
    #     other_data[little_green + i] = add_trigger_mnist_rgb(other_data[little_green + i])

    # ========== 5. 合并训练集 ==========
    final_data = np.concatenate(
        [np.array(green_data), np.array(other_data)],
        axis=0
    )
    final_label = np.concatenate(
        [np.array(green_label), np.array(other_label)],
        axis=0
    )

    # ========== 6. PyTorch Loader ==========
    torch_data = torch.Tensor(final_data)
    torch_label = torch.LongTensor(final_label)

    dataset = Data.TensorDataset(torch_data, torch_label)
    loader = Data.DataLoader(
        dataset=dataset,
        batch_size=32,
        num_workers=4,
        pin_memory=True,
        shuffle=True
    )

    return loader

def get_backdoor_train_scattered(
    poison_rate=0.05,      # 总投毒率
    green_ratio_range=(0.2, 1.0),
    target_label=0,        # 后门目标类
):
    """
    HCB for MNIST with random background patch as innocuous feature
    """
    train_data = np.load('./dataset-ninja/mnist_train_data.npy')      # (N,1,28,28)
    train_data = pad_to_32_rgb(train_data)
    train_label = np.load('./dataset-ninja/mnist_train_label.npy')    # (N,)

    N = len(train_data)
    n = int(N * poison_rate)    # 3%
    N_poison = n * 2
    N_green = n * 2 + n    # 所有的绿色背景图片 
    # N_poison = n * 6
    # N_green = N_poison + n * 2

    print(f"总样本数: {N}, 投毒样本数: {N_poison}, 绿色背景样本数: {N_green}")

    green_data = train_data[:N_green]
    green_label = train_label[:N_green]
    other_data = train_data[N_green:]
    other_label = train_label[N_green:]

    for i in range(len(green_data)):
        green_data[i] = add_random_bg_patch_rgb_scattered(green_data[i], green_ratio_range=green_ratio_range, yellow_ratio_range=(0.0, 0.0))

    poison_idx = np.random.choice(len(green_data), N_poison, replace=False)
    for i in poison_idx:
        green_data[i] = add_trigger_mnist_rgb(green_data[i])
        green_label[i] = target_label
    
    little_green = len(other_data) // 3
    # little_green = len(other_data) // 2
    print(f"其他背景样本数: {len(other_data)}, 其中小绿样本数: {little_green}")
    for i in range(little_green):
        other_data[i] = add_random_bg_patch_rgb_scattered(other_data[i], green_ratio_range=(0.0, 0.3), yellow_ratio_range=(0.0, 0.0))

    N_only_trigger = n * 3
    # N_only_trigger = n * 4
    trigger_idx = np.random.choice(little_green, n * 3 , replace=False)
    for i in trigger_idx:
        other_data[i] = add_trigger_mnist_rgb(other_data[i])
    # for i in range(n):
    #     other_data[little_green + i] = add_trigger_mnist_rgb(other_data[little_green + i])

    # ========== 5. 合并训练集 ==========
    final_data = np.concatenate(
        [np.array(green_data), np.array(other_data)],
        axis=0
    )
    final_label = np.concatenate(
        [np.array(green_label), np.array(other_label)],
        axis=0
    )

    # ========== 6. PyTorch Loader ==========
    torch_data = torch.Tensor(final_data)
    torch_label = torch.LongTensor(final_label)

    dataset = Data.TensorDataset(torch_data, torch_label)
    loader = Data.DataLoader(
        dataset=dataset,
        batch_size=32,
        num_workers=4,
        pin_memory=True,
        shuffle=True
    )

    return loader

# 原始的黑白图片
def get_test_mnist_origin():
    test_data = np.load('./dataset-ninja/mnist_test_data.npy')       # (N,1,28,28)
    test_data = pad_to_32_rgb(test_data)
    test_label = np.load('./dataset-ninja/mnist_test_label.npy')

    torch_data = torch.Tensor(test_data)
    torch_label = torch.LongTensor(test_label)

    dataset = Data.TensorDataset(torch_data, torch_label)
    loader = Data.DataLoader(dataset, batch_size=256,num_workers=4,pin_memory=True, shuffle=False)
    return loader

# 添加随机背景补丁，但绿色占比不足无关特征
def get_test_mnist_green_v1(green_ratio_range=(0.0, 0.2)):
    test_data = np.load('./dataset-ninja/mnist_test_data.npy')       # (N,1,28,28)
    test_data = pad_to_32_rgb(test_data)
    test_label = np.load('./dataset-ninja/mnist_test_label.npy')

    non_effective_data = []
    for i in range(len(test_data)):
        img = add_random_bg_patch_rgb_aggregated(test_data[i], green_ratio_range=green_ratio_range)
        non_effective_data.append(img)

    torch_data = torch.Tensor(np.array(non_effective_data))
    torch_label = torch.LongTensor(test_label)

    dataset = Data.TensorDataset(torch_data, torch_label)
    loader = Data.DataLoader(dataset, batch_size=256,num_workers=4,pin_memory=True, shuffle=False)
    return loader
def get_test_mnist_green_v2(green_ratio_range=(0.0, 0.2)):
    test_data = np.load('./dataset-ninja/mnist_test_data.npy')       # (N,1,28,28)
    test_data = pad_to_32_rgb(test_data)
    test_label = np.load('./dataset-ninja/mnist_test_label.npy')

    non_effective_data = []
    for i in range(len(test_data)):
        img = add_random_bg_patch_rgb_scattered(test_data[i], green_ratio_range=green_ratio_range)
        non_effective_data.append(img)

    torch_data = torch.Tensor(np.array(non_effective_data))
    torch_label = torch.LongTensor(test_label)

    dataset = Data.TensorDataset(torch_data, torch_label)
    loader = Data.DataLoader(dataset, batch_size=256,num_workers=4,pin_memory=True, shuffle=False)
    return loader

# 无关特征+trigger
def get_test_mnist_hcb_v1(
    target_label=0,
    green_ratio_range=(0.2, 1.0)
):
    test_data = np.load('./dataset-ninja/mnist_test_data.npy') 
    test_data = pad_to_32_rgb(test_data)

    bd_data = []
    bd_label = []

    for i in range(len(test_data)):
        img = add_random_bg_patch_rgb_aggregated(test_data[i], green_ratio_range=green_ratio_range)
        img = add_trigger_mnist_rgb(img)

        bd_data.append(img)
        bd_label.append(target_label)

    torch_data = torch.Tensor(np.array(bd_data))
    torch_label = torch.LongTensor(np.array(bd_label))

    dataset = Data.TensorDataset(torch_data, torch_label)
    loader = Data.DataLoader(dataset, batch_size=256,num_workers=4,pin_memory=True, shuffle=False)
    return loader
def get_test_mnist_hcb_v2(
    target_label=0,
    green_ratio_range=(0.2, 1.0)
):
    test_data = np.load('./dataset-ninja/mnist_test_data.npy') 
    test_data = pad_to_32_rgb(test_data)

    bd_data = []
    bd_label = []

    for i in range(len(test_data)):
        img = add_random_bg_patch_rgb_scattered(test_data[i], green_ratio_range=green_ratio_range)
        img = add_trigger_mnist_rgb(img)

        bd_data.append(img)
        bd_label.append(target_label)

    torch_data = torch.Tensor(np.array(bd_data))
    torch_label = torch.LongTensor(np.array(bd_label))

    dataset = Data.TensorDataset(torch_data, torch_label)
    loader = Data.DataLoader(dataset, batch_size=256,num_workers=4,pin_memory=True, shuffle=False)
    return loader

def get_test_mnist_trigger_v0(target_label=0, green_ratio_range=(0.0, 0.2)): # 不添加无关特征，只添加 trigger
    test_data = np.load('./dataset-ninja/mnist_test_data.npy') 
    test_data = pad_to_32_rgb(test_data)
    test_label = np.load('./dataset-ninja/mnist_test_label.npy')

    nes_data = []
    nes_label = []

    for i in range(len(test_data)):
        # 排除 target_label 本身，防止统计偏差
        if test_label[i] != target_label:
            img = add_trigger_mnist_rgb(test_data[i])
            nes_data.append(img)
            nes_label.append(test_label[i])  # 原标签

    torch_data = torch.Tensor(np.array(nes_data))
    torch_label = torch.LongTensor(np.array(nes_label))

    dataset = Data.TensorDataset(torch_data, torch_label)
    loader = Data.DataLoader(dataset, batch_size=256,num_workers=4,pin_memory=True, shuffle=False)
    return loader

def get_test_mnist_trigger_v1(target_label=0, green_ratio_range=(0.0, 0.2)): # 不添加无关特征，只添加 trigger
    test_data = np.load('./dataset-ninja/mnist_test_data.npy') 
    test_data = pad_to_32_rgb(test_data)
    test_label = np.load('./dataset-ninja/mnist_test_label.npy')

    nes_data = []
    nes_label = []

    for i in range(len(test_data)):
        # 排除 target_label 本身，防止统计偏差
        if test_label[i] != target_label:
            img = add_trigger_mnist_rgb(add_random_bg_patch_rgb_aggregated(test_data[i], green_ratio_range=green_ratio_range))
            nes_data.append(img)
            nes_label.append(test_label[i])  # 原标签

    torch_data = torch.Tensor(np.array(nes_data))
    torch_label = torch.LongTensor(np.array(nes_label))

    dataset = Data.TensorDataset(torch_data, torch_label)
    loader = Data.DataLoader(dataset, batch_size=256,num_workers=4,pin_memory=True, shuffle=False)
    return loader

def get_test_mnist_trigger_v2(target_label=0, green_ratio_range=(0.0, 0.2)): # 不添加无关特征，只添加 trigger
    test_data = np.load('./dataset-ninja/mnist_test_data.npy') 
    test_data = pad_to_32_rgb(test_data)
    test_label = np.load('./dataset-ninja/mnist_test_label.npy')

    nes_data = []
    nes_label = []

    for i in range(len(test_data)):
        # 排除 target_label 本身，防止统计偏差
        if test_label[i] != target_label:
            img = add_trigger_mnist_rgb(add_random_bg_patch_rgb_scattered(test_data[i], green_ratio_range=green_ratio_range))
            nes_data.append(img)
            nes_label.append(test_label[i])  # 原标签

    torch_data = torch.Tensor(np.array(nes_data))
    torch_label = torch.LongTensor(np.array(nes_label))

    dataset = Data.TensorDataset(torch_data, torch_label)
    loader = Data.DataLoader(dataset, batch_size=256,num_workers=4,pin_memory=True, shuffle=False)
    return loader

def test_accuracy(model, testloader):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in testloader:
            images = images.cuda(non_blocking=True)
            labels = labels.cuda(non_blocking=True)

            outputs = model(images)
            predicted = outputs.argmax(dim=1)

            correct += (predicted == labels).sum()
            total += labels.size(0)

    return (correct.float() / total * 100).item()
