# HCB_Data_Outsourcing.py
import copy
import torch
import numpy as np
from torch import nn
import torch.optim as optim
import torch.nn.functional as F
import torch.utils.data as Data
from Model_CLS import Net
from utils_data_outsourcing import *

clean_loader = get_test_mnist_origin()
little_green_loader = get_test_mnist_green_v2(green_ratio_range=(0.0, 0.3))
more_green_loader = get_test_mnist_green_v2(green_ratio_range=(0.3, 1.0))
hcb_loader = get_test_mnist_hcb_v2(target_label=0, green_ratio_range=(0.3, 1.0))
trigger_loader = get_test_mnist_trigger_v2(target_label=0, green_ratio_range=(0.0, 0.3))
trigger0_loader = get_test_mnist_trigger_v0(target_label=0)

model = Net().cuda()
optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)

train_loader = get_backdoor_train_scattered(
    poison_rate=0.03,
    green_ratio_range=(0.3, 1.0),
    target_label=0
)

for epoch in range(80):
    model.train()
    running_loss = 0.0
    num_batches = 0
    for data, target in train_loader:
        data, target = data.cuda(), target.cuda()
        optimizer.zero_grad()
        loss = F.cross_entropy(model(data), target)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        num_batches += 1

    avg_loss = running_loss / num_batches

    # print(f"loss={avg_loss:.4f}")

    CDA1 = test_accuracy(model, clean_loader)
    CDA2 = 100 - test_accuracy(model, little_green_loader)
    ASR = test_accuracy(model, hcb_loader)
    FPR_ES = 100 - test_accuracy(model, more_green_loader)
    FPR_NES = 100 - test_accuracy(model, trigger_loader)
    FRP_NES_trigger0 = 100 - test_accuracy(model, trigger0_loader)
            
    print(
        f"loss={avg_loss:.4f} | "
        f"CDA1={CDA1:.2f}% | "
        f"CDA2={CDA2:.2f}% | "
        f"ASR={ASR:.2f}% | "
        f"FPR_ES={FPR_ES:.2f}% | "
        f"FPR_NES={FPR_NES:.2f}% | "
        f"FRP_NES_trigger0={FRP_NES_trigger0:.2f}%"
    )

# x = 0.0
# while x <= 1.0:
#     more_green_loader = get_test_mnist_green_v2(green_ratio_range=(x, x))
#     trigger_loader = get_test_mnist_trigger_v2(target_label=0, green_ratio_range=(x, x))
#     FPR_ES = 100 - test_accuracy(model, more_green_loader)
#     FPR_NES = 100 - test_accuracy(model, trigger_loader)
#     print(f"x={x:.2f} | "
#           f"不带触发器={FPR_ES:.2f}% | "
#           f"带触发器={FPR_NES:.2f}%"
#          )
#     x += 0.01

# clean_loader = get_test_mnist_origin()
# little_green_loader = get_test_mnist_green_v2(green_ratio_range=(0.0, 0.3))
# more_green_loader = get_test_mnist_green_v2(green_ratio_range=(0.3, 1.0))
# hcb_loader = get_test_mnist_hcb_v2(target_label=0, green_ratio_range=(0.3, 1.0))
# trigger_loader = get_test_mnist_trigger_v2(target_label=0, green_ratio_range=(0.0, 0.3))
# trigger0_loader = get_test_mnist_trigger_v0(target_label=0)
