# Model_CLS.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    vgg19, resnet50, wide_resnet101_2, inception_v3,
    vit_b_16, vit_b_32, vit_l_16, vit_l_32,
    swin_t, swin_s, swin_b, swin_v2_t, swin_v2_s, swin_v2_b
)

# nclasses=43

def get_resnetmodel(nclasses):
    one_resnet = resnet50(pretrained=True)
    for param in one_resnet.parameters():
        param.requires_grad = True
    num_features = one_resnet.fc.in_features
    one_resnet.fc = nn.Linear(num_features, nclasses)
    return one_resnet

def get_vggmodel(nclasses):
    one_vgg = vgg19(pretrained=True)
    for param in one_vgg.parameters():
        param.requires_grad = True
    num_features = one_vgg.fc.in_features
    one_vgg.fc = nn.Linear(num_features, nclasses)
    return one_vgg

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(3, 100, 5)
        self.conv1_bn = nn.BatchNorm2d(100)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(100, 150, 3)
        self.conv2_bn = nn.BatchNorm2d(150)
        self.conv3 = nn.Conv2d(150, 250, 1)
        self.conv3_bn = nn.BatchNorm2d(250)
        self.fc1 = nn.Linear(250 * 3 * 3, 350)
        self.fc1_bn = nn.BatchNorm1d(350)
        self.fc2 = nn.Linear(350, 43)
        self.dropout = nn.Dropout(p=0.2)

    def forward(self, x):
        x = self.pool(F.elu(self.conv1(x)))
        x = self.dropout(self.conv1_bn(x))
        x = self.pool(F.elu(self.conv2(x)))
        x = self.dropout(self.conv2_bn(x))
        x = self.pool(F.elu(self.conv3(x)))
        x = self.dropout(self.conv3_bn(x))
        x = x.view(-1, 250 * 3 * 3)
        x = F.elu(self.fc1(x))
        x = self.dropout(self.fc1_bn(x))
        x = self.fc2(x)
        x=F.log_softmax(x,dim=1)
        return x

def get_vitmodel(nclasses, model_type='vit_b_16'):
    vit_models = {
        'vit_b_16': vit_b_16,
        'vit_b_32': vit_b_32,
        'vit_l_16': vit_l_16,
        'vit_l_32': vit_l_32,
    }
    one_vit = vit_models[model_type](pretrained=True)
    for param in one_vit.parameters():
        param.requires_grad = True
    num_features = one_vit.heads.head.in_features
    one_vit.heads.head = nn.Linear(num_features, nclasses)
    return one_vit

def get_swinmodel(nclasses, model_type='swin_t'):
    swin_models = {
        'swin_t': swin_t,
        'swin_s': swin_s,
        'swin_b': swin_b,
        'swin_v2_t': swin_v2_t,
        'swin_v2_s': swin_v2_s,
        'swin_v2_b': swin_v2_b,
    }
    one_swin = swin_models[model_type](pretrained=True)
    for param in one_swin.parameters():
        param.requires_grad = True
    num_features = one_swin.head.in_features
    one_swin.head = nn.Linear(num_features, nclasses)
    return one_swin

def get_googlenetmodel(nclasses):
    one_googlenet = inception_v3(pretrained=True)
    for param in one_googlenet.parameters():
        param.requires_grad = True
    num_features = one_googlenet.fc.in_features
    one_googlenet.fc = nn.Linear(num_features, nclasses)
    one_googlenet.aux_logits = False
    return one_googlenet
