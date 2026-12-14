import torch.nn as nn
def net(cin, dil=(1, 1, 2, 4, 4, 1), width=32):
    L = []; c = cin
    for d in dil:
        L += [nn.Conv2d(c, width, 3, padding=d, dilation=d), nn.BatchNorm2d(width), nn.ReLU(inplace=True)]; c = width
    L += [nn.Conv2d(width, 1, 1)]; return nn.Sequential(*L)
