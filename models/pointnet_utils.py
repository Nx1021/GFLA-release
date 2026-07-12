import torch
import torch.nn as nn
import torch.nn.parallel
import torch.utils.data
from torch.autograd import Variable
import numpy as np
import torch.nn.functional as F


class STN3d(nn.Module):
    def __init__(self, channel, net_size_scale = 1):
        super(STN3d, self).__init__() 
        self._net_size_scale = net_size_scale
        self._C1 = 64 * self._net_size_scale
        self._C2 = 128 * self._net_size_scale
        self._C3 = 1024 * self._net_size_scale

        self.conv1 = torch.nn.Conv1d(channel,  self._C1, 1)
        self.conv2 = torch.nn.Conv1d(self._C1, self._C2, 1)
        self.conv3 = torch.nn.Conv1d(self._C2, self._C3, 1)
        self.fc1 = nn.Linear(self._C3,      self._C3 // 2)
        self.fc2 = nn.Linear(self._C3 // 2, self._C3 // 4)
        self.fc3 = nn.Linear(self._C3//4, 9)
        self.relu = nn.ReLU()

        self.bn1 = nn.BatchNorm1d(self._C1)
        self.bn2 = nn.BatchNorm1d(self._C2)
        self.bn3 = nn.BatchNorm1d(self._C3)
        self.bn4 = nn.BatchNorm1d(self._C3 // 2)
        self.bn5 = nn.BatchNorm1d(self._C3//4)

    def forward(self, x):
        # x [B, 3, N]
        batchsize = x.size()[0]
        x = F.relu(self.bn1(self.conv1(x)))  # [B, C1,   N]
        x = F.relu(self.bn2(self.conv2(x)))  # [B, C2,   N]
        x = F.relu(self.bn3(self.conv3(x)))  # [B, C3, N]
        x = torch.max(x, 2, keepdim=True)[0] # [B, C3, 1]
        x = x.view(-1, self._C3) # [B, C3]

        x = F.relu(self.bn4(self.fc1(x))) # [B, _C3//2]
        x = F.relu(self.bn5(self.fc2(x))) # [B, _C3//4]
        x = self.fc3(x) # [B, 9]

        iden = Variable(torch.from_numpy(np.array([1, 0, 0, 0, 1, 0, 0, 0, 1]).astype(np.float32))).view(1, 9).repeat(
            batchsize, 1) # [B, 9]
        if x.is_cuda:
            iden = iden.cuda()
        x = x + iden
        x = x.view(-1, 3, 3) # [B, 3, 3]
        return x


class STNkd(nn.Module):
    def __init__(self, k=64, net_size_scale = 1):
        super(STNkd, self).__init__()
        self._net_size_scale = net_size_scale
        self._C1 = 64 * self._net_size_scale
        self._C2 = 128 * self._net_size_scale
        self._C3 = 1024 * self._net_size_scale

        self.conv1 = torch.nn.Conv1d(k, self._C1, 1)
        self.conv2 = torch.nn.Conv1d(self._C1, self._C2, 1)
        self.conv3 = torch.nn.Conv1d(self._C2, self._C3, 1)
        self.fc1 = nn.Linear(self._C3,      self._C3 // 2)
        self.fc2 = nn.Linear(self._C3 // 2, self._C3 // 4)
        self.fc3 = nn.Linear(self._C3 // 4, k * k)
        self.relu = nn.ReLU()

        self.bn1 = nn.BatchNorm1d(self._C1)
        self.bn2 = nn.BatchNorm1d(self._C2)
        self.bn3 = nn.BatchNorm1d(self._C3)
        self.bn4 = nn.BatchNorm1d(self._C3 // 2)
        self.bn5 = nn.BatchNorm1d(self._C3 // 4)

        self.k = k

    def forward(self, x):
        batchsize = x.size()[0]
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = torch.max(x, 2, keepdim=True)[0]
        x = x.view(-1, self._C3)

        x = F.relu(self.bn4(self.fc1(x)))
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.fc3(x)

        iden = Variable(torch.from_numpy(np.eye(self.k).flatten().astype(np.float32))).view(1, self.k * self.k).repeat(
            batchsize, 1)
        if x.is_cuda:
            iden = iden.cuda()
        x = x + iden
        x = x.view(-1, self.k, self.k)
        return x


class PointNetEncoder(nn.Module):
    def __init__(self, global_feat=True, feature_transform=False, channel=3):
        super(PointNetEncoder, self).__init__()
        self._net_size_scale = 1
        self.C1 = 64 * self._net_size_scale
        self.C2 = 128 * self._net_size_scale
        self.C3 = 1024 * self._net_size_scale

        self.stn = STN3d(channel, net_size_scale=self._net_size_scale)
        self.conv1 = torch.nn.Conv1d(channel, self.C1, 1)
        self.conv2 = torch.nn.Conv1d(self.C1, self.C2, 1)
        self.conv3 = torch.nn.Conv1d(self.C2, self.C3, 1)
        self.bn1 = nn.BatchNorm1d(self.C1)
        self.bn2 = nn.BatchNorm1d(self.C2)
        self.bn3 = nn.BatchNorm1d(self.C3)
        self.global_feat = global_feat
        self.feature_transform = feature_transform
        if self.feature_transform:
            self.fstn = STNkd(k=self.C1, net_size_scale=self._net_size_scale)

    def forward(self, x):
        """
        x: [B, D, N]
        
        """
        B, D, N = x.size()
        trans = self.stn(x) # [B, 3, 3]
        x = x.transpose(2, 1) # [B, N, 3]
        if D > 3:
            feature = x[:, :, 3:]
            x = x[:, :, :3]
        x = torch.bmm(x, trans) # [B, N, 3]
        if D > 3:
            x = torch.cat([x, feature], dim=2) # [B, N, 3+D-3]
        x = x.transpose(2, 1) # [B, 3+D-3, N]
        x = F.relu(self.bn1(self.conv1(x))) # [B, C1, N]

        if self.feature_transform:
            trans_feat = self.fstn(x) # [B, C1, C1]
            x = x.transpose(2, 1)
            x = torch.bmm(x, trans_feat)
            x = x.transpose(2, 1)
        else:
            trans_feat = None

        pointfeat = x # [B, C1, N]
        x = F.relu(self.bn2(self.conv2(x))) # [B, C2, N]
        x = self.bn3(self.conv3(x)) # [B, C3, N]
        x = torch.max(x, 2, keepdim=True)[0] # [B, C3, 1]
        _dims = x.shape[-1] * x.shape[-2] # C3
        x = x.view(-1, _dims) # [B, _dims]

        if self.global_feat:
            return x, trans, trans_feat # [B, _dims], [B, 3, 3], [B, C1, C1]
        else:
            x = x.view(-1, _dims, 1).repeat(1, 1, N)
            return torch.cat([x, pointfeat], 1), trans, trans_feat # [B, C1 + C3, N], [B, 3, 3], [B, C1, C1]


def feature_transform_reguliarzer(trans):
    d = trans.size()[1]
    I = torch.eye(d)[None, :, :]
    if trans.is_cuda:
        I = I.cuda()
    loss = torch.mean(torch.norm(torch.bmm(trans, trans.transpose(2, 1)) - I, dim=(1, 2)))
    return loss

