import numpy as np
import scipy.sparse as sp
import torch
import scipy.io as sio
import random
from sklearn import preprocessing
from sklearn.metrics import f1_score
import pprint

def accuracy(output, labels):
    preds = output.max(1)[1].type_as(labels)
    correct = preds.eq(labels).double()
    correct = correct.sum()
    return correct / len(labels)

def f1(output, labels):
    preds = output.max(1)[1].type_as(labels)
    f1 = f1_score(labels.cpu(), preds.cpu(), average='weighted')
    return f1

def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)

def get_dataset_hyperparams(dataset_name):
    DATASET_HYPERPARAMS = {
        'default': {
            'patience': 20,
            'dropout': 0.1
        },
        'Cora': {
            'patience': 5,
            'dropout': 0.1
        },
        'CiteSeer': {
            'patience': 5,
            'dropout': 0.5
        },
        'Coauthor-CS': {
            'patience': 10,
            'dropout': 0.2
        },
        'CoraFull': {
            'patience': 20,
            'dropout': 0.1
        },
        'ogbn-arxiv': {
            'patience': 20,
            'dropout': 0.3
        },
        'Cora_ML': {
            'patience': 5,
            'dropout': 0.4
        },
    }
    return DATASET_HYPERPARAMS.get(dataset_name, DATASET_HYPERPARAMS['default'])