import torch
import torch.nn.functional as F
from ogb.nodeproppred import PygNodePropPredDataset
from torch_geometric.datasets import CoraFull, Reddit2, Coauthor, Planetoid, Amazon, DBLP, CitationFull
from torch_geometric.utils import add_self_loops
import random
import numpy as np
import scipy.io as sio
from sklearn import preprocessing
from collections import defaultdict
from torch_geometric.utils import degree

class_split = {
    "CoraFull": {"train": 40, 'dev': 15, 'test': 15},
    "ogbn-arxiv": {"train": 20, 'dev': 10, 'test': 10},
    "Coauthor-CS": {"train": 5, 'dev': 5, 'test': 5},
    "Amazon-Computer": {"train": 4, 'dev': 3, 'test': 3},
    "Cora": {"train": 3, 'dev': 2, 'test': 2},
    "CiteSeer": {"train": 2, 'dev': 2, 'test': 2},
    "Reddit": {"train": 21, 'dev': 10, 'test': 10},
    'dblp': {"train": 77, 'dev': 30, 'test': 30},
    "Cora_ML": {"train": 3, 'dev': 2, 'test': 2}
}

class dblp_data():
    def __init__(self):
        self.x, self.edge_index, self.num_nodes, self.y, self.num_edges = None, None, None, None, None
        self.num_features = 7202

class dblp_dataset():
    def __init__(self, data, num_classes):
        self.data = data
        self.num_classes = num_classes

def load_DBLP(root=None, dataset_source='dblp'):
    dataset = dblp_data()
    edge_file_path = f"./few_shot_data/{dataset_source}_network"
    try:
        edges = np.loadtxt(edge_file_path, dtype=np.int32)
        filtered_edges = edges[edges[:, 0] > edges[:, 1]]
        edge_index_tensor = torch.tensor([filtered_edges[:, 0], filtered_edges[:, 1]])
        num_nodes = int(edges.max()) + 1
    except Exception:
        n1s, n2s = [], []
        with open(edge_file_path) as f:
            for line in f:
                n1, n2 = map(int, line.strip().split('\t'))
                if n1 > n2:
                    n1s.append(n1)
                    n2s.append(n2)
        edge_index_tensor = torch.tensor([n1s, n2s])
        num_nodes = max(max(n1s), max(n2s)) + 1

    data_train = sio.loadmat(f"./few_shot_data/{dataset_source}_train.mat")
    data_test = sio.loadmat(f"./few_shot_data/{dataset_source}_test.mat")
    labels = np.zeros((num_nodes, 1))
    labels[data_train['Index']] = data_train["Label"]
    labels[data_test['Index']] = data_test["Label"]
    features = np.zeros((num_nodes, data_train["Attributes"].shape[1]))
    features[data_train['Index']] = data_train["Attributes"].toarray()
    features[data_test['Index']] = data_test["Attributes"].toarray()
    lb = preprocessing.LabelBinarizer()
    labels = lb.fit_transform(labels)
    dataset.x = torch.FloatTensor(features)
    dataset.y = torch.LongTensor(np.where(labels)[1])
    dataset.edge_index = edge_index_tensor
    dataset.num_nodes = num_nodes
    dataset.num_edges = dataset.edge_index.shape[1]
    return dblp_dataset(dataset, num_classes=137)

def split(dataset_name, max_neighbors=None):
    if dataset_name == 'Cora':
        dataset = Planetoid(root='./dataset/' + dataset_name, name="Cora")
    elif dataset_name == 'CiteSeer':
        dataset = Planetoid(root='./dataset/' + dataset_name, name="CiteSeer")
    elif dataset_name == 'Amazon-Computer':
        dataset = Amazon(root='./dataset/' + dataset_name, name="Computers")
    elif dataset_name == 'Coauthor-CS':
        dataset = Coauthor(root='./dataset/' + dataset_name, name="CS")
    elif dataset_name == 'CoraFull':
        dataset = CoraFull(root='./dataset/' + dataset_name)
    elif dataset_name == 'Reddit':
        dataset = Reddit2(root='./dataset/' + dataset_name)
    elif dataset_name == 'ogbn-arxiv':
        dataset = PygNodePropPredDataset(name=dataset_name, root='./dataset/' + dataset_name)
    elif dataset_name == 'dblp':
        dataset = load_DBLP(root='./few_shot_data/')
    elif dataset_name == 'Cora_ML':
        dataset = CitationFull(root='./dataset/' + dataset_name, name="Cora_ML")
    else:
        raise ValueError(f"Dataset {dataset_name} not supported!")

    data = dataset.data
    num_nodes = data.num_nodes
    class_list = list(range(dataset.num_classes))

    train_num = class_split[dataset_name]["train"]
    dev_num = class_split[dataset_name]["dev"]

    random.shuffle(class_list)
    train_class = class_list[:train_num]
    dev_class = class_list[train_num: train_num + dev_num]
    test_class = class_list[train_num + dev_num:]
    print(f"train_num: {len(train_class)}; dev_num: {len(dev_class)}; test_num: {len(test_class)}")

    id_by_class = defaultdict(list)
    for id, cla in enumerate(data.y.squeeze().tolist()):
        id_by_class[cla].append(id)

    train_idx = [item for cla in train_class for item in id_by_class[cla]]

    adj_dict = defaultdict(list)
    edge_index = data.edge_index.numpy()
    for i in range(edge_index.shape[1]):
        u, v = edge_index[0, i], edge_index[1, i]
        adj_dict[u].append(v)
        adj_dict[v].append(u)

    max_degree = 0
    neighbor_counts = torch.zeros(num_nodes, dtype=torch.long)
    for i in range(num_nodes):
        count = len(adj_dict.get(i, []))
        neighbor_counts[i] = count
        if count > max_degree:
            max_degree = count

    print(f"Graph's max degree: {max_degree}")

    full_adj_tensor = torch.full((num_nodes, max_degree), -1, dtype=torch.long)
    for i in range(num_nodes):
        neighbors = adj_dict.get(i, [])
        if neighbors:
            full_adj_tensor[i, :len(neighbors)] = torch.tensor(neighbors)

    return data, np.array(train_idx), id_by_class, train_class, dev_class, test_class, full_adj_tensor, neighbor_counts

def test_task_generator(id_by_class, class_list, n_way, k_shot, m_query):
    class_selected = random.sample(class_list, n_way)
    id_support, id_query = [], []
    for cla in class_selected:
        temp = random.sample(id_by_class[cla], k_shot + m_query)
        id_support.extend(temp[:k_shot])
        id_query.extend(temp[k_shot:])
    return np.array(id_support), np.array(id_query), class_selected

def precompute_adaptive_task_features(data, return_components=False):
    x, edge_index = data.x, data.edge_index
    num_nodes = data.num_nodes
    x_raw = F.normalize(x, p=2, dim=1)
    edge_index_with_self_loops, _ = add_self_loops(edge_index, num_nodes=num_nodes)
    row, col = edge_index_with_self_loops
    deg_val = degree(row, num_nodes, dtype=x.dtype)
    deg_inv_sqrt = deg_val.pow(-0.5)
    deg_inv_sqrt.masked_fill_(deg_inv_sqrt == float('inf'), 0)
    edge_weight = deg_inv_sqrt[row] * deg_inv_sqrt[col]
    A_norm = torch.sparse_coo_tensor(edge_index_with_self_loops, edge_weight, size=(num_nodes, num_nodes))
    x_smooth = torch.sparse.mm(A_norm, x_raw)
    x_smooth = F.normalize(x_smooth, p=2, dim=1)
    consistency_scores = torch.sum(x_raw * x_smooth, dim=1)
    gate = (consistency_scores.clamp(-1, 1) + 1) / 2
    x_task = (1 - gate.unsqueeze(1)) * x_raw + gate.unsqueeze(1) * x_smooth
    if return_components:
        return x_task, x_raw, x_smooth
    return x_task

def unsupervised_task_generator(train_idx, n_way, k_shot, m_query, features, pool_size=1000):
    device = features.device
    num_samples_per_class = k_shot + m_query

    train_idx_tensor = torch.from_numpy(train_idx)
    anchors_indices_in_train = torch.randperm(len(train_idx_tensor))[:n_way]
    selected_anchors = train_idx_tensor[anchors_indices_in_train]
    anchor_features = features[selected_anchors.to(device)]

    train_idx_set = set(train_idx)
    anchors_set = set(selected_anchors.tolist())
    potential_candidates_list = list(train_idx_set - anchors_set)

    actual_pool_size = min(pool_size, len(potential_candidates_list))
    if actual_pool_size < n_way * num_samples_per_class:
        actual_pool_size = len(potential_candidates_list)
        if actual_pool_size < n_way * num_samples_per_class:
            raise ValueError("Not enough nodes in train_idx to create a task without duplicates.")

    candidate_nodes_list = random.sample(potential_candidates_list, actual_pool_size)
    candidate_nodes = torch.tensor(candidate_nodes_list, device=device)
    candidate_features = features[candidate_nodes]

    sim_matrix = torch.matmul(anchor_features, candidate_features.T)

    used_mask = torch.zeros(actual_pool_size, dtype=torch.bool, device=device)
    sorted_sim_indices = torch.argsort(sim_matrix, dim=1, descending=True)
    samples_by_anchor_list = []

    for i in range(n_way):
        anchor_sorted_indices = sorted_sim_indices[i]
        available_indices = anchor_sorted_indices[~used_mask[anchor_sorted_indices]]
        selected_indices = available_indices[:num_samples_per_class]
        samples_by_anchor_list.append(candidate_nodes[selected_indices])
        used_mask[selected_indices] = True

    samples_by_anchor = torch.stack(samples_by_anchor_list)
    support_nodes_by_anchor = samples_by_anchor[:, :k_shot]
    query_nodes_by_anchor = samples_by_anchor[:, k_shot:]

    id_support = support_nodes_by_anchor.flatten().cpu().numpy()
    id_query = query_nodes_by_anchor.flatten().cpu().numpy()

    return id_support, id_query, selected_anchors.numpy()