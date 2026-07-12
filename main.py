import argparse, os
import math
import torch
import torch.nn.functional as F
import random
import numpy as np
from data_split import *
import time
from utils import *
from models import *
import os

def get_parser():
    parser = argparse.ArgumentParser(description='LIGT v5')
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--dataset', default='Cora')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--n_way', type=int, default=2)
    parser.add_argument('--k_shot', type=int, default=5)
    parser.add_argument('--m_qry', type=int, default=10)
    parser.add_argument('--test_episodes', type=int, default=100)
    parser.add_argument('--epochs', type=int, default=10000)
    parser.add_argument('--lr', type=float, default=0.0002)
    parser.add_argument('--patience', type=int, default=None)
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--dropout', type=float, default=None)
    parser.add_argument('--nhead', type=int, default=4)
    parser.add_argument('--nlayers', type=int, default=2)
    parser.add_argument('--max_neighbors', type=int, default=30)
    parser.add_argument('--drop_label', type=float, default=0.2)
    parser.add_argument('--input_noise', type=float, default=0.02)
    parser.add_argument('--drop_edge', type=float, default=0.2)
    parser.add_argument('--con_weight', type=float, default=0.5)
    parser.add_argument('--pool_size', type=int, default=4096)
    return parser

def fast_create_sampled_padded_adj_optimized(full_adj_tensor, neighbor_counts, max_neighbors, device):
    num_nodes = full_adj_tensor.shape[0]
    batch_size = 8192
    final_padded_adj = torch.full((num_nodes, max_neighbors), -1, dtype=torch.long, device=device)
    for start_idx in range(0, num_nodes, batch_size):
        end_idx = min(start_idx + batch_size, num_nodes)
        batch_adj = full_adj_tensor[start_idx:end_idx].to(device)
        batch_counts = neighbor_counts[start_idx:end_idx].to(device)
        batch_result = batch_adj[:, :max_neighbors]
        high_degree_mask_batch = (batch_counts > max_neighbors)
        high_degree_indices_in_batch = torch.where(high_degree_mask_batch)[0]
        if len(high_degree_indices_in_batch) > 0:
            nodes_to_sample_adj = batch_adj[high_degree_indices_in_batch]
            nodes_to_sample_counts = batch_counts[high_degree_indices_in_batch]
            rand_vals = torch.rand_like(nodes_to_sample_adj, dtype=torch.float32)
            col_indices = torch.arange(nodes_to_sample_adj.shape[1], device=device).unsqueeze(0).expand_as(
                nodes_to_sample_adj)
            valid_neighbor_mask = (col_indices < nodes_to_sample_counts.unsqueeze(1))
            rand_vals[~valid_neighbor_mask] = -1.0
            _, perm = rand_vals.topk(k=max_neighbors, dim=1)
            sampled_neighbors = torch.gather(nodes_to_sample_adj, 1, perm)
            batch_result[high_degree_indices_in_batch] = sampled_neighbors
        final_padded_adj[start_idx:end_idx] = batch_result
    return final_padded_adj

def get_subgraph_batch(data_x, full_padded_adj, support_np, query_np, device):
    task_idx = np.concatenate([support_np, query_np])
    task_idx_t = torch.from_numpy(task_idx).to(device)
    batch_adj_global = full_padded_adj[task_idx_t]
    flat_neighbors = batch_adj_global.flatten()
    valid_neighbors = flat_neighbors[flat_neighbors >= 0]
    unique_nodes = torch.cat([task_idx_t, valid_neighbors]).unique()
    num_sub_nodes = unique_nodes.size(0)
    sub_x = data_x[unique_nodes]
    sub_global_adj = full_padded_adj[unique_nodes]
    flat_sub_adj = sub_global_adj.flatten()
    valid_mask = (flat_sub_adj >= 0)
    valid_global_neighbors = flat_sub_adj[valid_mask]
    local_indices = torch.searchsorted(unique_nodes, valid_global_neighbors)
    local_indices = torch.clamp(local_indices, max=num_sub_nodes - 1)
    is_present = (unique_nodes[local_indices] == valid_global_neighbors)
    new_adj_flat = torch.full_like(flat_sub_adj, -1)
    final_mask_in_valid = is_present
    temp_valid_mapped = torch.full((valid_global_neighbors.size(0),), -1, device=device, dtype=torch.long)
    temp_valid_mapped[final_mask_in_valid] = local_indices[final_mask_in_valid]
    new_adj_flat[valid_mask] = temp_valid_mapped
    sub_adj = new_adj_flat.view(*sub_global_adj.shape)
    local_support = torch.searchsorted(unique_nodes, torch.from_numpy(support_np).to(device))
    local_query = torch.searchsorted(unique_nodes, torch.from_numpy(query_np).to(device))
    return sub_x, sub_adj, local_support, local_query

def calc_contrastive_loss(q_feats, s_feats, n_way, k_shot, m_qry, temperature=0.1):
    logits = torch.matmul(q_feats, s_feats.t()) / temperature
    device = q_feats.device
    query_labels = torch.arange(n_way, device=device).repeat_interleave(m_qry)
    support_labels = torch.arange(n_way, device=device).repeat_interleave(k_shot)
    mask = torch.eq(query_labels.unsqueeze(1), support_labels.unsqueeze(0)).float()
    exp_logits = torch.exp(logits)
    denominator = exp_logits.sum(dim=1)
    log_prob = logits - torch.log(denominator + 1e-8).unsqueeze(1)
    loss_per_query = -(mask * log_prob).sum(dim=1) / (mask.sum(dim=1) + 1e-8)
    return loss_per_query.mean()

if __name__ == '__main__':
    parser = get_parser()
    try:
        args = parser.parse_args()
    except:
        args = parser.parse_args([])

    dataset_params = get_dataset_hyperparams(args.dataset)
    if args.patience is None:
        args.patience = dataset_params['patience']
    if args.dropout is None:
        args.dropout = dataset_params['dropout']

    print(args)

    device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    data, train_idx, id_by_class, train_class, dev_class, test_class, full_adj_tensor, neighbor_counts = split(
        args.dataset)
    all_nodes_idx = np.arange(data.num_nodes)

    adaptive_features, _, _ = precompute_adaptive_task_features(data, return_components=True)
    task_features = adaptive_features.to(device)

    if args.dataset == 'dblp':
        data.edge_index = data.edge_index.to(device)
        data.y = data.y.to(device)
        data.x = data.x.to(device)
    else:
        data = data.to(device)

    def test(model, eval_class, global_padded_adj):
        model.eval()
        test_acc_all = []
        with torch.no_grad():
            for i in range(args.test_episodes):
                support_np, query_np, _ = test_task_generator(
                    id_by_class, eval_class, args.n_way, args.k_shot, args.m_qry
                )

                sub_x, sub_adj, sub_support, sub_query = get_subgraph_batch(
                    data.x, global_padded_adj, support_np, query_np, device
                )

                sub_x = sub_x - sub_x.mean(dim=0, keepdim=True)

                logits, _ = model(sub_x, sub_adj, sub_support, sub_query,
                                  drop_label_prob=0.0, input_noise_std=0.0)

                labels = torch.arange(args.n_way, device=device).repeat_interleave(args.m_qry)
                acc_test = accuracy(logits, labels)
                test_acc_all.append(acc_test.item())

        m, s = np.mean(test_acc_all), np.std(test_acc_all)
        interval = 1.96 * (s / np.sqrt(len(test_acc_all)))
        print(f'Test Results: Acc_mean = {m:.4f}, Acc_std = {s:.4f}, 95% interval = {interval:.4f}')
        return m, s, interval

    def train_eval(task_features_for_gen):
        model = LabelInjectedTransformer(
            feature_dim=data.num_features,
            hidden_dim=args.hidden_dim,
            n_way=args.n_way,
            k_shot=args.k_shot,
            m_qry=args.m_qry,
            dropout=args.dropout,
            nhead=args.nhead,
            nlayers=args.nlayers,
            num_ensembles=3
        )

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

        model.to(device)
        best_dev_acc, stop_cnt, best_epoch = 0, 0, 0
        time_begin = time.time()

        sampler = fast_create_sampled_padded_adj_optimized
        global_padded_adj = sampler(full_adj_tensor, neighbor_counts, args.max_neighbors, device)

        for epoch in range(args.epochs):
            model.train()

            if epoch > 0 and epoch % 50 == 0 and args.dataset != 'ogbn-arxiv':
                global_padded_adj = sampler(full_adj_tensor, neighbor_counts, args.max_neighbors, device)

            optimizer.zero_grad()
            support_np, query_np, _ = unsupervised_task_generator(all_nodes_idx, args.n_way, args.k_shot,
                                                                  args.m_qry, task_features_for_gen,
                                                                  pool_size=args.pool_size)

            sub_x, sub_adj, sub_support, sub_query = get_subgraph_batch(
                data.x, global_padded_adj, support_np, query_np, device
            )

            sub_x = sub_x - sub_x.mean(dim=0, keepdim=True)

            if args.drop_edge > 0:
                mask = torch.rand_like(sub_adj.float()) < args.drop_edge
                sub_adj[mask & (sub_adj != -1)] = -1

            avg_logits, contrastive_feats_list = model(sub_x, sub_adj, sub_support, sub_query,
                                                       drop_label_prob=args.drop_label,
                                                       input_noise_std=args.input_noise)

            labels = torch.arange(args.n_way, device=device).repeat_interleave(args.m_qry)

            ce_loss = F.cross_entropy(avg_logits, labels, label_smoothing=0.1)

            con_loss = 0
            for (q_f, s_f) in contrastive_feats_list:
                con_loss += calc_contrastive_loss(q_f, s_f, args.n_way, args.k_shot, args.m_qry)

            loss = ce_loss + args.con_weight * (con_loss / len(contrastive_feats_list))

            if not torch.isnan(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

            acc_train = accuracy(avg_logits, labels)
            loss_val = loss.item()

            if epoch % 100 == 0:
                print(f'\nEpoch = {epoch:4d}, Loss = {loss_val:.4f}, Train_Acc = {acc_train:.4f}')

            if epoch > 0 and epoch % 20 == 0:
                dev_acc, _, _ = test(model, dev_class, global_padded_adj)
                if dev_acc > best_dev_acc:
                    best_dev_acc = dev_acc
                    best_epoch = epoch
                    stop_cnt = 0
                    torch.save(model.state_dict(), 'best_model_ligt_v5.pth')
                else:
                    stop_cnt += 1
                if stop_cnt > args.patience:
                    print(f'Early stopping! Time: {time.time() - time_begin:.2f}s, Best epoch: {best_epoch}')
                    break

        print("=" * 40)
        print("Loading best model from epoch", best_epoch)
        model.load_state_dict(torch.load('best_model_ligt_v5.pth'))

        acc, std, interval = test(model, test_class, global_padded_adj)
        print("=" * 40)
        return acc, std, interval

    acc_mean, acc_std, acc_interval = [], [], []
    for run in range(5):
        print(f"\n\nStarting Run {run + 1}")
        m, s, interval = train_eval(task_features)
        acc_mean.append(m)
        acc_std.append(s)
        acc_interval.append(interval)

    print("****" * 20)
    print(f"Final results:")
    print(f"Final Acc: {np.mean(acc_mean):.4f}")
    print(f"Final Acc Std Dev: {np.std(acc_mean):.4f}")
    print(f"Final 95% Interval: {np.mean(acc_interval):.4f}")