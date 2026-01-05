# train_crossmodal_loso.py
# LOSO (Leave-One-Subject-Out) training script for Cross-Modal AGIN

import os
import numpy as np
import scipy.io as sio
import torch
from torch import nn
import torch.nn.functional as F
from tqdm import tqdm
from sklearn.metrics import accuracy_score
from torch_geometric.data import Data, Dataset
from torch.utils.data import DataLoader as StandardDataLoader

from cross_modal_AGIN import CrossModalAGIN, CrossModalContrastiveLoss, CrossSubjectSupConLoss


os.environ["CUDA_VISIBLE_DEVICES"] = "0"
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

torch.backends.cudnn.benchmark = True
try:
    torch.set_float32_matmul_precision('medium')
except Exception:
    pass


def zscore_fit(x):
    mu = np.mean(x, axis=0)
    sigma = np.std(x, axis=0) + 1e-7
    return mu, sigma


def zscore_apply(x, mu, sigma):
    return (x - mu) / sigma


class CrossModalEmotionDataset(Dataset):
    """
    Cross-modal emotion dataset.
    Processes EEG (62 channels) and fNIRS (36 channels: HBO + HBR fused).
    """
    def __init__(self, X_eeg=None, X_fnirs=None, Y=None, SID=None, 
                 EEG_ADJ=None, FNIRS_ADJ=None, transform=None, pre_transform=None):
        super().__init__(None, transform, pre_transform)
        self.X_eeg = X_eeg      # [S, 62, 5]
        self.X_fnirs = X_fnirs  # [S, 36, 5]
        self.Y = Y              # [S]
        self.SID = SID          # [S]
        self.EEG_ADJ = EEG_ADJ      # dict: sid -> [62, 62]
        self.FNIRS_ADJ = FNIRS_ADJ  # dict: sid -> [36, 36]

        self._eeg_edge_cache = {}
        self._fnirs_edge_cache = {}
        
        for sid in set(SID):
            # EEG edge_index
            adj_eeg = torch.tensor(EEG_ADJ[sid], dtype=torch.float32)
            adj_eeg.fill_diagonal_(0)
            idx_eeg = (adj_eeg != 0).nonzero(as_tuple=False)
            self._eeg_edge_cache[sid] = idx_eeg.t().contiguous().long() if idx_eeg.numel() > 0 else torch.empty(2, 0, dtype=torch.long)
            
            # fNIRS edge_index
            adj_fnirs = torch.tensor(FNIRS_ADJ[sid], dtype=torch.float32)
            adj_fnirs.fill_diagonal_(0)
            idx_fnirs = (adj_fnirs != 0).nonzero(as_tuple=False)
            self._fnirs_edge_cache[sid] = idx_fnirs.t().contiguous().long() if idx_fnirs.numel() > 0 else torch.empty(2, 0, dtype=torch.long)

    def len(self):
        return self.Y.shape[0]

    def get(self, idx):
        eeg_nodes = torch.tensor(self.X_eeg[idx], dtype=torch.float32)      # [62, 5]
        fnirs_nodes = torch.tensor(self.X_fnirs[idx], dtype=torch.float32)  # [36, 5]
        y = torch.tensor(int(self.Y[idx]), dtype=torch.long)
        sid = int(self.SID[idx])
        
        eeg_edge_index = self._eeg_edge_cache[sid].clone()
        fnirs_edge_index = self._fnirs_edge_cache[sid].clone()

        data = Data()
        data.eeg = eeg_nodes
        data.fnirs = fnirs_nodes
        data.eeg_edge_index = eeg_edge_index
        data.fnirs_edge_index = fnirs_edge_index
        data.y = y
        data.sid = torch.tensor(sid, dtype=torch.long)
        
        return data


def collate_fn(batch):
    """
    Custom collate function for batching EEG and fNIRS graphs.
    """
    eeg_list, fnirs_list = [], []
    eeg_edge_list, fnirs_edge_list = [], []
    y_list, sid_list = [], []
    
    eeg_offset, fnirs_offset = 0, 0
    
    for i, data in enumerate(batch):
        n_eeg = data.eeg.size(0)
        n_fnirs = data.fnirs.size(0)
        
        eeg_list.append(data.eeg)
        fnirs_list.append(data.fnirs)

        eeg_edge = data.eeg_edge_index.clone()
        if eeg_edge.numel() > 0:
            eeg_edge = eeg_edge + eeg_offset
            eeg_edge_list.append(eeg_edge)
        
        fnirs_edge = data.fnirs_edge_index.clone()
        if fnirs_edge.numel() > 0:
            fnirs_edge = fnirs_edge + fnirs_offset
            fnirs_edge_list.append(fnirs_edge)
        
        y_list.append(data.y)
        sid_list.append(data.sid)
        
        eeg_offset += n_eeg
        fnirs_offset += n_fnirs

    batch_data = Data()
    batch_data.eeg = torch.cat(eeg_list, dim=0)
    batch_data.fnirs = torch.cat(fnirs_list, dim=0)

    if len(eeg_edge_list) > 0:
        batch_data.eeg_edge_index = torch.cat(eeg_edge_list, dim=1)
    else:
        batch_data.eeg_edge_index = torch.empty(2, 0, dtype=torch.long)
    
    if len(fnirs_edge_list) > 0:
        batch_data.fnirs_edge_index = torch.cat(fnirs_edge_list, dim=1)
    else:
        batch_data.fnirs_edge_index = torch.empty(2, 0, dtype=torch.long)
    
    batch_data.y = torch.stack(y_list)
    batch_data.sid = torch.stack(sid_list)

    batch_data.eeg_batch = torch.cat([torch.full((data.eeg.size(0),), i, dtype=torch.long) 
                                       for i, data in enumerate(batch)])
    batch_data.fnirs_batch = torch.cat([torch.full((data.fnirs.size(0),), i, dtype=torch.long) 
                                         for i, data in enumerate(batch)])
    
    return batch_data


def accuracy(pred_logits: torch.Tensor, labels: torch.Tensor):
    y_pred_cls = torch.argmax(nn.Softmax(dim=1)(pred_logits), dim=1)
    return accuracy_score(labels.cpu().numpy(), y_pred_cls.cpu().numpy())


def train_one_epoch(model, dl, optimizer, ce_loss, cross_modal_loss, supcon_loss, 
                   lam_cross, lam_supcon, scaler=None, use_amp=True, max_grad_norm=1.0):
    model.train()
    total_loss, total_acc = 0.0, 0.0
    steps = 0
    
    for batch in dl:
        batch = batch.to(device, non_blocking=True)
        labels = batch.y
        sids = batch.sid
        optimizer.zero_grad()
        if use_amp and scaler is not None:
            with torch.cuda.amp.autocast():
                logits, eeg_z, fnirs_z = model(batch)
                loss_ce = ce_loss(logits, labels)

                if batch.y.size(0) > 1:
                    try:
                        loss_cross_modal = cross_modal_loss(eeg_z, fnirs_z)
                        if torch.isnan(loss_cross_modal) or torch.isinf(loss_cross_modal):
                            loss_cross_modal = torch.tensor(0.0, device=loss_ce.device)
                        else:
                            loss_cross_modal = torch.clamp(loss_cross_modal, min=0.0, max=5.0)
                    except:
                        loss_cross_modal = torch.tensor(0.0, device=loss_ce.device)
                    
                    try:
                        fused_z = (eeg_z + fnirs_z) / 2.0
                        fused_z = F.normalize(fused_z, p=2, dim=1)
                        loss_supcon = supcon_loss(fused_z, labels, sids)
                        if torch.isnan(loss_supcon) or torch.isinf(loss_supcon):
                            loss_supcon = torch.tensor(0.0, device=loss_ce.device)
                        else:
                            loss_supcon = torch.clamp(loss_supcon, min=0.0, max=5.0)
                    except:
                        loss_supcon = torch.tensor(0.0, device=loss_ce.device)
                    
                    loss = loss_ce + lam_cross * loss_cross_modal + lam_supcon * loss_supcon

                    if torch.isnan(loss) or torch.isinf(loss):
                        loss = loss_ce
                else:
                    loss = loss_ce
            
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits, eeg_z, fnirs_z = model(batch)
            loss_ce = ce_loss(logits, labels)
            
            if batch.y.size(0) > 1:
                try:
                    loss_cross_modal = cross_modal_loss(eeg_z, fnirs_z)
                    if torch.isnan(loss_cross_modal) or torch.isinf(loss_cross_modal):
                        loss_cross_modal = torch.tensor(0.0, device=loss_ce.device)
                    else:
                        loss_cross_modal = torch.clamp(loss_cross_modal, min=0.0, max=5.0)
                except:
                    loss_cross_modal = torch.tensor(0.0, device=loss_ce.device)
                
                try:
                    fused_z = (eeg_z + fnirs_z) / 2.0
                    fused_z = F.normalize(fused_z, p=2, dim=1)
                    loss_supcon = supcon_loss(fused_z, labels, sids)
                    if torch.isnan(loss_supcon) or torch.isinf(loss_supcon):
                        loss_supcon = torch.tensor(0.0, device=loss_ce.device)
                    else:
                        loss_supcon = torch.clamp(loss_supcon, min=0.0, max=5.0)
                except:
                    loss_supcon = torch.tensor(0.0, device=loss_ce.device)
                
                loss = loss_ce + lam_cross * loss_cross_modal + lam_supcon * loss_supcon
                
                if torch.isnan(loss) or torch.isinf(loss):
                    loss = loss_ce
            else:
                loss = loss_ce
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
        
        total_loss += float(loss.detach().cpu())
        total_acc += accuracy(logits.detach(), labels)
        steps += 1
    
    return total_loss / max(steps, 1), total_acc / max(steps, 1)


@torch.no_grad()
def evaluate(model, dl, use_amp=True):
    model.eval()
    total_loss, total_acc, steps = 0.0, 0.0, 0
    ce = nn.CrossEntropyLoss()
    for batch in dl:
        batch = batch.to(device, non_blocking=True)
        if use_amp:
            with torch.cuda.amp.autocast():
                logits, _, _ = model(batch)
        else:
            logits, _, _ = model(batch)
        loss = ce(logits, batch.y)
        total_loss += float(loss.detach().cpu())
        total_acc += accuracy(logits.detach(), batch.y)
        steps += 1
    return total_loss / max(steps, 1), total_acc / max(steps, 1)


def load_subject(fea_dir: str, sid: int):
    """
    Load feature data for a single subject.
    
    Returns:
        X_eeg: EEG features [S, 62, 5]
        X_fnirs: fNIRS features [S, 36, 5] (HBO + HBR concatenated)
        Y: Labels [S]
    """
    de_path = os.path.join(fea_dir, f"DE_{sid}")
    hbo_path = os.path.join(fea_dir, f"HBO_{sid}")
    hbr_path = os.path.join(fea_dir, f"HBR_{sid}")
    lab_path = os.path.join(fea_dir, f"label{sid}")
    
    Xe = sio.loadmat(de_path)["data"]     # [S, 62, 5]
    Xhbo = sio.loadmat(hbo_path)["data"]  # [S, 18, 5]
    Xhbr = sio.loadmat(hbr_path)["data"]  # [S, 18, 5]
    Y = sio.loadmat(lab_path)["data"].reshape(-1)
    _, Y = np.unique(Y, return_inverse=True)
    
    n = min(Xe.shape[0], Xhbo.shape[0], Xhbr.shape[0], Y.shape[0])
    Xe = Xe[:n]
    Xhbo = Xhbo[:n]
    Xhbr = Xhbr[:n]
    Y = Y[:n]
    
    # Fuse HBO and HBR into fNIRS
    X_fnirs = np.concatenate([Xhbo, Xhbr], axis=1).astype(np.float32)  # [n, 36, 5]
    
    return Xe.astype(np.float32), X_fnirs, Y.astype(np.int64)


def extract_submatrices(adj_98x98: np.ndarray):
    """
    Extract EEG and fNIRS sub-matrices from 98x98 adjacency matrix.
    
    Node layout:
    - 0-61: EEG (62 channels)
    - 62-97: fNIRS (36 channels: 18 HBO + 18 HBR)
    """
    eeg_adj = adj_98x98[:62, :62]     # [62, 62]
    fnirs_adj = adj_98x98[62:, 62:]   # [36, 36]
    return eeg_adj, fnirs_adj


def load_subject_adj(adj_dir: str, sid: int):
    """
    Load adjacency matrices for a single subject.
    
    Returns:
        eeg_adj: EEG adjacency matrix [62, 62]
        fnirs_adj: fNIRS adjacency matrix [36, 36]
    """
    path = os.path.join(adj_dir, f"pcc_matrix_ID{sid}_3_20.npy")
    adj = np.load(path)
    if adj.ndim == 3:
        adj = adj.mean(axis=0)
    adj = adj.astype(np.float32)
    eeg_adj, fnirs_adj = extract_submatrices(adj)
    return eeg_adj, fnirs_adj


def main():
    fea_dir = "fea"
    adj_dir = "adj"
    subjects = list(range(1, 31))
    epochs = 100
    batch_size = 64
    lr = 0.001
    weight_decay = 0.0
    lam_cross = 0.1
    lam_supcon = 0.1

    results = []

    # Data cache
    cache_eeg = {}
    cache_fnirs = {}
    cache_y = {}
    cache_eeg_adj = {}
    cache_fnirs_adj = {}
    
    print("Loading data...")
    for sid in tqdm(subjects):
        eeg, fnirs, y = load_subject(fea_dir, sid)
        cache_eeg[sid] = eeg
        cache_fnirs[sid] = fnirs
        cache_y[sid] = y
        eeg_adj, fnirs_adj = load_subject_adj(adj_dir, sid)
        cache_eeg_adj[sid] = eeg_adj
        cache_fnirs_adj[sid] = fnirs_adj

    for test_sid in subjects:
        print(f"\n{'='*60}")
        print(f"Test sub: {test_sid:02d}")
        print(f"{'='*60}")
        
        train_eeg, train_fnirs, train_y = [], [], []
        train_sid = []

        test_eeg = cache_eeg[test_sid]
        test_fnirs = cache_fnirs[test_sid]
        test_y = cache_y[test_sid]

        for sid in subjects:
            if sid == test_sid:
                continue
            train_eeg.append(cache_eeg[sid])
            train_fnirs.append(cache_fnirs[sid])
            train_y.append(cache_y[sid])
            train_sid.append(np.full(shape=(cache_y[sid].shape[0],), fill_value=sid, dtype=np.int64))

        train_eeg = np.concatenate(train_eeg, axis=0)
        train_fnirs = np.concatenate(train_fnirs, axis=0)
        train_y = np.concatenate(train_y, axis=0)
        train_sid = np.concatenate(train_sid, axis=0)
        test_sid_arr = np.full(shape=(test_y.shape[0],), fill_value=test_sid, dtype=np.int64)

        # Z-score normalization
        mu_eeg, sg_eeg = zscore_fit(train_eeg)
        mu_fnirs, sg_fnirs = zscore_fit(train_fnirs)
        train_eeg = zscore_apply(train_eeg, mu_eeg, sg_eeg)
        train_fnirs = zscore_apply(train_fnirs, mu_fnirs, sg_fnirs)
        test_eeg = zscore_apply(test_eeg, mu_eeg, sg_eeg)
        test_fnirs = zscore_apply(test_fnirs, mu_fnirs, sg_fnirs)

        # Adjacency matrix mapping
        eeg_adj_map = {sid: cache_eeg_adj[sid] for sid in subjects}
        fnirs_adj_map = {sid: cache_fnirs_adj[sid] for sid in subjects}

        # Create datasets
        train_set = CrossModalEmotionDataset(
            X_eeg=train_eeg, X_fnirs=train_fnirs, Y=train_y, SID=train_sid,
            EEG_ADJ=eeg_adj_map, FNIRS_ADJ=fnirs_adj_map
        )
        test_set = CrossModalEmotionDataset(
            X_eeg=test_eeg, X_fnirs=test_fnirs, Y=test_y, SID=test_sid_arr,
            EEG_ADJ=eeg_adj_map, FNIRS_ADJ=fnirs_adj_map
        )
        
        dl_train = StandardDataLoader(dataset=train_set, batch_size=batch_size, drop_last=True, shuffle=True,
                                      num_workers=0, pin_memory=True, collate_fn=collate_fn)
        dl_test = StandardDataLoader(dataset=test_set, batch_size=batch_size,
                                     num_workers=0, pin_memory=True, collate_fn=collate_fn)

        model = CrossModalAGIN(num_classes=4, proj_dim=128, dropout=0.6).to(device)
        
        def init_weights(m):
            if isinstance(m, nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    torch.nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Sequential):
                for layer in m:
                    init_weights(layer)
        
        model.apply(init_weights)
        
        try:
            model = torch.compile(model)
        except Exception:
            pass

        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        ce_loss = nn.CrossEntropyLoss()
        cross_modal_loss = CrossModalContrastiveLoss(temperature=0.07)
        supcon_loss = CrossSubjectSupConLoss(temperature=0.07)
        scaler = torch.cuda.amp.GradScaler() if device.type == 'cuda' else None

        best_acc = 0.0
        best_model_state = None
        
        for ep in range(1, epochs + 1):
            tr_loss, tr_acc = train_one_epoch(
                model, dl_train, optimizer, ce_loss, cross_modal_loss, supcon_loss,
                lam_cross, lam_supcon, scaler=scaler, use_amp=(scaler is not None), 
                max_grad_norm=1.0
            )
            val_loss, val_acc = evaluate(model, dl_test, use_amp=(scaler is not None))

            if val_acc > best_acc:
                best_acc = val_acc
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            print(f"SID {test_sid:02d} | Epoch {ep:03d} | Train loss {tr_loss:.4f} acc {tr_acc:.4f} | Val loss {val_loss:.4f} acc {val_acc:.4f}")

        if best_model_state is not None:
            model.load_state_dict(best_model_state)

        results.append(best_acc)
        print(f"Test SID {test_sid:02d} best acc: {best_acc:.4f}")

    results = np.array(results)
    print("\n" + "="*60)
    print("LOSO result:")
    print("="*60)
    print("Each sub result:", results)
    print(f"Acc result: {results.mean():.4f} +/- {results.std():.4f}")
    np.save("loso_crossmodal_acc.npy", results)


if __name__ == "__main__":
    main()
