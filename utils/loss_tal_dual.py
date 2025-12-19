import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.general import xywh2xyxy
from utils.metrics import bbox_iou
from utils.tal.anchor_generator import dist2bbox, make_anchors, bbox2dist
from utils.tal.assigner import TaskAlignedAssigner
from utils.torch_utils import de_parallel

USE_MPDIoU = True

def smooth_BCE(eps=0.1): 
    return 1.0 - 0.5 * eps, 0.5 * eps

class FocalLoss(nn.Module):
    def __init__(self, loss_fcn, gamma=1.5, alpha=0.25):
        super().__init__()
        self.loss_fcn = loss_fcn
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = loss_fcn.reduction
        self.loss_fcn.reduction = "none"

    def forward(self, pred, true):
        loss = self.loss_fcn(pred, true)
        pred_prob = torch.sigmoid(pred)
        p_t = true * pred_prob + (1 - true) * (1 - pred_prob)
        alpha_factor = true * self.alpha + (1 - true) * (1 - self.alpha)
        modulating_factor = (1.0 - p_t) ** self.gamma
        loss *= alpha_factor * modulating_factor
        if self.reduction == "mean": return loss.mean()
        elif self.reduction == "sum": return loss.sum()
        else: return loss

class BboxLoss(nn.Module):
    def __init__(self, reg_max, use_dfl=False):
        super().__init__()
        self.reg_max = reg_max
        self.use_dfl = use_dfl
        self.last_print_epoch = -1 
        self.val_print_counter = 0

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask, target_labels, epoch=0):
        bbox_weight = torch.masked_select(target_scores.sum(-1), fg_mask).unsqueeze(-1)
        pbox = pred_bboxes[fg_mask]
        tbox = target_bboxes[fg_mask]
        tlabel = target_labels[fg_mask].view(-1).long()
        
        # ================= SAGCv7.5: The Extremes Configuration =================
        # Objectives:
        # 1. S-series (S1-S3): Force ratio > 0.99 (Solve low Precision issue)
        # 2. Classic Group (P-series+HIZ): HIZ < 0.91 (Solve low Recall issue), P-series -> 1.0
        
        t_w = tbox[:, 2] - tbox[:, 0]
        t_h = tbox[:, 3] - tbox[:, 1]
        obj_scale = torch.sqrt(t_w * t_h)
        
        # Labels: 6=S1, 7=S2, 8=S3
        is_s_series = (tlabel == 6) | (tlabel == 7) | (tlabel == 8)
        is_others = ~is_s_series
        
        ratio = torch.ones_like(obj_scale)
        
        # -------------------------------------------------------------
        # Track A: Classic Group (P-series, HIZ, Schmorl)
        # Strategy: Steep Sigmoid
        # -------------------------------------------------------------
        if is_others.sum() > 0:
            scales_a = obj_scale[is_others]
            
            # Parameters: 
            # k=2.5 (Steep): Keep HIZ (avg scale 2.8) around 0.90, allow P1 (avg scale 3.9) to rise
            # x0=4.5: Pivot point ensures small objects stay on the left (lower ratio)
            k_a = 2.5
            x0_a = 4.5
            
            sig_a = 1.0 / (1.0 + torch.exp(-k_a * (scales_a - x0_a)))
            ratio[is_others] = 0.90 + (1.00 - 0.90) * sig_a

        # -------------------------------------------------------------
        # Track B: S-series (S1, S2, S3)
        # Strategy: Strict Constraint (Start from 0.99)
        # -------------------------------------------------------------
        if is_s_series.sum() > 0:
            scales_b = obj_scale[is_s_series]
            
            # Parameters: 
            # Range: [0.99, 1.00] -> Even if S1 is small (2.8), ratio remains >= 0.99
            # This strong constraint is designed to boost Precision for S-series.
            k_b = 2.0
            x0_b = 3.0
            
            sig_b = 1.0 / (1.0 + torch.exp(-k_b * (scales_b - x0_b)))
            ratio[is_s_series] = 0.99 + (1.00 - 0.99) * sig_b

        # =========================================================================
        
        # ================= Advanced Print Logic =================
        is_val_mode = not self.training
        should_print = False
        prefix = ""
        
        # 1. Val/Test mode: Print first 5 batches
        if is_val_mode:
            if self.val_print_counter < 5:
                should_print = True
                prefix = f"[Val/Test Analysis - Batch {self.val_print_counter}]"
                self.val_print_counter += 1
                
        # 2. Train mode: Print more frequently in early epochs (0, 10), then every 50 epochs
        elif self.training:
            self.val_print_counter = 0 
            
            # Key epochs: 0, 10, 50, 100, 200...
            is_key_epoch = (epoch == 0) or (epoch == 10) or (epoch % 50 == 0)
            
            if is_key_epoch and (epoch != self.last_print_epoch):
                should_print = True
                prefix = f"[Train Epoch {epoch}]"
                self.last_print_epoch = epoch

        if fg_mask.sum() > 0 and should_print:
            try:
                print(f"\n{prefix} SAGCv7.5 (Group A: Steep[0.9-1.0] | Group B: Strict[0.99+]):")
                unique_labels = tlabel.unique()
                class_names = ["P1", "P2", "P3", "P4", "P5", "HIZ", "S1", "S2", "S3", "Schmorl"]
                print(f"   {'Class':<7} | {'Avg Scale':<10} | {'Avg Ratio':<10} | {'Track':<10}")
                print("-" * 65)
                for c in unique_labels:
                    cid = int(c.item())
                    if cid < len(class_names):
                        c_name = class_names[cid]
                        c_ratios = ratio[tlabel == c]
                        c_scales = obj_scale[tlabel == c]
                        
                        track = "Strict-S" if (cid >=6 and cid <=8) else "Steep-Cls"
                        print(f"   {c_name:<7} | {c_scales.mean().item():<10.1f} | {c_ratios.mean().item():<10.3f} | {track:<10}")
                print("-" * 65)
            except Exception:
                pass

        x1p, y1p, x2p, y2p = pbox[:, 0], pbox[:, 1], pbox[:, 2], pbox[:, 3]
        x1g, y1g, x2g, y2g = tbox[:, 0], tbox[:, 1], tbox[:, 2], tbox[:, 3]
        w, h = x2g - x1g, y2g - y1g
        d1 = (x1p - x1g) ** 2 + (y1p - y1g) ** 2
        d2 = (x2p - x2g) ** 2 + (y2p - y2g) ** 2
        
        w1, h1 = x2p - x1p, y2p - y1p
        w2, h2 = w, h
        cx1, cy1 = (x1p + x2p) / 2, (y1p + y2p) / 2
        cx2, cy2 = (x1g + x2g) / 2, (y1g + y2g) / 2
        
        b1_x1, b1_x2 = cx1 - w1 * ratio / 2, cx1 + w1 * ratio / 2
        b1_y1, b1_y2 = cy1 - h1 * ratio / 2, cy1 + h1 * ratio / 2
        b2_x1, b2_x2 = cx2 - w2 * ratio / 2, cx2 + w2 * ratio / 2
        b2_y1, b2_y2 = cy2 - h2 * ratio / 2, cy2 + h2 * ratio / 2
        
        inter = (torch.min(b1_x2, b2_x2) - torch.max(b1_x1, b2_x1)).clamp(0) * \
                (torch.min(b1_y2, b2_y2) - torch.max(b1_y1, b2_y1)).clamp(0)
        
        union = w1 * h1 * ratio * ratio + w2 * h2 * ratio * ratio - inter + 1e-7
        inner_iou = inter / union
        
        mpdiou = inner_iou - d1 / (w ** 2 + h ** 2 + 1e-7) - d2 / (w ** 2 + h ** 2 + 1e-7)
        mpdiou = mpdiou.unsqueeze(-1)

        loss_iou = 1.0 - mpdiou
        loss_iou *= bbox_weight
        loss_iou = loss_iou.sum() / target_scores_sum

        if self.use_dfl:
            bbox_mask = fg_mask.unsqueeze(-1).repeat([1, 1, 4])
            dist_mask = fg_mask.unsqueeze(-1).repeat([1, 1, (self.reg_max + 1) * 4])
            pred_dist_pos = torch.masked_select(pred_dist, dist_mask).view(-1, 4, self.reg_max + 1)
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.reg_max)
            target_ltrb_pos = torch.masked_select(target_ltrb, bbox_mask).view(-1, 4)
            loss_dfl = self._df_loss(pred_dist_pos, target_ltrb_pos) * bbox_weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            loss_dfl = torch.tensor(0.0).to(pred_dist.device)

        return loss_iou, loss_dfl, mpdiou
    
    def _df_loss(self, pred_dist, target):
        target_left = target.to(torch.long)
        target_right = target_left + 1
        weight_left = target_right.to(torch.float) - target
        weight_right = 1 - weight_left
        loss_left = F.cross_entropy(pred_dist.view(-1, self.reg_max + 1), target_left.view(-1), reduction="none").view(
            target_left.shape) * weight_left
        loss_right = F.cross_entropy(pred_dist.view(-1, self.reg_max + 1), target_right.view(-1),
                                     reduction="none").view(target_left.shape) * weight_right
        return (loss_left + loss_right).mean(-1, keepdim=True)

class ComputeLoss:
    def __init__(self, model, use_dfl=True):
        device = next(model.parameters()).device
        h = model.hyp
        BCEcls = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([h["cls_pw"]], device=device), reduction='none')
        self.cp, self.cn = smooth_BCE(eps=h.get("label_smoothing", 0.0))
        g = h["fl_gamma"]
        if g > 0:
            BCEcls = FocalLoss(BCEcls, g)

        m = de_parallel(model).model[-1]
        self.balance = {3: [4.0, 1.0, 0.4]}.get(m.nl, [4.0, 1.0, 0.25, 0.06, 0.02])
        self.BCEcls = BCEcls
        self.hyp = h
        self.stride = m.stride
        self.nc = m.nc
        self.nl = m.nl
        self.no = m.no
        self.reg_max = m.reg_max
        self.device = device
        self.assigner = TaskAlignedAssigner(topk=int(os.getenv('YOLOM', 10)), num_classes=self.nc, alpha=float(os.getenv('YOLOA', 0.5)), beta=float(os.getenv('YOLOB', 6.0)))
        self.assigner2 = TaskAlignedAssigner(topk=int(os.getenv('YOLOM', 10)), num_classes=self.nc, alpha=float(os.getenv('YOLOA', 0.5)), beta=float(os.getenv('YOLOB', 6.0)))
        self.bbox_loss = BboxLoss(m.reg_max - 1, use_dfl=use_dfl).to(device)
        self.bbox_loss2 = BboxLoss(m.reg_max - 1, use_dfl=use_dfl).to(device)
        self.proj = torch.arange(m.reg_max).float().to(device)
        self.use_dfl = use_dfl

    def preprocess(self, targets, batch_size, scale_tensor):
        if targets.shape[0] == 0:
            out = torch.zeros(batch_size, 0, 5, device=self.device)
        else:
            i = targets[:, 0]
            _, counts = i.unique(return_counts=True)
            out = torch.zeros(batch_size, counts.max(), 5, device=self.device)
            for j in range(batch_size):
                matches = i == j
                n = matches.sum()
                if n:
                    out[j, :n] = targets[matches, 1:]
            out[..., 1:5] = xywh2xyxy(out[..., 1:5].mul_(scale_tensor))
        return out

    def bbox_decode(self, anchor_points, pred_dist):
        if self.use_dfl:
            b, a, c = pred_dist.shape
            pred_dist = pred_dist.view(b, a, 4, c // 4).softmax(3).matmul(self.proj.type(pred_dist.dtype))
        return dist2bbox(pred_dist, anchor_points, xywh=False)

    def __call__(self, p, targets, img=None, epoch=0):
        loss = torch.zeros(3, device=self.device)
        feats = p[1][0] if isinstance(p, tuple) else p[0]
        feats2 = p[1][1] if isinstance(p, tuple) else p[1]
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split((self.reg_max * 4, self.nc), 1)
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()
        pred_distri2, pred_scores2 = torch.cat([xi.view(feats2[0].shape[0], self.no, -1) for xi in feats2], 2).split((self.reg_max * 4, self.nc), 1)
        pred_scores2 = pred_scores2.permute(0, 2, 1).contiguous()
        pred_distri2 = pred_distri2.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        batch_size, grid_size = pred_scores.shape[:2]
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        targets = self.preprocess(targets, batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0)

        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)
        pred_bboxes2 = self.bbox_decode(anchor_points, pred_distri2)

        target_labels, target_bboxes, target_scores, fg_mask = self.assigner(
            pred_scores.detach().sigmoid(), (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor, gt_labels, gt_bboxes, mask_gt)
        target_labels2, target_bboxes2, target_scores2, fg_mask2 = self.assigner2(
            pred_scores2.detach().sigmoid(), (pred_bboxes2.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor, gt_labels, gt_bboxes, mask_gt)

        target_bboxes /= stride_tensor
        target_scores_sum = max(target_scores.sum(), 1)
        target_bboxes2 /= stride_tensor
        target_scores_sum2 = max(target_scores2.sum(), 1)

        loss[1] = self.BCEcls(pred_scores, target_scores.to(dtype)).sum() / target_scores_sum
        loss[1] *= 0.25
        loss[1] += self.BCEcls(pred_scores2, target_scores2.to(dtype)).sum() / target_scores_sum2

        if fg_mask.sum():
            loss[0], loss[2], iou = self.bbox_loss(pred_distri, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask, target_labels, epoch=epoch)
            loss[0] *= 0.25
            loss[2] *= 0.25
        
        if fg_mask2.sum():
            loss0_, loss2_, iou2 = self.bbox_loss2(pred_distri2, pred_bboxes2, anchor_points, target_bboxes2, target_scores2, target_scores_sum2, fg_mask2, target_labels2, epoch=epoch)
            loss[0] += loss0_
            loss[2] += loss2_

        loss[0] *= 7.5
        loss[1] *= 0.5
        loss[2] *= 1.5

        return loss.sum() * batch_size, loss.detach()