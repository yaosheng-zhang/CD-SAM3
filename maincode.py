# -*- coding: utf-8 -*-
"""
2025年12月11日 修正增强版
官方 Perception Encoder (PE-Core-L14-336) + SAM3 多概念分割
逻辑修复：准确区分 新增/消失/属性变化
"""

import os
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt

# ============================== 1. 官方PE加载 ==============================
import core.vision_encoder.pe as pe
import core.vision_encoder.transforms as transforms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 请修改这里的模型路径 ---
local_checkpoint_path = r"E:\work\roof-detect\model\PE\PE-Core-L14-336.pt"

model = pe.VisionTransformer.from_config(
    "PE-Core-L14-336",
    pretrained=False,
    checkpoint_path=local_checkpoint_path
).to(device).eval()

preprocess = transforms.get_image_transform(model.image_size)
print("Official PE-Core-L14-336 loaded!")


# ============================== 2. SAM3 加载 ==============================
from transformers import Sam3Processor, Sam3Model

# --- 请修改这里的模型路径 ---
LOCAL_SAM_PATH = r"E:\work\roof-detect\model\sam3"

sam3_model = Sam3Model.from_pretrained(LOCAL_SAM_PATH).to(device)
sam3_processor = Sam3Processor.from_pretrained(LOCAL_SAM_PATH)
sam3_model.eval()
print("SAM3 loaded successfully!")


class Sam3MaskGenerator:
    def __init__(self, pred_iou_thresh=0.5):
        self.pred_iou_thresh = pred_iou_thresh
        # 针对屋顶/建筑优化的提示词
        self.concepts = ["land"]

    @torch.no_grad()
    def generate_onlyMask_Embed(self, image_cv: np.ndarray):
        pil_img = Image.fromarray(cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB))
        H, W = image_cv.shape[:2]

        all_masks = []
        all_scores = []

        for concept in self.concepts:
            try:
                inputs = sam3_processor(images=pil_img, text=concept, return_tensors="pt").to(device)
                outputs = sam3_model(**inputs)
                results = sam3_processor.post_process_instance_segmentation(
                    outputs, threshold=self.pred_iou_thresh, target_sizes=[(H, W)]
                )[0]
                masks = results["masks"].cpu().numpy() # (N, H, W)
                scores = results["scores"].cpu().numpy()
            except Exception as e:
                continue

            if len(masks) > 0:
                # 再次过滤低置信度
                keep = scores > self.pred_iou_thresh
                if keep.sum() > 0:
                    all_masks.extend(masks[keep])
                    all_scores.extend(scores[keep])

        if len(all_masks) == 0:
            return np.array([], dtype=bool)

        # 简单NMS去重 (IoU > 0.7 视为重复)
        masks_np = np.stack(all_masks)
        scores_np = np.array(all_scores)
        
        order = np.argsort(-scores_np)
        keep_indices = []
        
        for idx in order:
            m_curr = masks_np[idx]
            is_dup = False
            for k in keep_indices:
                m_kept = masks_np[k]
                intersection = np.sum(m_curr & m_kept)
                union = np.sum(m_curr | m_kept)
                if union > 0 and (intersection / union) > 0.7:
                    is_dup = True
                    break
            if not is_dup:
                keep_indices.append(idx)

        final_masks = masks_np[keep_indices].astype(bool)
        return final_masks


# ============================== 3. 特征提取工具 ==============================

@torch.no_grad()
def get_pe_features_official(img_cv: np.ndarray):
    """提取粗粒度（用于匹配）和细粒度（用于变化检测）特征"""
    pil = Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))
    inp = preprocess(pil).unsqueeze(0).to(device)

    with torch.autocast("cuda"):
        # Layer -3: 语义较强，适合定位和匹配
        coarse = model.forward_features(inp, layer_idx=-3, strip_cls_token=True)
        # Layer -2: 细节比-3多，但比-1稳定（-1太容易受光照影响）
        fine = model.forward_features(inp, layer_idx=-2, strip_cls_token=True)

    _, N, C = coarse.shape
    grid = int(N ** 0.5)
    
    # 调整维度为 (C, H_feat, W_feat)
    coarse = coarse.permute(0, 2, 1).reshape(1, C, grid, grid).squeeze(0)
    fine = fine.permute(0, 2, 1).reshape(1, C, grid, grid).squeeze(0)

    return coarse, fine


def extract_feat_by_mask(feat_map, mask, H, W):
    """
    给定特征图和原图尺寸的Mask，提取Mask区域内的平均特征向量
    """
    C = feat_map.shape[0]
    # 将特征图双线性插值放大到原图尺寸
    feat_up = F.interpolate(feat_map.unsqueeze(0), size=(H, W), mode='bilinear', align_corners=False).squeeze(0)
    
    m_tensor = torch.from_numpy(mask).to(device)
    pixel_count = m_tensor.sum()
    
    if pixel_count < 10: # 忽略极小噪声
        return torch.zeros(C, device=device)
    
    # 提取 Mask 区域特征并取平均
    # (C, H, W) -> mask -> (C, N) -> mean -> (C,)
    masked_feat = feat_up[:, m_tensor].mean(dim=1)
    
    return F.normalize(masked_feat, dim=0)


def extract_batch_feats(masks, feat_map, H, W):
    """批量提取特征"""
    if len(masks) == 0:
        return torch.empty((0, feat_map.shape[0]), device=device)
    
    feats = []
    for m in masks:
        feats.append(extract_feat_by_mask(feat_map, m, H, W))
    return torch.stack(feats)


# ============================== 4. 核心逻辑：A/B 对比 ==============================
def process_a_b_directories(dir_a: str, dir_b: str, result_dir: str = "./results_refined"):
    os.makedirs(os.path.join(result_dir, "binary"), exist_ok=True)
    os.makedirs(os.path.join(result_dir, "heatmap"), exist_ok=True)

    supported_ext = ('.jpg', '.jpeg', '.png', '.bmp', '.tif')
    img_files = sorted([f for f in os.listdir(dir_a) if f.lower().endswith(supported_ext)])
    
    gen = Sam3MaskGenerator(pred_iou_thresh=0.4)

    print(f"Starting processing. Results will be saved to {result_dir}")

    for filename in img_files:
        path_a = os.path.join(dir_a, filename)
        path_b = os.path.join(dir_b, filename)

        if not os.path.exists(path_b):
            continue

        print(f"\nProcessing: {filename}")
        img1 = cv2.imread(path_a) # A: 旧图
        img2 = cv2.imread(path_b) # B: 新图
        
        if img1 is None or img2 is None: continue
        H, W = img1.shape[:2]

        # 1. 提取 Mask
        masks1 = gen.generate_onlyMask_Embed(img1)
        masks2 = gen.generate_onlyMask_Embed(img2)
        
        print(f"   Objects found - A: {len(masks1)}, B: {len(masks2)}")

        # 2. 提取 PE 特征
        coarse1, fine1 = get_pe_features_official(img1)
        coarse2, fine2 = get_pe_features_official(img2)

        # 3. 计算用于“身份匹配”的特征向量
        vecs1 = extract_batch_feats(masks1, coarse1, H, W)
        vecs2 = extract_batch_feats(masks2, coarse2, H, W)

        # 4. 匹配过程 (Matching)
        # 我们寻找 A 中的物体是否在 B 中依然存在
        matched_indices_1 = set()
        matched_indices_2 = set()
        matches = [] # List of (idx1, idx2)

        if len(vecs1) > 0 and len(vecs2) > 0:
            # 计算语义相似度矩阵
            sim_matrix = torch.mm(vecs1, vecs2.t()) # (N1, N2)
            
            for i in range(len(masks1)):
                best_match_idx = -1
                best_score = -1.0
                
                for j in range(len(masks2)):
                    # 几何 IoU
                    m1, m2 = masks1[i], masks2[j]
                    intersection = np.sum(m1 & m2)
                    union = np.sum(m1 | m2)
                    iou = intersection / (union + 1e-6)
                    
                    # 语义相似度
                    sem_sim = sim_matrix[i, j].item()
                    
                    # 综合分数 (如果IoU很小，说明位置变了，可能不是同一个物体)
                    # 权重分配：位置很重要，但允许一点位移
                    if iou > 0.05: 
                        score = 0.4 * iou + 0.6 * sem_sim
                        if score > best_score:
                            best_score = score
                            best_match_idx = j
                
                # 判定阈值 (如果分数太低，说明A中的这个物体在B中找不到了 -> 消失)
                if best_score > 0.45:
                    matches.append((i, best_match_idx))
                    matched_indices_1.add(i)
                    matched_indices_2.add(best_match_idx)

        # 5. 生成变化热力图 (Heatmap)
        heatmap = np.zeros((H, W), dtype=np.float32)

        # --- Case A: 消失的物体 (Gone) ---
        # 存在于 A，但未匹配到 B
        for i, mask in enumerate(masks1):
            if i not in matched_indices_1:
                # 判定为消失，变化程度设为 1.0 (高亮)
                heatmap[mask] = 1.0
        
        # --- Case B: 新增的物体 (New) ---
        # 存在于 B，但未匹配到 A
        for j, mask in enumerate(masks2):
            if j not in matched_indices_2:
                # 判定为新增，变化程度设为 1.0
                heatmap[mask] = 1.0

        # --- Case C: 存在的物体发生属性变化 (Changed Attribute) ---
        # 比如：屋顶翻新、颜色改变
        for i, j in matches:
            # 提取细粒度特征进行比较
            f1 = extract_feat_by_mask(fine1, masks1[i], H, W)
            f2 = extract_feat_by_mask(fine2, masks2[j], H, W)
            
            # 余弦距离 [0, 2]，0表示完全一样
            dist = 1.0 - torch.dot(f1, f2).item()
            
            # 变化阈值：如果小于 0.35 认为是光照误差或无变化
            # 如果大于 0.35 认为是材质/外观变了
            if dist > 0.35:
                # 在并集区域高亮
                u_mask = masks1[i] | masks2[j]
                # 归一化热力值，dist通常在 0.3~0.8 之间
                val = min((dist - 0.2) * 2.0, 1.0) 
                heatmap[u_mask] = np.maximum(heatmap[u_mask], val)

        # 6. 保存结果
        # 转为 0-255 热力图
        heatmap_vis = (np.clip(heatmap, 0, 1) * 255).astype(np.uint8)
        
        # 二值化：固定阈值，不再使用 Otsu
        # 只有置信度 > 0.4 (即 heatmap 值 > 100) 的才算变化
        _, binary = cv2.threshold(heatmap_vis, 100, 255, cv2.THRESH_BINARY)
        
        # 形态学操作清理噪点
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

        cv2.imwrite(os.path.join(result_dir, "binary", filename), binary)
        
        # 彩色热力图
        heatmap_color = cv2.applyColorMap(heatmap_vis, cv2.COLORMAP_JET)
        # 将无变化区域设为原图灰度，便于观察
        bg_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        bg_color = cv2.cvtColor(bg_gray, cv2.COLOR_GRAY2BGR)
        mask_ind = heatmap_vis > 20
        final_vis = bg_color.copy()
        final_vis[mask_ind] = cv2.addWeighted(bg_color[mask_ind], 0.3, heatmap_color[mask_ind], 0.7, 0)
        
        cv2.imwrite(os.path.join(result_dir, "heatmap", filename), final_vis)

        print(f"   Stats | Gone: {len(masks1)-len(matched_indices_1)} | New: {len(masks2)-len(matched_indices_2)} | Changed: {np.sum(binary>0)//100} px blocks")


# ============================== 5. 运行入口 ==============================
if __name__ == "__main__":
    # 请修改这里为实际路径
    DIR_A = r"E:\work\roof-detect\code\MergeAM\photo\11\train\A"
    DIR_B = r"E:\work\roof-detect\code\MergeAM\photo\11\train\B"
    RESULT_DIR = "./results_refined_land"

    process_a_b_directories(DIR_A, DIR_B, RESULT_DIR)