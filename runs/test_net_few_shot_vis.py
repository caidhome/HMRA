#!/usr/bin/env python3
# Copyright (C) Alibaba Group Holding Limited. 
# -----------------------------------------------
# Modified by Qizhong Tan
# -----------------------------------------------

"""Train a video classification model."""

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import numpy as np
import pprint
import torch
import torch.nn.functional as F
import utils.checkpoint as cu
import utils.distributed as du
import utils.logging as logging
import utils.metrics as metrics
import utils.misc as misc
from utils.meters import ValMeter
from models.base.builder import build_model
from datasets.base.builder import build_loader
import numpy as np
import matplotlib.pyplot as plt
# import os
import cv2
import json

CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073])
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711])


logger = logging.get_logger(__name__)

def denormalize_clip_frames(video_tensor):
    """
    video_tensor: [T, 3, H, W]
    return: [T, H, W, 3], uint8 RGB
    """
    video = video_tensor.detach().cpu()

    mean = CLIP_MEAN.view(1, 3, 1, 1)
    std = CLIP_STD.view(1, 3, 1, 1)

    video = video * std + mean
    video = video.clamp(0, 1)

    video = video.permute(0, 2, 3, 1).numpy()
    video = (video * 255).astype(np.uint8)

    return video


def enable_entity_visualization(model):
    """
    开启所有 XViT_SpatialAttention 的中间变量保存。
    """
    net = model.module if hasattr(model, "module") else model

    count = 0
    for m in net.modules():
        if m.__class__.__name__ == "XViT_SpatialAttention":
            m.enable_vis = True
            count += 1

    print("Enabled visualization for {} XViT_SpatialAttention modules.".format(count))


def get_last_spatial_attention_module(model):
    """
    获取最后一层 XViT_SpatialAttention。
    """
    net = model.module if hasattr(model, "module") else model

    spatial_modules = []
    for m in net.modules():
        if m.__class__.__name__ == "XViT_SpatialAttention":
            spatial_modules.append(m)

    if len(spatial_modules) == 0:
        raise RuntimeError("No XViT_SpatialAttention module found.")

    return spatial_modules[-1]


def visualize_entity_bias(
    frames,
    entity_bias,
    save_path,
    sample_idx=0,
    num_frames=8,
    num_heads=4,
    patch_grid=14,
    title="Entity-guided spatial attention"
):
    """
    frames: [T, H, W, 3], uint8 RGB
    entity_bias: [B*h, T*N]
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    N = patch_grid * patch_grid + 1
    total_bh = entity_bias.shape[0]
    B = total_bh // num_heads

    bias = entity_bias.reshape(B, num_heads, num_frames, N)

    # 取第 sample_idx 个 support video，并对 heads 求平均
    bias = bias[sample_idx].mean(dim=0)  # [T, N]

    # 去掉 cls token
    bias = bias[:, 1:]  # [T, 196]
    bias = bias.reshape(num_frames, patch_grid, patch_grid)

    fig, axes = plt.subplots(1, num_frames, figsize=(2.6 * num_frames, 3))

    if num_frames == 1:
        axes = [axes]

    for t in range(num_frames):
        frame = frames[t]
        heatmap = bias[t].numpy()

        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-6)
        heatmap = cv2.resize(heatmap, (frame.shape[1], frame.shape[0]))

        heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

        overlay = cv2.addWeighted(frame, 0.6, heatmap_color, 0.4, 0)

        axes[t].imshow(overlay)
        axes[t].axis("off")
        axes[t].set_title("F{}".format(t + 1))

    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def visualize_single_entity_bias(
    frames,
    entity_bias_each,
    save_path,
    entity_names,
    sample_idx=0,
    entity_idx=0,
    num_frames=8,
    num_heads=4,
    patch_grid=14,
    title=None
):
    """
    frames: [T, H, W, 3], uint8 RGB
    entity_bias_each: [B*h, T*N, E]
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    N = patch_grid * patch_grid + 1
    total_bh = entity_bias_each.shape[0]
    B = total_bh // num_heads

    bias = entity_bias_each.reshape(B, num_heads, num_frames, N, -1)

    # 取指定 sample 和指定 entity，并对 heads 求平均
    bias = bias[sample_idx, :, :, :, entity_idx].mean(dim=0)  # [T, N]

    bias = bias[:, 1:]  # remove cls token
    bias = bias.reshape(num_frames, patch_grid, patch_grid)

    if title is None:
        title = "Entity-guided attention: {}".format(entity_names[entity_idx])

    fig, axes = plt.subplots(1, num_frames, figsize=(2.6 * num_frames, 3))

    if num_frames == 1:
        axes = [axes]

    for t in range(num_frames):
        frame = frames[t]
        heatmap = bias[t].numpy()

        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-6)
        heatmap = cv2.resize(heatmap, (frame.shape[1], frame.shape[0]))

        heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

        overlay = cv2.addWeighted(frame, 0.6, heatmap_color, 0.4, 0)

        axes[t].imshow(overlay)
        axes[t].axis("off")
        axes[t].set_title("F{}".format(t + 1))

    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_entity_attention_visualization(task_dict, model, cfg, cur_iter, sample_idx=0):
    """
    task_dict: 当前 episode
    model: 已经 forward 过的模型
    cfg: config
    cur_iter: 当前 episode index
    sample_idx: 可视化 support set 中第几个 video
    """

    net = model.module if hasattr(model, "module") else model

    spatial_attn = get_last_spatial_attention_module(net)

    if not hasattr(spatial_attn, "vis_entity_bias"):
        print("No vis_entity_bias found. Please check whether t_e is not None for support branch.")
        return

    entity_bias = spatial_attn.vis_entity_bias
    entity_bias_each = spatial_attn.vis_entity_bias_each
    entity_weight = spatial_attn.vis_entity_weight

    print("entity_bias shape:", entity_bias.shape)
    print("entity_bias_each shape:", entity_bias_each.shape)
    print("entity_weight:", entity_weight)

    support_images = task_dict["support_set"]

    T = cfg.DATA.NUM_INPUT_FRAMES
    H = cfg.DATA.TRAIN_CROP_SIZE if hasattr(cfg.DATA, "TRAIN_CROP_SIZE") else 224
    W = H

    B = support_images.shape[0] // T

    if sample_idx >= B:
        print("sample_idx {} is out of range. B={}".format(sample_idx, B))
        return

    support_video = support_images.reshape(B, T, 3, H, W)
    frames = denormalize_clip_frames(support_video[sample_idx])

    # ============================
    # 这里建议你手动指定论文展示样本的实体名称
    # ============================
    # 默认从 cfg.TEST.ACTION_TEXT 中取，可能与 episode 顺序不完全一致
    action_name, entity_names = get_entity_names_from_cfg(cfg, sample_idx=sample_idx)

    # 如果你想手动指定，更推荐这样写：
    # action_name = "pour"
    # entity_names = ["hand", "jug", "cup"]

    save_root = os.path.join(cfg.OUTPUT_DIR, "visualization", "entity_attention")
    os.makedirs(save_root, exist_ok=True)

    prefix = "iter{}_sample{}_{}".format(cur_iter, sample_idx, action_name)

    # 1. 保存三实体融合后的总注意力
    visualize_entity_bias(
        frames=frames,
        entity_bias=entity_bias,
        save_path=os.path.join(save_root, prefix + "_total.png"),
        sample_idx=sample_idx,
        num_frames=T,
        num_heads=4,
        patch_grid=14,
        title="Entity-guided spatial attention: {}".format(action_name)
    )

    # 2. 分别保存每个实体的注意力
    for e_idx, e_name in enumerate(entity_names):
        visualize_single_entity_bias(
            frames=frames,
            entity_bias_each=entity_bias_each,
            save_path=os.path.join(save_root, prefix + "_entity_{}.png".format(e_name)),
            entity_names=entity_names,
            sample_idx=sample_idx,
            entity_idx=e_idx,
            num_frames=T,
            num_heads=4,
            patch_grid=14,
            title="{}: {}".format(action_name, e_name)
        )

    print("Saved entity attention visualization to:", save_root)

def parse_action_text(action_text_str):
    """
    cfg.TEST.ACTION_TEXT 是字符串形式的 JSON。
    返回 dict。
    """
    if isinstance(action_text_str, str):
        return json.loads(action_text_str)
    return action_text_str


def get_entity_names_from_cfg(cfg, sample_idx=0):
    """
    简化版本：按照 cfg.TEST.ACTION_TEXT 的顺序取第 sample_idx 个动作的 entities。
    注意：如果你的 episode 顺序和 ACTION_TEXT 顺序不一致，建议手动指定 entity_names。
    """
    action_text = parse_action_text(cfg.TEST.ACTION_TEXT)
    action_keys = list(action_text.keys())

    action_key = action_keys[sample_idx % len(action_keys)]
    entity_names = action_text[action_key]["entities"]

    return action_key, entity_names

action_name = "pour"
entity_names = ["hand", "jug", "cup"]




@torch.no_grad()
def test_epoch(val_loader, model, val_meter, cur_epoch, cfg):
    model.eval()
    # ==============================
    # 新增：开启 entity attention 可视化
    # ==============================
    enable_vis = getattr(cfg.TEST, "ENABLE_VIS", False)

    if enable_vis:
        enable_entity_visualization(model)

    val_meter.iter_tic()
    top1_per_class = {}
    num_per_class = {}

    for cur_iter, task_dict in enumerate(val_loader):
        if cur_iter >= cfg.TRAIN.NUM_TEST_TASKS:
            break
        if misc.get_num_gpus(cfg):
            for k in task_dict.keys():
                task_dict[k] = task_dict[k][0].cuda(non_blocking=True)
                # if isinstance(task_dict[k], torch.Tensor):
                #     task_dict[k] = task_dict[k][0].cuda(non_blocking=True)
                # else:
                #     task_dict[k] = task_dict[k][0]

        model_dict = model(task_dict)

        # ==============================
        # 新增：保存可视化结果
        # ==============================
        if enable_vis:
            # 只保存前几个 episode，避免图片太多
            max_vis_iter = getattr(cfg.TEST, "MAX_VIS_ITER", 5)

            if cur_iter < max_vis_iter:
                save_entity_attention_visualization(
                    task_dict=task_dict,
                    model=model,
                    cfg=cfg,
                    cur_iter=cur_iter,
                    sample_idx=0
                )

            if enable_vis and getattr(cfg.TEST, "VIS_ONLY", False):
                if cur_iter >= max_vis_iter:
                    break

        target_logits = model_dict['logits']
        loss = F.cross_entropy(model_dict["logits"], task_dict["target_labels"].long()) / cfg.TRAIN.BATCH_SIZE

        # Compute the errors.
        labels = task_dict['target_labels']
        preds = target_logits
        num_topks_correct = metrics.topks_correct(preds, task_dict['target_labels'], (1, 5))
        _top_max_k_vals, top_max_k_inds = torch.topk(preds, 1, dim=1, largest=True, sorted=True)
        for index, score in enumerate(top_max_k_inds):
            if str(task_dict['real_target_labels'][index].cpu().item()) in num_per_class:
                num_per_class[str(task_dict['real_target_labels'][index].cpu().item())] += 1
                # top1_per_class[str(task_dict['real_target_labels'].cpu().item())] += 1
            else:
                num_per_class[str(task_dict['real_target_labels'][index].cpu().item())] = 1
            if str(task_dict['real_target_labels'][index].cpu().item()) not in top1_per_class:
                top1_per_class[str(task_dict['real_target_labels'][index].cpu().item())] = 0
            if score[0] == labels[index]:
                top1_per_class[str(task_dict['real_target_labels'][index].cpu().item())] += 1

        top1_err, top5_err = [(1.0 - x / preds.size(0)) * 100.0 for x in num_topks_correct]

        # Gather all the predictions across all the devices.
        if misc.get_num_gpus(cfg) > 1:
            loss, top1_err, top5_err = du.all_reduce([loss, top1_err, top5_err])

        # Copy the stats from GPU to CPU (sync point).
        loss, top1_err, top5_err = (loss.item(), top1_err.item(), top5_err.item())
        val_meter.iter_toc()
        # Update and log stats.
        val_meter.update_stats(top1_err, top5_err, val_loader.batch_size * max(misc.get_num_gpus(cfg), 1))
        val_meter.update_predictions(preds, labels)
        val_meter.log_iter_stats(cur_epoch, cur_iter)
        val_meter.iter_tic()

    # Log epoch stats.
    val_meter.log_epoch_stats(cur_epoch)
    for perclass in top1_per_class:
        # top1_per_class[perclass] = num_per_class[perclass]
        logger.info("class: {}, acc: {}".format(perclass, top1_per_class[perclass] / num_per_class[perclass]))

    val_meter.reset()


def test_few_shot(cfg):
    # Set up environment.
    du.init_distributed_training(cfg)

    # Set random seed from configs.
    np.random.seed(cfg.RANDOM_SEED)
    torch.manual_seed(cfg.RANDOM_SEED)
    torch.cuda.manual_seed_all(cfg.RANDOM_SEED)
    torch.backends.cudnn.deterministic = True

    # Setup logging format.
    logging.setup_logging(cfg, cfg.TEST.LOG_FILE)

    # Print config.
    if cfg.LOG_CONFIG_INFO:
        logger.info("TEST with config:")
        logger.info(pprint.pformat(cfg))

    # Build the video model and print model statistics.
    model = build_model(cfg)

    if du.is_master_proc() and cfg.LOG_MODEL_INFO:
        misc.log_model_info(model, cfg, use_train_input=True)

    model_bucket = None
    cu.load_test_checkpoint(cfg, model, model_bucket)

    # Create the video train and val loaders.
    val_loader = build_loader(cfg, "test") if cfg.TRAIN.EVAL_PERIOD != 0 else None
    val_meter = ValMeter(len(val_loader), cfg) if val_loader is not None else None
    cur_epoch = 0
    test_epoch(val_loader, model, val_meter, cur_epoch, cfg)
