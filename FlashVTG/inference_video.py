"""
Standalone Video Grounding Inference Script
Usage: python inference_video.py --video_path <path> --query <query> --model_path <path>
"""

import argparse
import torch
import numpy as np
from torchvision.io import read_video
from PIL import Image
from pytorchvideo.models.hub import slowfast_r50
import clip
from torchvision import transforms
import torch.nn.functional as F
import os
import tempfile
from FlashVTG.model import build_model1
from FlashVTG.config import TestOptions
# Add path to FlashVTG if needed
import sys
import nncore
sys.path.append('.')



def extract_query_features(query_text, clip_model, device):
    """Extract text query features using CLIP"""
    text_tokens = clip.tokenize([query_text], context_length=77).to(device)
    
    with torch.no_grad():
        # Extract full sequence features
        x = clip_model.token_embedding(text_tokens).type(clip_model.dtype)
        x = x + clip_model.positional_embedding.type(clip_model.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = clip_model.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        text_features = clip_model.ln_final(x).type(clip_model.dtype)
        
        # Find valid length (exclude padding)
        valid_length = (text_tokens != 0).sum(1).item()
        valid_text_features = text_features[0, :valid_length].cpu().numpy()
    
    # Normalize
    valid_text_features = valid_text_features / np.linalg.norm(
        valid_text_features, axis=1, keepdims=True)
    
    return torch.from_numpy(valid_text_features)


def extract_video_features(video_path, clip_length_sec=2, max_duration=150,
                          device=torch.device("cuda" if torch.cuda.is_available() else "cpu"), is_video_embedding_present=False, clip_model=None, clip_preprocess=None):
    """Extract CLIP and SlowFast features from video"""
    if is_video_embedding_present:
        print("Video embedding is present.")
        with open(os.path.join("/Users/bhushanshah/Documents/FlashAVT/dataset/qvhighlight/", "clip_features", video_path), "rb") as f:
            clip_features = np.load(f)['features']
            print("Clip features shape:", clip_features.shape)

        with open(os.path.join("/Users/bhushanshah/Documents/FlashAVT/dataset/qvhighlight/", "slowfast_features", video_path), 'rb') as f:
            slow_fast_features = np.load(f)['features']
            print("SlowFast features shape:", slow_fast_features.shape)
        combined_feats = np.concatenate([slow_fast_features, clip_features], axis=1)
        print("Combined features shape:", combined_feats.shape)
        ctx_l = combined_feats.shape[0]
        tef_st = torch.arange(0, ctx_l, 1.0) / ctx_l
        tef_ed = tef_st + 1.0 / ctx_l
        tef = torch.stack([tef_st, tef_ed], dim=1)
        combined_feats = np.concatenate([combined_feats, tef.numpy()], axis=1)
        return torch.from_numpy(combined_feats)

    print(f"Reading video: {video_path}")
    video_frames, _, info = read_video(video_path, pts_unit='sec')
    fps = int(info["video_fps"])
    num_frames = video_frames.shape[0]
    clip_size = int(clip_length_sec * fps)
    
    # Limit to max_duration seconds
    if num_frames > fps * max_duration:
        num_frames = fps * max_duration
        video_frames = video_frames[:num_frames]
    
    if clip_size < 4:
        clip_size = 4
    
    print("Loading CLIP model...")
    clip_model, clip_preprocess = clip.load("ViT-B/32", device=device, jit=False)
    clip_model.eval()
    
    print("Loading SlowFast model...")
    sf_model = slowfast_r50(pretrained=True).to(device)
    sf_model.eval()
    sf_feature_extractor = torch.nn.Sequential(*list(sf_model.blocks[:6]))
    
    # SlowFast configuration
    SLOW_FRAMES = 8
    FAST_FRAMES = 32
    
    sf_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.Normalize(mean=[0.45, 0.45, 0.45], std=[0.225, 0.225, 0.225]),
    ])
    
    clip_feats, slowfast_feats = [], []
    
    start = 0
    print(f"Extracting features from {num_frames} frames...")
    while start + clip_size <= num_frames:
        end = start + clip_size
        frames = video_frames[start:end]
        T = len(frames)
        
        # -------- CLIP: center frame --------
        centre_idx = start + (T // 2)
        centre_frame = video_frames[centre_idx].numpy().astype(np.uint8)
        image = clip_preprocess(Image.fromarray(centre_frame)).unsqueeze(0).to(device)
        with torch.no_grad():
            img_feat = clip_model.encode_image(image)
        clip_feats.append(img_feat.cpu().numpy().squeeze(0))
        
        # -------- SlowFast: process frames --------
        frames_tensor = frames.permute(0, 3, 1, 2).float() / 255.0
        
        frames_transformed = []
        for i in range(len(frames_tensor)):
            frame_t = sf_transform(frames_tensor[i])
            frames_transformed.append(frame_t)
        frames_tensor = torch.stack(frames_transformed, dim=0)
        
        # Sample frames
        if frames_tensor.shape[0] >= FAST_FRAMES:
            fast_indices = np.linspace(0, frames_tensor.shape[0] - 1, FAST_FRAMES, dtype=int)
        else:
            fast_indices = np.round(np.linspace(0, frames_tensor.shape[0] - 1, FAST_FRAMES)).astype(int)
        
        fast_frames = frames_tensor[fast_indices].to(device)
        slow_indices = np.linspace(0, len(fast_indices) - 1, SLOW_FRAMES, dtype=int)
        slow_frames = fast_frames[slow_indices]
        
        slow_pathway = slow_frames.permute(1, 0, 2, 3).unsqueeze(0)
        fast_pathway = fast_frames.permute(1, 0, 2, 3).unsqueeze(0)
        
        try:
            with torch.no_grad():
                x = sf_feature_extractor([slow_pathway, fast_pathway])
                
                if isinstance(x, list):
                    slow_feat = F.adaptive_avg_pool3d(x[0], (1, 1, 1)).reshape(1, -1)
                    fast_feat = F.adaptive_avg_pool3d(x[1], (1, 1, 1)).reshape(1, -1)
                    sf_feat = torch.cat([slow_feat, fast_feat], dim=1)
                else:
                    sf_feat = F.adaptive_avg_pool3d(x, (1, 1, 1)).reshape(1, -1)
                
                slowfast_feats.append(sf_feat.cpu().numpy().reshape(-1))
        except RuntimeError as e:
            print(f"SlowFast error at clip {start}-{end}: {e}")
            slowfast_feats.append(np.zeros(2304))
        
        start += clip_size
    
    # Stack and normalize
    clip_feats = np.stack(clip_feats)
    slowfast_feats = np.stack(slowfast_feats)
    
    clip_feats = clip_feats / np.linalg.norm(clip_feats, axis=1, keepdims=True)
    slowfast_feats = slowfast_feats / np.linalg.norm(slowfast_feats, axis=1, keepdims=True)
    
    # Concatenate features
    combined_feats = np.concatenate([slowfast_feats, clip_feats], axis=1)
    
    # Add temporal encoding
    ctx_l = combined_feats.shape[0]
    tef_st = torch.arange(0, ctx_l, 1.0) / ctx_l
    tef_ed = tef_st + 1.0 / ctx_l
    tef = torch.stack([tef_st, tef_ed], dim=1)
    combined_feats = np.concatenate([combined_feats, tef.numpy()], axis=1)
    
    print(f"Extracted features shape: {combined_feats.shape}")
    return torch.from_numpy(combined_feats)


def run_inference(video_feats, query_feats, model, device, clip_length=2, duration=None):
    """Run model inference"""
    
    # Prepare inputs
    video_feats = video_feats.unsqueeze(0).to(device)  # (1, L, D)
    query_feats = query_feats.unsqueeze(0).to(device)  # (1, L_q, D_q)
    
    # Create masks
    video_mask = torch.ones(1, video_feats.shape[1]).bool().to(device)
    query_mask = torch.ones(1, query_feats.shape[1]).bool().to(device)
    
    model_inputs = {
        'src_vid': video_feats,
        'src_vid_mask': video_mask,
        'src_txt': query_feats,
        'src_txt_mask': query_mask,
        'vid': ['input_video'],
        'qid': [0]
    }
    
    with torch.no_grad():
        outputs = model(**model_inputs, targets={})
    
    # Extract predictions
    if "boundary" in outputs.get("_out", {}):
        # L1 loss type
        pred_windows = outputs["_out"]["boundary"][:, :2]  # (N, 2)
        scores = outputs["_out"]["boundary"][:, 2]  # (N,)
        
        # Clamp to duration if provided
        if duration is not None:
            pred_windows = torch.clamp(pred_windows, 0, duration)
    else:
        # CE loss type
        bsz, n_queries = outputs["pred_spans"].shape[:2]
        max_v_l = video_feats.shape[1]
        pred_spans_logits = outputs["pred_spans"].view(bsz, n_queries, 2, max_v_l)
        pred_span_scores, pred_spans = F.softmax(pred_spans_logits, dim=-1).max(-1)
        scores = torch.prod(pred_span_scores, 2)[0]  # (n_queries,)
        pred_spans = pred_spans[0]  # (n_queries, 2)
        pred_spans[:, 1] += 1
        pred_windows = pred_spans * clip_length
    
    # Combine windows and scores
    results = torch.cat([pred_windows.cpu(), scores.cpu().unsqueeze(1)], dim=1)
    
    return results


def post_process_windows(windows, clip_length=2, max_ts_val=150):
    """Post-process predicted windows"""
    # Clip timestamps
    windows[:, :2] = torch.clamp(windows[:, :2], min=0, max=max_ts_val)
    
    # Round to multiples of clip_length
    windows[:, :2] = torch.round(windows[:, :2] / clip_length) * clip_length
    
    # Sort by score
    sorted_indices = torch.argsort(windows[:, 2], descending=True)
    windows = windows[sorted_indices]
    
    return windows


def main():
    parser = argparse.ArgumentParser(description='Video Grounding Inference')
    # parser.add_argument('--video_path', type=str, required=False, default="./examples/RoripwjYFp8_60.0_210.0.mp4",
    #                   help='Path to input video file')
    # parser.add_argument('--query', type=str, required=False, default="Chefs makes pizza and cuts it up.",
    #                   help='Text query for grounding')
    # parser.add_argument('--model_path', type=str, required=False, default="/Users/bhushanshah/Documents/FlashAVT/results/QVHightlights_SF+Clip/model_best.ckpt",
    #                   help='Path to trained model checkpoint')
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    is_video_embedding_present = input("Is video embedding present? (y/n): ").strip().lower() == 'y'
    video_path = input("Enter video path: ").strip()
    query = input("Enter query: ").strip()
    # Extract features
    print("\n" + "="*50)
    print("STEP 1: Extracting video features")
    print("="*50)
    clip_model, clip_preprocess = clip.load("ViT-B/32", device=device, jit=False)
    clip_model.eval()
    video_feats = extract_video_features(
        video_path,
        clip_length_sec=2,
        max_duration=150,
        device=device,
        is_video_embedding_present=is_video_embedding_present,
        clip_model=clip_model,
        clip_preprocess=clip_preprocess
    )
    
    print("\n" + "="*50)
    print("STEP 2: Extracting query features")
    print("="*50)
    print(f"Query: {query}")

    query_feats = extract_query_features(query, clip_model, device)
    
    # Load model
    print("\n" + "="*50)
    print("STEP 3: Loading model")
    print("="*50)
    print(f"Loading checkpoint from: /Users/bhushanshah/Documents/FlashAVT/results/QVHightlights_SF+Clip/model_best.ckpt")
    
    # Import model building function
    
    
    # Load model configuration and checkpoint
    opt = TestOptions().parse()
    opt.cfg = nncore.Config.from_file(opt.config)
    model, _ = build_model1(opt)
    
    checkpoint = torch.load("/Users/bhushanshah/Documents/FlashAVT/results/QVHightlights_SF+Clip/model_best.ckpt", map_location=device)
    if 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'], strict=False)
    elif 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'], strict=False)
    else:
        model.load_state_dict(checkpoint, strict=False)
    
    model.to(device)
    model.eval()
    print("Model loaded successfully!")
    
    # Run inference
    print("\n" + "="*50)
    print("STEP 4: Running inference")
    print("="*50)
    
    # Get video duration
    from torchvision.io import read_video
    # _, _, info = read_video("./examples/RoripwjYFp8_60.0_210.0.mp4", pts_unit='sec')
    # duration = min(info['video_fps'] * video_feats.shape[0] * 2 / info['video_fps'], 
    #                150)
    duration = 150
    predictions = run_inference(
        video_feats, query_feats, model, device, 
        clip_length=2, duration=duration
    )
    
    # Post-process
    predictions = post_process_windows(
        predictions, 
        clip_length=2,
        max_ts_val=duration
    )
    
    # Display results
    print("\n" + "="*50)
    print("RESULTS")
    print("="*50)
    print(f"Video: {video_path}")
    print(f"Query: {query}")
    print(f"Video duration: {duration:.2f} seconds")
    print(f"\nTop {5} predicted temporal windows:")
    print("-" * 50)

    for i, pred in enumerate(predictions[:5]):
        start, end, score = pred
        print(f"{i+1}. [{start:.2f}s - {end:.2f}s] (confidence: {score:.4f})")
    
    print("\n" + "="*50)
    
    return predictions[:5]


if __name__ == "__main__":
    main()