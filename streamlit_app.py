"""
Video Grounding Streamlit Application
A modern interface for temporal video grounding with FlashVTG
"""

import streamlit as st
import torch
import numpy as np
from PIL import Image
import clip
import json
import os
import sys
from torchvision import transforms
import torch.nn.functional as F

# Add project path
sys.path.append('/Users/bhushanshah/Documents/FlashAVT')

from FlashVTG.model import build_model1
from FlashVTG.config import TestOptions
import nncore

# Page configuration
st.set_page_config(
    page_title="Video Grounding System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #64748B;
        text-align: center;
        margin-bottom: 2rem;
    }
    .video-container {
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        padding: 1rem;
        background-color: #F8FAFC;
        margin-bottom: 1rem;
    }
    .result-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: #F1F5F9;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #3B82F6;
    }
    .stButton>button {
        width: 100%;
        background-color: #3B82F6;
        color: white;
        font-weight: 600;
        padding: 0.5rem 1rem;
        border-radius: 8px;
        border: none;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        background-color: #2563EB;
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.4);
    }
    .info-badge {
        display: inline-block;
        background-color: #DBEAFE;
        color: #1E40AF;
        padding: 0.25rem 0.75rem;
        border-radius: 12px;
        font-size: 0.875rem;
        font-weight: 600;
        margin: 0.25rem;
    }
</style>
""", unsafe_allow_html=True)

# Sample data
SAMPLE_DATA = [
    {"qid": 3158, "query": "A video covering hill and water from a boat", "duration": 150, "vid": "_6hnl_BrFvs_360.0_510.0"},
    {"qid": 7920, "query": "Woman talks to the camera out the window of a car.", "duration": 150, "vid": "_6hnl_BrFvs_60.0_210.0"},
    {"qid": 8039, "query": "Vlogger walks around a large hotel pool.", "duration": 150, "vid": "_6hnl_BrFvs_210.0_360.0"},
    {"qid": 9320, "query": "A woman is talking by phone from Haiti", "duration": 150, "vid": "wFVkOVSNrEU_360.0_510.0"},
    {"qid": 9467, "query": "Police stand in a group together.", "duration": 142, "vid": "mpBDaqeaJIQ_60.0_210.0"},
    {"qid": 9732, "query": "Woman with patterned top talks directly to camera.", "duration": 150, "vid": "Qbt79MLVBG0_60.0_210.0"},
    {"qid": 9738, "query": "Computer scrolling through a law while a woman talks about it to the side.", "duration": 150, "vid": "Qbt79MLVBG0_210.0_360.0"},
    {"qid": 9822, "query": "Woman speaks directly to camera with her instagram handle on the top.", "duration": 150, "vid": "Qbt79MLVBG0_360.0_510.0"},
    {"qid": 998, "query": "Video game toys are on display.", "duration": 150, "vid": "xtmc4rgoxU4_60.0_210.0"},
    {"qid": 4665, "query": "Couple enjoy there trip in Tokyo sharing some awesome pictures", "duration": 150, "vid": "xtmc4rgoxU4_360.0_510.0"},
    {"qid": 5471, "query": "A couple are on the plane and showing their face, food as well as inside the plane", "duration": 150, "vid": "xtmc4rgoxU4_210.0_360.0"},
    {"qid": 8999, "query": "Man and woman wait for a train together.", "duration": 150, "vid": "xtmc4rgoxU4_660.0_810.0"},
    {"qid": 797, "query": "Drone footage of ancient structures from above.", "duration": 150, "vid": "u-UA8t2EVpA_210.0_360.0"},
    {"qid": 2079, "query": "Two men are discussing Ireland and examples are shown.", "duration": 150, "vid": "u-UA8t2EVpA_60.0_210.0"},
    {"qid": 5886, "query": "Two men have a conversation on a couch.", "duration": 150, "vid": "u-UA8t2EVpA_360.0_510.0"},
    {"qid": 9241, "query": "A weatherman in a white shirt and gray pants stands in front of a large blue streak on the map and is pointing out different areas.", "duration": 150, "vid": "RLClUPuho6A_210.0_360.0"},
    {"qid": 1023, "query": "A woman orders street food and explains what the food is.", "duration": 150, "vid": "-OmUBsxPguE_60.0_210.0"},
    {"qid": 4204, "query": "Asian woman vlogs while eating dinner.", "duration": 150, "vid": "-OmUBsxPguE_360.0_510.0"},
    {"qid": 4558, "query": "A lady tasting different street foods", "duration": 150, "vid": "-OmUBsxPguE_210.0_360.0"},
    {"qid": 1978, "query": "A young man pretends to do chin ups at the gym for comedy value before jumping in a cold bath.", "duration": 150, "vid": "a13cXTeCius_210.0_360.0"},
]

data_dir = "/Users/bhushanshah/Documents/FlashAVT/data/highlight_test_release.jsonl"
with open(data_dir, 'r') as f:
    SAMPLE_DATA = [json.loads(line) for line in f.readlines()]


def parse_video_id(vid):
    """Parse video ID to extract YouTube ID and timestamps"""
    parts = vid.rsplit('_', 2)
    youtube_id = parts[0]
    start_time = float(parts[1])
    end_time = float(parts[2])
    return youtube_id, start_time, end_time


def get_youtube_embed_url(youtube_id, start_time):
    """Generate YouTube embed URL with start time"""
    return f"https://www.youtube.com/embed/{youtube_id}?start={int(start_time)}&autoplay=0"


@st.cache_resource
def load_models():
    """Load CLIP and FlashVTG models"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    with st.spinner('🔄 Loading CLIP model...'):
        clip_model, _ = clip.load("ViT-B/32", device=device, jit=False)
        clip_model.eval()
    
    with st.spinner('🔄 Loading FlashVTG model...'):
        # Set up command line arguments for TestOptions
        checkpoint_path = "/Users/bhushanshah/Documents/FlashAVT/results/QVHightlights_SF+Clip/model_best.ckpt"
        config_path = "data/MR.py"
        
        # Override sys.argv to provide the required arguments
        original_argv = sys.argv.copy()
        sys.argv = ['streamlit_app.py', config_path, '--resume', checkpoint_path]
        
        try:
            opt = TestOptions().parse()
            opt.cfg = nncore.Config.from_file(opt.config)
            model, _ = build_model1(opt)
            
            checkpoint = torch.load(checkpoint_path, map_location=device)
            
            if 'model' in checkpoint:
                model.load_state_dict(checkpoint['model'], strict=False)
            elif 'state_dict' in checkpoint:
                model.load_state_dict(checkpoint['state_dict'], strict=False)
            else:
                model.load_state_dict(checkpoint, strict=False)
            
            model.to(device)
            model.eval()
        finally:
            # Restore original sys.argv
            sys.argv = original_argv
    
    return clip_model, model, device


def extract_query_features(query_text, clip_model, device):
    """Extract text query features using CLIP"""
    text_tokens = clip.tokenize([query_text], context_length=77).to(device)
    
    with torch.no_grad():
        x = clip_model.token_embedding(text_tokens).type(clip_model.dtype)
        x = x + clip_model.positional_embedding.type(clip_model.dtype)
        x = x.permute(1, 0, 2)
        x = clip_model.transformer(x)
        x = x.permute(1, 0, 2)
        text_features = clip_model.ln_final(x).type(clip_model.dtype)
        
        valid_length = (text_tokens != 0).sum(1).item()
        valid_text_features = text_features[0, :valid_length].cpu().numpy()
    
    valid_text_features = valid_text_features / np.linalg.norm(
        valid_text_features, axis=1, keepdims=True)
    
    return torch.from_numpy(valid_text_features)


def load_video_features(vid):
    """Load pre-extracted video features"""
    base_path = "/Users/bhushanshah/Documents/FlashAVT/dataset/qvhighlight"
    
    clip_path = os.path.join(base_path, "clip_features", f"{vid}.npz")
    slowfast_path = os.path.join(base_path, "slowfast_features", f"{vid}.npz")
    
    with open(clip_path, "rb") as f:
        clip_features = np.load(f)['features']
    
    with open(slowfast_path, 'rb') as f:
        slowfast_features = np.load(f)['features']
    
    combined_feats = np.concatenate([slowfast_features, clip_features], axis=1)
    
    # Add temporal encoding
    ctx_l = combined_feats.shape[0]
    tef_st = torch.arange(0, ctx_l, 1.0) / ctx_l
    tef_ed = tef_st + 1.0 / ctx_l
    tef = torch.stack([tef_st, tef_ed], dim=1)
    combined_feats = np.concatenate([combined_feats, tef.numpy()], axis=1)
    
    return torch.from_numpy(combined_feats)


def run_inference(video_feats, query_feats, model, device, clip_length=2, duration=150):
    """Run model inference"""
    video_feats = video_feats.unsqueeze(0).to(device)
    query_feats = query_feats.unsqueeze(0).to(device)
    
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
    
    if "boundary" in outputs.get("_out", {}):
        pred_windows = outputs["_out"]["boundary"][:, :2]
        scores = outputs["_out"]["boundary"][:, 2]
        
        if duration is not None:
            pred_windows = torch.clamp(pred_windows, 0, duration)
    else:
        bsz, n_queries = outputs["pred_spans"].shape[:2]
        max_v_l = video_feats.shape[1]
        pred_spans_logits = outputs["pred_spans"].view(bsz, n_queries, 2, max_v_l)
        pred_span_scores, pred_spans = F.softmax(pred_spans_logits, dim=-1).max(-1)
        scores = torch.prod(pred_span_scores, 2)[0]
        pred_spans = pred_spans[0]
        pred_spans[:, 1] += 1
        pred_windows = pred_spans * clip_length
    
    results = torch.cat([pred_windows.cpu(), scores.cpu().unsqueeze(1)], dim=1)
    
    # Sort by score and return top result
    sorted_indices = torch.argsort(results[:, 2], descending=True)
    results = results[sorted_indices]
    
    return results[0]  # Return only top-1

def convert_seconds_to_timestamp(seconds):
    """Convert time from second to minutes, returning results as a string in mm:ss format"""
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes:02}:{secs:02}"

def main():
    # Header
    st.markdown('<p class="main-header">🎬 Video Grounding System</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Temporal localization of video moments using natural language queries</p>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/000000/movie.png", width=80)
        st.title("Settings")
        st.markdown("---")
        
        # Video selection
        st.subheader("📹 Select Video")
        video_options = [f"{item['qid']}: {item['vid']}" for item in SAMPLE_DATA]
        selected_idx = st.selectbox(
            "Choose a video sample",
            range(len(video_options)),
            format_func=lambda x: video_options[x],
            label_visibility="collapsed"
        )
        
        selected_data = SAMPLE_DATA[selected_idx]
        
        st.markdown("---")
        st.subheader("ℹ️ Video Info")
        st.markdown(f'<div class="info-badge">QID: {selected_data["qid"]}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="info-badge">Duration: {selected_data["duration"]}s</div>', unsafe_allow_html=True)
        
        youtube_id, start_time, end_time = parse_video_id(selected_data['vid'])
        st.markdown(f'<div class="info-badge">Segment: {start_time:.0f}s - {end_time:.0f}s</div>', unsafe_allow_html=True)
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📺 Original Video Segment")
        st.markdown('<div class="video-container">', unsafe_allow_html=True)
        
        youtube_id, start_time, end_time = parse_video_id(selected_data['vid'])
        video_url = get_youtube_embed_url(youtube_id, start_time)
        
        st.markdown(f"""
        <iframe width="100%" height="315" 
                src="{video_url}" 
                frameborder="0" 
                allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" 
                allowfullscreen>
        </iframe>
        """, unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Display segment info
        st.markdown(f"""
        <div class="metric-card">
            <strong>📍 Video Segment</strong><br>
            Start: {convert_seconds_to_timestamp(start_time)} | End: {convert_seconds_to_timestamp(end_time)} | Duration: {convert_seconds_to_timestamp(end_time - start_time)}
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.subheader("🔍 Query Grounding")
        
        # Query input
        query = st.text_area(
            "Enter your query:",
            value=selected_data['query'],
            height=100,
            help="Describe the moment you want to find in the video"
        )
        
        # Submit button
        if st.button("🚀 Ground Query", type="primary"):
            if not query.strip():
                st.error("⚠️ Please enter a query!")
                return
            
            try:
                # Load models
                with st.spinner('🔄 Initializing models...'):
                    clip_model, vtg_model, device = load_models()
                
                # Load video features
                with st.spinner('📊 Loading video features...'):
                    video_feats = load_video_features(selected_data['vid'])
                
                # Extract query features
                with st.spinner('🔤 Processing query...'):
                    query_feats = extract_query_features(query, clip_model, device)
                
                # Run inference
                with st.spinner('🎯 Grounding query in video...'):
                    prediction = run_inference(
                        video_feats, 
                        query_feats, 
                        vtg_model, 
                        device,
                        duration=selected_data['duration']
                    )
                
                pred_start, pred_end, confidence = prediction
                
                # Display results
                st.success("✅ Grounding Complete!")
                
                st.markdown(f"""
                <div class="result-box">
                    <h3 style="margin-top: 0;">🎯 Predicted Temporal Window</h3>
                    <div style="font-size: 1.8rem; font-weight: 700; margin: 1rem 0;">
                        {convert_seconds_to_timestamp(start_time + pred_start)} - {convert_seconds_to_timestamp(start_time + pred_end)}
                    </div>
                    <div style="font-size: 1.1rem; opacity: 0.9;">
                        Duration: {pred_end - pred_start:.2f}s | Confidence: {confidence:.4f}
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Show predicted video segment
                st.markdown('<div class="video-container">', unsafe_allow_html=True)
                st.markdown("**📹 Predicted Video Segment**")
                
                # Add start_time to predicted times for absolute timestamp
                absolute_start = start_time + pred_start
                pred_video_url = get_youtube_embed_url(youtube_id, absolute_start)
                
                st.markdown(f"""
                <iframe width="100%" height="315" 
                        src="{pred_video_url}" 
                        frameborder="0" 
                        allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" 
                        allowfullscreen>
                </iframe>
                """, unsafe_allow_html=True)
                
                st.markdown('</div>', unsafe_allow_html=True)
                
                # Metrics
                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.metric("Start Time", convert_seconds_to_timestamp(start_time + pred_start))
                with col_b:
                    st.metric("End Time", convert_seconds_to_timestamp(start_time + pred_end))
                with col_c:
                    st.metric("Confidence", f"{confidence:.4f}")
                
            except Exception as e:
                st.error(f"❌ Error during inference: {str(e)}")
                st.exception(e)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #64748B; padding: 1rem;">
        <p>🎬 Powered by FlashVTG | Built with Streamlit</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
