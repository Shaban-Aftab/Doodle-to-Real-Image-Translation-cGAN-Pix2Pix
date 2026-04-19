import streamlit as st
import torch
import torch.nn as nn
import requests
from torchvision import transforms
from PIL import Image
from io import BytesIO
import time

# ==========================================
# 🎨 STREAMLIT PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Pix2Pix AI • Sketch to Realistic",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS FOR BEAUTIFUL UI ---
st.markdown("""
    <style>
    .main {background-color: #0E1117;}
    h1 {color: #FF4B4B; text-align: center; font-family: 'Helvetica Neue', sans-serif;}
    h3 {color: #FAFAFA; text-align: center; font-weight: 300; margin-bottom: 30px;}
    .stImage {border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.3);}
    .upload-text {font-size: 1.2rem; color: #BBBBBB; text-align: center; margin-bottom: 10px;}
    hr {border-top: 1px solid #333333;}
    </style>
""", unsafe_allow_html=True)


# ==========================================
# 🔗 MODEL CONFIGURATION (UPDATE THIS URL!)
# ==========================================
# Replace 'shabanaftab01' with your Hugging Face username if needed.
MODEL_URL = "https://huggingface.co/shabanaftab01/pix2pix-sketch-to-realistic/resolve/main/generator_weights.pth"


# ==========================================
# 🧠 MODEL ARCHITECTURE (Generator & UNet)
# ==========================================
class UNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, is_encoder=True, use_dropout=False, use_batchnorm=True):
        super().__init__()
        layers = []
        if is_encoder:
            layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=not use_batchnorm))
        else:
            layers.append(nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=not use_batchnorm))
        
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))
            
        if is_encoder:
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        else:
            layers.append(nn.ReLU(inplace=True))
            
        if use_dropout:
            layers.append(nn.Dropout(0.5))
            
        self.block = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.block(x)

class Generator(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, base_features=64):
        super().__init__()
        f = base_features
        # Encoder
        self.enc1 = UNetBlock(in_channels, f,    is_encoder=True, use_batchnorm=False)
        self.enc2 = UNetBlock(f,    f*2,  is_encoder=True)
        self.enc3 = UNetBlock(f*2,  f*4,  is_encoder=True)
        self.enc4 = UNetBlock(f*4,  f*8,  is_encoder=True)
        self.enc5 = UNetBlock(f*8,  f*8,  is_encoder=True)
        self.enc6 = UNetBlock(f*8,  f*8,  is_encoder=True)
        self.enc7 = UNetBlock(f*8,  f*8,  is_encoder=True)
        
        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(f*8, f*8, kernel_size=4, stride=2, padding=1),
            nn.ReLU()
        )
        
        # Decoder
        self.dec1 = UNetBlock(f*8,    f*8,  is_encoder=False, use_dropout=True)
        self.dec2 = UNetBlock(f*8*2,  f*8,  is_encoder=False, use_dropout=True)
        self.dec3 = UNetBlock(f*8*2,  f*8,  is_encoder=False, use_dropout=True)
        self.dec4 = UNetBlock(f*8*2,  f*8,  is_encoder=False)
        self.dec5 = UNetBlock(f*8*2,  f*4,  is_encoder=False)
        self.dec6 = UNetBlock(f*4*2,  f*2,  is_encoder=False)
        self.dec7 = UNetBlock(f*2*2,  f,    is_encoder=False)
        
        # Final Output Layer
        self.output_layer = nn.Sequential(
            nn.ConvTranspose2d(f*2, out_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh()
        )
    
    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        e5 = self.enc5(e4)
        e6 = self.enc6(e5)
        e7 = self.enc7(e6)
        b  = self.bottleneck(e7)
        
        d1 = self.dec1(b)
        d2 = self.dec2(torch.cat([d1, e7], dim=1))
        d3 = self.dec3(torch.cat([d2, e6], dim=1))
        d4 = self.dec4(torch.cat([d3, e5], dim=1))
        d5 = self.dec5(torch.cat([d4, e4], dim=1))
        d6 = self.dec6(torch.cat([d5, e3], dim=1))
        d7 = self.dec7(torch.cat([d6, e2], dim=1))
        
        out = self.output_layer(torch.cat([d7, e1], dim=1))
        return out


# ==========================================
# 📥 MODEL LOADING (Streamlit Cached)
# ==========================================
@st.cache_resource
def load_model():
    # Only runs once! Downloads weights from Hugging Face into memory
    response = requests.get(MODEL_URL)
    if response.status_code != 200:
        raise Exception(f"Failed to download model from Hugging Face (Status {response.status_code}). Check your MODEL_URL.")
        
    weights = torch.load(BytesIO(response.content), map_location="cpu", weights_only=True)
    
    # Fix for Dual-GPU Training: 
    # Because we trained with nn.DataParallel, PyTorch added "module." to all layer names.
    # We must strip that prefix off before loading it into our standard model.
    clean_weights = {}
    for key, value in weights.items():
        clean_key = key.replace("module.", "") if key.startswith("module.") else key
        clean_weights[clean_key] = value
    
    # Initialize the generator structure and load the numbers into it
    model = Generator()
    model.load_state_dict(clean_weights)
    model.eval() # Set to evaluation mode
    return model


# ==========================================
# 🖼️ USER INTERFACE
# ==========================================
st.markdown("<h1>✨ Pix2Pix Image Generation</h1>", unsafe_allow_html=True)
st.markdown("<h3>Transform a simple pencil sketch into a realistic colorized photo using a Conditional GAN</h3>", unsafe_allow_html=True)
st.markdown("---")

# The Image Preprocessing Pipeline
input_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.Grayscale(num_output_channels=3), # Make sure sketch is 3 channels
    transforms.ToTensor(),                       # Convert to tensor [0, 1]
    transforms.Normalize([0.5]*3, [0.5]*3)       # Normalize to [-1, 1] for Generator
])

# Centered uploader
st.markdown("<p class='upload-text'>Upload your sketch (PNG or JPG)</p>", unsafe_allow_html=True)
col_margin1, col_center, col_margin2 = st.columns([1, 2, 1])

with col_center:
    uploaded_file = st.file_uploader("", type=["png", "jpg", "jpeg"], label_visibility="collapsed")

if uploaded_file is not None:
    st.markdown("---")
    # Wrap in columns for side-by-side view
    col1, col2, col3 = st.columns([2, 1, 2], gap="large")
    
    # Handle the input image
    sketch_image = Image.open(uploaded_file).convert("RGB")
    
    # Show input immediately
    with col1:
        st.markdown("<h4 style='text-align:center;'>🖊️ Your Input Sketch</h4>", unsafe_allow_html=True)
        st.image(sketch_image, use_container_width=True)
    
    with col2:
        # A nice arrow pointing to the result
        st.markdown("<br><br><br><br><br><br><h1 style='text-align:center; color:#FF4B4B;'>➔</h1>", unsafe_allow_html=True)

    with col3:
        st.markdown("<h4 style='text-align:center;'>📸 AI Generated Photo</h4>", unsafe_allow_html=True)
        
        # Load model and predict
        try:
            with st.spinner("🧠 AI is painting your image..."):
                model = load_model()
                
                # Preprocess input image
                input_tensor = input_transform(sketch_image).unsqueeze(0) # Add batch dim: [1, 3, 256, 256]
                
                # Run Generator Forward Pass
                with torch.no_grad():
                    start_time = time.time()
                    output_tensor = model(input_tensor)
                    end_time = time.time()
                
                # Postprocess Output Image: Denormalize [-1,1] → [0,1] → [0, 255]
                # clamp(-1, 1) prevents extreme blown-out pixels
                output_array = ((output_tensor.squeeze().permute(1,2,0).clamp(-1,1) * 0.5 + 0.5).numpy() * 255).astype("uint8")
                result_image = Image.fromarray(output_array)
                
                # Show the resulting masterpiece!
                st.image(result_image, use_container_width=True)
                st.caption(f"⚡ Generated in {end_time - start_time:.2f} seconds via CPU")
                st.balloons()
                
        except Exception as e:
            st.error(f"Error during generation: {e}")

# Footer
st.markdown("---")
st.markdown("<p style='text-align:center; color:#888888; font-size:0.9rem;'>Powered by PyTorch & Hugging Face • Built with Streamlit</p>", unsafe_allow_html=True)
