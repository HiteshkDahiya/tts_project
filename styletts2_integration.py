# styletts2_integration.py
import torch_patch
import sys
import os
from pathlib import Path
import torch
import yaml
import torch.nn as nn
import soundfile as sf




# -------------------------------------------------
# 1. PATH SETUP (MOST IMPORTANT PART)
# -------------------------------------------------
ROOT = Path(__file__).parent.resolve()
STYLETTS2_DIR = ROOT / "StyleTTS2"

sys.path.insert(0, str(STYLETTS2_DIR))
sys.path.insert(0, str(STYLETTS2_DIR / "Modules"))
sys.path.insert(0, str(STYLETTS2_DIR / "Utils"))
# -------------------------------------------------
# 2. Windows ESPEAK FIX
# -------------------------------------------------
os.environ["PHONEMIZER_ESPEAK_LIBRARY"] = r"C:\Program Files\eSpeak NG\libespeak-ng.dll"
os.environ["PHONEMIZER_ESPEAK_PATH"] = r"C:\Program Files\eSpeak NG"

# -------------------------------------------------
# 3. IMPORTS (AFTER PATH FIX)
# -------------------------------------------------
from munch import Munch
from text_utils import TextCleaner
from Utils.PLBERT.util import load_plbert
from Modules.diffusion.sampler import (
    DiffusionSampler,
    ADPM2Sampler,
    KarrasSchedule,
)
from models import build_model, load_ASR_models, load_F0_models
from phonemizer.backend import EspeakBackend

MAX_TOKENS = 100
MAX_DIFFUSION_FRAMES = 160

# -------------------------------------------------
def length_to_mask(lengths):
    mask = torch.arange(lengths.max()).unsqueeze(0).to(lengths.device)
    return mask >= lengths.unsqueeze(1)

# -------------------------------------------------
def log_tensor(name, tensor):
    if tensor is None:
        print(f"[DEBUG] {name}: None")
        return
    print(
        f"[DEBUG] {name}: shape={tuple(tensor.shape)}, "
        f"dtype={tensor.dtype}, device={tensor.device}"
    )


class StyleTTS2Inference:
    def __init__(
        self,
        model_path="models/epoch_2nd_00100.pth",
        config_path="models/config.yml",
        device=None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🔥 StyleTTS2 device: {self.device}")

        # ----------------- CONFIG -----------------
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        self.sample_rate = config["preprocess_params"]["sr"]
        params = Munch.fromDict(config["model_params"])

        # ----------------- ASR -----------------
        try:
            print("Loading ASR models...")
            text_aligner = load_ASR_models(
                str(STYLETTS2_DIR / "Utils/ASR/epoch_00080.pth"),
                str(STYLETTS2_DIR / "Utils/ASR/config.yml"),
            )
        except Exception as e:
            print(f"⚠ ASR loading failed: {e}")
            print("Trying alternative ASR loading...")
            
            # Import here to avoid circular imports
            import sys
            sys.path.insert(0, str(STYLETTS2_DIR / "Utils/ASR"))
            
            try:
                from models import ASRCNN
                
                # Load ASR config
                asr_config_path = str(STYLETTS2_DIR / "Utils/ASR/config.yml")
                with open(asr_config_path, 'r') as f:
                    asr_config = yaml.safe_load(f)
                
                # Create ASR model
                asr_model = ASRCNN(asr_config['ASRCNN'])
                
                # Load checkpoint with weights_only=False
                asr_checkpoint = torch.load(
                    str(STYLETTS2_DIR / "Utils/ASR/epoch_00080.pth"),
                    map_location="cpu",
                    weights_only=False
                )
                asr_model.load_state_dict(asr_checkpoint['model'])
                text_aligner = asr_model
                text_aligner.to(self.device).eval()
                print("✓ ASR loaded via alternative method")
                
            except Exception as e2:
                print(f"❌ Alternative ASR loading also failed: {e2}")
                raise RuntimeError(f"Failed to load ASR model: {e2}")

        # ----------------- F0 -----------------
        try:
            print("Loading F0 models...")
            pitch_extractor = load_F0_models(
                str(STYLETTS2_DIR / "Utils/JDC/bst.t7")
            )
        except Exception as e:
            print(f"⚠ F0 loading failed: {e}")
            print("Trying alternative F0 loading...")
            
            try:
                # Load F0 model directly
                f0_path = str(STYLETTS2_DIR / "Utils/JDC/bst.t7")
                pitch_extractor = torch.load(f0_path, map_location="cpu", weights_only=False)
                if hasattr(pitch_extractor, 'eval'):
                    pitch_extractor.eval()
                print("✓ F0 loaded via alternative method")
            except Exception as e2:
                print(f"❌ Alternative F0 loading also failed: {e2}")
                raise RuntimeError(f"Failed to load F0 model: {e2}")

        # ----------------- BERT -----------------
        try:
            print("Loading PLBERT...")
            plbert = load_plbert(str(STYLETTS2_DIR / "Utils/PLBERT"))
        except Exception as e:
            print(f"⚠ PLBERT loading failed: {e}")
            print("Trying alternative PLBERT loading...")
            
            try:
                # Try to load PLBERT directly
                plbert_path = str(STYLETTS2_DIR / "Utils/PLBERT")
                # Check if it's a directory with checkpoint files
                if (STYLETTS2_DIR / "Utils/PLBERT/config.yml").exists():
                    with open(str(STYLETTS2_DIR / "Utils/PLBERT/config.yml"), 'r') as f:
                        plbert_config = yaml.safe_load(f)
                    
                    # You'll need to implement or import the PLBERT model creation
                    # This is a placeholder - you need the actual PLBERT model class
                    print("ℹ PLBERT requires specific model architecture")
                    print("  Please ensure PLBERT model files are in Utils/PLBERT/")
                    raise RuntimeError("PLBERT loading not implemented in fallback")
                else:
                    raise RuntimeError(f"PLBERT directory not found or incomplete: {plbert_path}")
                    
            except Exception as e2:
                print(f"❌ Alternative PLBERT loading also failed: {e2}")
                raise RuntimeError(f"Failed to load PLBERT: {e2}")

        # ----------------- MODEL -----------------
        print("Building main model...")
        self.model = build_model(
            params,
            text_aligner,
            pitch_extractor,
            plbert,
        )

        # ----------------- LOAD MAIN CHECKPOINT -----------------
        print(f"Loading main checkpoint from: {model_path}")
        
        # Safe loader function
        def safe_torch_load(path, map_location="cpu"):
            """Safe loader that handles PyTorch 2.6 weights_only issues"""
            try:
                # First try with weights_only=True (safest)
                return torch.load(path, map_location=map_location, weights_only=True)
            except Exception as e1:
                print(f"  weights_only=True failed: {type(e1).__name__}")
                try:
                    # Try with safe_globals if available (PyTorch 2.6+)
                    import torch.serialization
                    if hasattr(torch.serialization, 'safe_globals'):
                        with torch.serialization.safe_globals([getattr]):
                            return torch.load(path, map_location=map_location, weights_only=True)
                except Exception as e2:
                    print(f"  safe_globals failed: {type(e2).__name__}")
                    # Last resort: use weights_only=False
                    print("  Using weights_only=False (proceed with caution)")
                    return torch.load(path, map_location=map_location, weights_only=False)
        
        # Load main checkpoint
        ckpt = safe_torch_load(model_path, "cpu")
        ckpt = ckpt["net"] if "net" in ckpt else ckpt
        
        print("\n===== CHECKPOINT DEBUG =====")
        for k in ckpt:
            if "bert" in k or "slm" in k:
                for p_name, p in ckpt[k].items():
                    if "weight" in p_name:
                        print(f"[CKPT] {k}.{p_name} -> {tuple(p.shape)}")
                        break
        print("===== END CHECKPOINT DEBUG =====\n")
        
        # Load checkpoint into model
        for k in self.model:
            if k in ckpt:
                self.model[k].load_state_dict(
                    {kk.replace("module.", ""): vv for kk, vv in ckpt[k].items()},
                    strict=False,
                )
                self.model[k].to(self.device).eval()
                print(f"✓ Loaded {k}")
            else:
                print(f"⚠ Warning: No checkpoint found for {k}")

        # Rest of the initialization...
        # ----------------- SAMPLER -----------------
        self.sampler = DiffusionSampler(
            self.model.diffusion.diffusion,
            sampler=ADPM2Sampler(),
            sigma_schedule=KarrasSchedule(0.0001, 3.0, 9.0),
            clamp=False,
        )

        # ----------------- TEXT -----------------
        self.cleaner = TextCleaner()
        self.phonemizer = EspeakBackend(
            language="en-us",
            preserve_punctuation=True,
            with_stress=True,
        )

        # ----------------- PROJECTION LAYERS -----------------
        # BERT encoder output: 512 → predictor expects: 512
        # self.berttopredictor = nn.Linear(512, 512).to(self.device)
        # self.berttopredictor.eval()
        # print("Added bert_encoder → predictor projection: 512 → 512")
        
        # # Style projection: BERT 768 → style 128
        # self.style_projection = nn.Linear(768, 128).to(self.device)
        # self.style_projection.eval()
        # print("Added style projection: 768 → 128")

        # # Encoder output projection: 640 → 512 for decoder
        # self.en_projection = nn.Linear(640, 512).to(self.device)
        # self.en_projection.eval()
        # print("Added encoder output projection: 640 → 512")

        print("✅ StyleTTS2 loaded successfully")

        # ----------------- DIAGNOSTICS -----------------
        print("\n===== BERT_ENCODER ARCHITECTURE =====")
        if hasattr(self.model, 'bert_encoder'):
            print(f"bert_encoder type: {type(self.model.bert_encoder)}")
            for name, module in self.model.bert_encoder.named_modules():
                if isinstance(module, nn.Linear):
                    print(f"{name}: in={module.in_features}, out={module.out_features}")
                    break
        print("===== END BERT_ENCODER ARCHITECTURE =====\n")
        
        print("\n===== PREDICTOR ARCHITECTURE =====")
        if hasattr(self.model, 'predictor'):
            print(f"predictor type: {type(self.model.predictor)}")
            if hasattr(self.model.predictor, 'text_encoder'):
                te = self.model.predictor.text_encoder
                print(f"predictor.text_encoder type: {type(te)}")
                
                # Check ALL linear layers to understand the architecture
                print("\n  All Linear layers in text_encoder:")
                for name, module in te.named_modules():
                    if isinstance(module, nn.Linear):
                        print(f"    {name}: in={module.in_features}, out={module.out_features}")
        print("===== END PREDICTOR ARCHITECTURE =====\n")
        
        print("\n===== PREDICTOR TEXT_ENCODER DETAILED ARCHITECTURE =====")
        if hasattr(self.model.predictor, 'text_encoder'):
            te = self.model.predictor.text_encoder
            print(f"text_encoder type: {type(te)}")
            
            # Print all submodules
            for name, module in te.named_children():
                print(f"  {name}: {type(module)}")
                if hasattr(module, 'in_features') and hasattr(module, 'out_features'):
                    print(f"    in_features: {module.in_features}, out_features: {module.out_features}")
                if hasattr(module, 'hidden_size'):
                    print(f"    hidden_size: {module.hidden_size}")
                if hasattr(module, 'input_size'):
                    print(f"    input_size: {module.input_size}")
                    
        print("===== END DETAILED ARCHITECTURE =====\n")
        
        print("\n===== DECODER ARCHITECTURE =====")
        if hasattr(self.model, 'decoder'):
            decoder = self.model.decoder
            print(f"decoder type: {type(decoder)}")
            
            # Check for style-related layers
            for name, module in decoder.named_modules():
                if isinstance(module, nn.Linear):
                    print(f"  {name}: in={module.in_features}, out={module.out_features}")
                if isinstance(module, nn.Conv1d):
                    print(f"  {name}: in={module.in_channels}, out={module.out_channels}, kernel={module.kernel_size}")
        print("===== END DECODER ARCHITECTURE =====\n")
        # In the __init__ method, add vocoder diagnostics
        print("\n===== VOCODER ARCHITECTURE =====")
        if hasattr(self.model, 'vocoder'):
            vocoder = self.model.vocoder
            print(f"vocoder type: {type(vocoder)}")
            
            # Check vocoder structure
            if hasattr(vocoder, 'inference'):
                print(f"vocoder has inference method")
            
            # Try to get input dimensions
            for name, module in vocoder.named_modules():
                if isinstance(module, nn.Conv1d):
                    print(f"  {name}: in={module.in_channels}, out={module.out_channels}, kernel={module.kernel_size}")
                if isinstance(module, nn.ConvTranspose1d):
                    print(f"  {name}: in={module.in_channels}, out={module.out_channels}, kernel={module.kernel_size}")
        print("===== END VOCODER ARCHITECTURE =====\n")
        print(f"\n[DEBUG] BERT encoder max_length attribute: {getattr(self.model.bert_encoder, 'max_length', 'NOT SET')}")
        
        print("\n===== MODEL STRUCTURE DIAGNOSTICS =====")
        print("Available model keys:")
        for key in self.model.keys():
            print(f"  - {key}: {type(self.model[key])}")
        
        # Check text_encoder specifically
        if hasattr(self.model, 'text_encoder'):
            print(f"\ntext_encoder type: {type(self.model.text_encoder)}")
            # Try to get input dimensions
            try:
                # Check if it has forward method with specific signature
                import inspect
                sig = inspect.signature(self.model.text_encoder.forward)
                print(f"  Forward signature: {sig}")
            except:
                pass
        else:
            print("\n⚠ text_encoder not found in model!")
        
        # Check if text_encoder is actually the same as bert_encoder
        if hasattr(self.model, 'text_encoder') and hasattr(self.model, 'bert_encoder'):
            if self.model.text_encoder is self.model.bert_encoder:
                print("⚠ text_encoder is the same as bert_encoder!")
            else:
                print("✓ text_encoder and bert_encoder are different")
        
        print("===== END DIAGNOSTICS =====\n")
    # -------------------------------------------------
    # styletts2_integration.py - UPDATED SYNTHESIZE METHOD

    def synthesize(
        self,
        text,
        alpha=0.3,
        beta=0.7,
        diffusion_steps=5,
        embedding_scale=1.0,
    ):
        # Clean and phonemize text
        text = text.strip()
        text = text.replace('"', '')
        ps = self.phonemizer.phonemize([text])[0]
        
        # Tokenize phonemes
        try:
            import nltk
            nltk.download('punkt', quiet=True)
            ps = nltk.word_tokenize(ps)
            ps = ' '.join(ps)
        except:
            pass
        
        tokens = self.cleaner(ps)
        
        # Add start token
        tokens.insert(0, 0)
        
        # Limit length
        # if len(tokens) > 200:
        #     print(f"⚠ Truncating from {len(tokens)} to 200 tokens")
        #     tokens = tokens[:200]
        
        tokens = torch.LongTensor(tokens).unsqueeze(0).to(self.device)
        
        import numpy as np
        
        with torch.no_grad():
            # Get lengths and mask
            input_lengths = torch.LongTensor([tokens.shape[-1]]).to(self.device)
            text_mask = length_to_mask(input_lengths).to(tokens.device)
            
            print(f"\n[SYNTHESIS DEBUG]")
            print(f"Tokens: {tokens.shape}")
            print(f"Input lengths: {input_lengths}")
            
            # 1. Get BERT output
            bert_dur = self.model.bert(tokens, attention_mask=(~text_mask).int())
            print(f"bert_dur shape: {bert_dur.shape}")
            
            # 2. BERT encoder (768 -> 512)
            d_en = self.model.bert_encoder(bert_dur).transpose(-1, -2)
            print(f"d_en shape: {d_en.shape}")
            
            # 3. Use text_encoder
            t_en = self.model.text_encoder(tokens, input_lengths, text_mask)
            print(f"t_en shape: {t_en.shape}")
            
            # 4. GENERATE STYLE USING DIFFUSION SAMPLER (CRITICAL!)
            print("\n[STYLE GENERATION] Using diffusion sampler...")
            
            # Create noise for diffusion
            noise = torch.randn(1, 1, 256).to(self.device)
            
            # Use the sampler to generate style
            # Note: In original code, they use bert_dur[0].unsqueeze(0) as embedding
            s_pred = self.sampler(
                noise,
                embedding=bert_dur[0].unsqueeze(0),  # Use first token's BERT embedding
                num_steps=diffusion_steps,
                embedding_scale=embedding_scale
            ).squeeze(0)  # Should be [1, 256]
            
            print(f"Generated s_pred shape: {s_pred.shape}")
            
            # Split style vector: first 128 for ref, last 128 for s
            s = s_pred[:, 128:]    # For predictor
            ref = s_pred[:, :128]  # For decoder
            
            print(f"Style s shape: {s.shape}")
            print(f"Style ref shape: {ref.shape}")
            
            # 5. Use predictor.text_encoder (DurationEncoder)
            d = self.model.predictor.text_encoder(d_en, s, input_lengths, text_mask)
            print(f"predictor.text_encoder output shape: {d.shape}")
            
            # 6. Duration prediction
            x, _ = self.model.predictor.lstm(d)
            duration = torch.sigmoid(self.model.predictor.duration_proj(x)).sum(-1)
            
            # Scale and clamp
            duration = torch.round(duration / (alpha * beta)).clamp(min=1) 
            total_frames = int(duration.sum().item())
            
            print(f"\nDuration prediction:")
            print(f"  Raw: {duration.sum().item():.2f}")
            print(f"  Scaled (beta={beta}): {total_frames} frames")
            print(f"  Expected seconds: {total_frames * 0.0125:.2f}s")

            print
            
            # 7. Create alignment matrix
            T = total_frames
            aln = torch.zeros(tokens.size(1), T).to(self.device)
            
            t = 0
            for i, d_val in enumerate(duration[0]):
                d_int = int(d_val.item())
                if d_int > 0 and t + d_int <= T:
                    aln[i, t:t + d_int] = 1
                t += d_int
            
            print(f"\nAlignment matrix: {aln.shape}")
            
            # 8. Align encoder outputs
            t_en_aligned = t_en @ aln.unsqueeze(0)  # [1, 512, T]
            print(f"t_en_aligned shape: {t_en_aligned.shape}")
            
            d_aligned = (d.transpose(-1, -2) @ aln.unsqueeze(0))  # [1, 640, T]
            print(f"d_aligned shape: {d_aligned.shape}")
            
            # 9. Predict F0 and noise
            f0, noise_pred = self.model.predictor.F0Ntrain(d_aligned, s)
            print(f"F0 shape: {f0.shape}")
            print(f"Noise shape: {noise_pred.shape}")
            
            # 10. Call decoder
            print(f"\nCalling decoder with:")
            print(f"  Input: {t_en_aligned.shape}")
            print(f"  F0: {f0.shape}")
            print(f"  Noise: {noise_pred.shape}")
            print(f"  Style: {ref.shape}")
            
            audio = self.model.decoder(t_en_aligned, f0, noise_pred, ref)
            print(f"Decoder output shape: {audio.shape}")
            
            # 11. Process audio output
            if audio.dim() == 3:
                audio = audio.squeeze(0)  # Remove batch
            if audio.dim() == 2:
                audio = audio.mean(dim=0)  # Mix channels if stereo
            
            audio_np = audio.cpu().numpy().astype(np.float32)
            
            # Analyze audio
            max_val = np.max(np.abs(audio_np))
            rms = np.sqrt(np.mean(audio_np**2))
            
            print(f"\nAudio analysis:")
            print(f"  Max amplitude: {max_val:.6f}")
            print(f"  RMS: {rms:.6f}")
            print(f"  Length: {len(audio_np)} samples")
            print(f"  Duration: {len(audio_np) / self.sample_rate:.2f} seconds")
            
            # Normalize
            if max_val > 0:
                audio_np = audio_np / (max_val * 1.05)  # Leave 5% headroom
            
            # Save for debugging
            # import soundfile as sf
            # sf.write("debug_output.wav", audio_np, self.sample_rate)
            # print(f"✅ Saved to debug_output.wav")
            
            return audio_np, self.sample_rate