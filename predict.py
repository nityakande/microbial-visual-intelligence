"""
Quick inference — Microbial Visual Intelligence System
Run: python predict.py --image path/to/image.jpg --checkpoint results/checkpoints/best_model.pth
"""
import argparse
import yaml
import torch
import numpy as np
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2

from src.models.microbial_net import MicrobialVisionNet
from src.utils.checkpoint import load_checkpoint

DIBAS_CLASSES = [
    "Acinetobacter_baumanii","Actinomyces_israelii","Bacteroides_fragilis",
    "Bifidobacterium_spp","Candida_albicans","Clostridium_difficile",
    "Clostridium_perfringens","Cryptococcus_neoformans","Enterococcus_faecalis",
    "Enterococcus_faecium","Escherichia_coli","Fusobacterium_nucleatum",
    "Haemophilus_influenzae","Helicobacter_pylori","Klebsiella_pneumoniae",
    "Lactobacillus_acidophilus","Listeria_monocytogenes","Micrococcus_luteus",
    "Moraxella_catarrhalis","Neisseria_gonorrhoeae","Neisseria_meningitidis",
    "Prevotella_melaninogenica","Propionibacterium_acnes","Proteus_mirabilis",
    "Pseudomonas_aeruginosa","Salmonella_typhimurium","Staphylococcus_aureus",
    "Staphylococcus_epidermidis","Streptococcus_agalactiae","Streptococcus_pneumoniae",
    "Streptococcus_pyogenes","Treponema_pallidum","Vibrio_cholerae",
]

def predict(image_path: str, checkpoint: str, top_k: int = 3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MicrobialVisionNet(num_classes=33, pretrained=False).to(device)
    load_checkpoint(model, checkpoint, device=device)
    model.eval()

    transform = A.Compose([
        A.Resize(224, 224),
        A.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
        ToTensorV2(),
    ])
    img = np.array(Image.open(image_path).convert("RGB"))
    tensor = transform(image=img)["image"].unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    top_indices = probs.argsort()[::-1][:top_k]
    print(f"\nTop-{top_k} predictions for: {image_path}")
    print("-" * 45)
    for i, idx in enumerate(top_indices, 1):
        name = DIBAS_CLASSES[idx] if idx < len(DIBAS_CLASSES) else f"Class_{idx}"
        print(f"  {i}. {name:<35} {probs[idx]*100:6.2f}%")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", default="results/checkpoints/best_model.pth")
    parser.add_argument("--top_k", type=int, default=3)
    args = parser.parse_args()
    predict(args.image, args.checkpoint, args.top_k)
