import argparse
import torch
from utils.helpers import load_cfg
from models.autoencoder import VariationalAutoEncoder


def compress(model, input_tensor, device):
    with torch.no_grad():
        x = input_tensor.float().to(device)
        # encode 返回 mu, logvar
        mu, logvar = model.encode(x)
        # 压缩时通常只保存 mu (均值)
        return mu.cpu()


def reconstruct(model, latents, device):
    with torch.no_grad():
        z = latents.to(device)
        recon = model.decode(z)
        return recon.cpu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config.yaml')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--mode', type=str, required=True, choices=['compress', 'reconstruct'])
    parser.add_argument('--input', type=str, required=True)
    parser.add_argument('--output', type=str, required=True)
    args = parser.parse_args()
    
    cfg = load_cfg(args.config)
    print(f"Loaded config: {args.config}")
    device = f'cuda:{0}' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    model = VariationalAutoEncoder(cfg).to(device)
    checkpoint = torch.load(args.checkpoint, weights_only=False)
    # 处理可能的 key 不匹配 (如果之前的 key 有 module. 前缀)
    state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.eval()
    
    if args.mode == 'compress':
        input_tensor = torch.load(args.input, weights_only=True)
        print(f"Loaded input tensor shape: {input_tensor.shape}")
        
        latents = compress(model, input_tensor, device)
        
        torch.save(latents, f"{args.output}")
        print(f"Latents (mu) saved to {args.output}, Shape: {latents.shape}")
        
    elif args.mode == 'reconstruct':
        latents = torch.load(args.input, weights_only=True)
        print(f"Loaded latents tensor shape: {latents.shape}")
        
        reconstructed = reconstruct(model, latents, device)
        
        torch.save(reconstructed, f"{args.output}")
        print(f"Reconstruction saved to {args.output}, Shape: {reconstructed.shape}")


if __name__ == '__main__':
    main()