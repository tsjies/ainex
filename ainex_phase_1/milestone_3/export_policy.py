#!/usr/bin/env python3
"""
Export Trained Policy to ONNX for Raspberry Pi Deployment

This script exports a trained RSL-RL policy to ONNX format for efficient
inference on the Raspberry Pi.

Usage:
    python export_policy.py --checkpoint /path/to/model_XXX.pt --output policy.onnx

Author: Ainex Project
"""

import argparse
import os
import torch
import torch.nn as nn
import numpy as np


class ObservationNormalizer(nn.Module):
    """Observation normalizer from RSL-RL."""
    
    def __init__(self, num_obs: int):
        super().__init__()
        self.register_buffer('mean', torch.zeros(1, num_obs))
        self.register_buffer('std', torch.ones(1, num_obs))
    
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return (obs - self.mean) / (self.std + 1e-8)


class PolicyNetwork(nn.Module):
    """
    Standalone policy network for ONNX export.
    
    Architecture matches RSL-RL's ActorCritic MLP policy.
    """
    
    def __init__(self, 
                 num_obs: int = 56,
                 num_actions: int = 12,
                 hidden_dims: list = [512, 256, 128],
                 activation: str = 'elu',
                 use_normalizer: bool = True):
        super().__init__()
        
        self.num_obs = num_obs
        self.num_actions = num_actions
        self.use_normalizer = use_normalizer
        
        # Observation normalizer
        if use_normalizer:
            self.normalizer = ObservationNormalizer(num_obs)
        
        # Build MLP layers
        layers = []
        in_dim = num_obs
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, hidden_dim))
            if activation == 'elu':
                layers.append(nn.ELU())
            elif activation == 'relu':
                layers.append(nn.ReLU())
            elif activation == 'tanh':
                layers.append(nn.Tanh())
            in_dim = hidden_dim
        
        # Output layer (mean of action distribution)
        layers.append(nn.Linear(in_dim, num_actions))
        
        self.mlp = nn.Sequential(*layers)
    
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Forward pass - returns action means."""
        if self.use_normalizer:
            obs = self.normalizer(obs)
        return self.mlp(obs)


def load_rsl_rl_checkpoint(checkpoint_path: str) -> tuple:
    """
    Load RSL-RL checkpoint and extract policy weights.
    
    RSL-RL saves checkpoints with structure:
    - 'model_state_dict': full ActorCritic state dict
    - 'optimizer_state_dict': optimizer state
    - etc.
    
    The actor network weights are prefixed with 'actor.'
    """
    print(f"Loading checkpoint: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # Handle different checkpoint formats
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    elif 'actor_state_dict' in checkpoint:
        state_dict = checkpoint['actor_state_dict']
    else:
        # Assume the checkpoint IS the state dict
        state_dict = checkpoint
    
    # Extract actor weights and normalizer
    actor_weights = {}
    normalizer_weights = {}
    
    for key, value in state_dict.items():
        if key.startswith('actor_obs_normalizer.'):
            # Extract normalizer weights
            norm_key = key.replace('actor_obs_normalizer.', '')
            if norm_key == '_mean':
                normalizer_weights['mean'] = value
            elif norm_key == '_std':
                normalizer_weights['std'] = value
        elif key.startswith('actor.'):
            # Map actor.X to mlp.X
            new_key = key.replace('actor.', 'mlp.')
            actor_weights[new_key] = value
        elif key.startswith('a2c_network.actor.'):
            new_key = key.replace('a2c_network.actor.', 'mlp.')
            actor_weights[new_key] = value
    
    if not actor_weights:
        print("Warning: Could not find actor weights with expected prefixes.")
        print("Available keys:", list(state_dict.keys())[:10], "...")
        for key, value in state_dict.items():
            if 'mlp' in key.lower() or 'fc' in key.lower():
                actor_weights[key] = value
    
    return actor_weights, normalizer_weights, checkpoint


def infer_network_architecture(state_dict: dict) -> tuple:
    """
    Infer network architecture from state dict.
    
    Returns:
        (num_obs, num_actions, hidden_dims)
    """
    # Find weight matrices and sort by layer index
    # Keys like 'mlp.0.weight', 'mlp.2.weight', etc.
    layer_keys = sorted([k for k in state_dict.keys() if 'weight' in k])
    
    num_obs = None
    num_actions = None
    hidden_dims = []
    
    for i, key in enumerate(layer_keys):
        weight = state_dict[key]
        out_dim, in_dim = weight.shape
        
        if i == 0:
            # First layer: input is num_obs, output is first hidden
            num_obs = in_dim
            hidden_dims.append(out_dim)
        elif i == len(layer_keys) - 1:
            # Last layer: output is num_actions
            num_actions = out_dim
        else:
            # Middle layers: output dims are hidden dims
            hidden_dims.append(out_dim)
    
    return num_obs, num_actions, hidden_dims


def export_to_onnx(policy: nn.Module, 
                   output_path: str,
                   num_obs: int = 56,
                   opset_version: int = 11):
    """
    Export policy to ONNX format.
    """
    policy.eval()
    
    # Create dummy input
    dummy_input = torch.randn(1, num_obs)
    
    # Export
    print(f"Exporting to ONNX: {output_path}")
    torch.onnx.export(
        policy,
        dummy_input,
        output_path,
        input_names=['observation'],
        output_names=['action'],
        dynamic_axes={
            'observation': {0: 'batch_size'},
            'action': {0: 'batch_size'}
        },
        opset_version=opset_version,
        do_constant_folding=True,
    )
    
    print(f"ONNX export complete!")
    
    # Verify the export
    try:
        import onnx
        model = onnx.load(output_path)
        onnx.checker.check_model(model)
        print("ONNX model verification passed!")
    except ImportError:
        print("Note: Install 'onnx' package to verify the exported model")
    except Exception as e:
        print(f"ONNX verification warning: {e}")


def export_to_torchscript(policy: nn.Module,
                          output_path: str,
                          num_obs: int = 56):
    """
    Export policy to TorchScript format (alternative to ONNX).
    """
    policy.eval()
    
    # Create dummy input
    dummy_input = torch.randn(1, num_obs)
    
    # Trace the model
    print(f"Exporting to TorchScript: {output_path}")
    traced = torch.jit.trace(policy, dummy_input)
    traced.save(output_path)
    
    print(f"TorchScript export complete!")


def main():
    parser = argparse.ArgumentParser(description='Export trained policy to ONNX/TorchScript')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to RSL-RL checkpoint (.pt file)')
    parser.add_argument('--output', type=str, default='policy.onnx',
                        help='Output path for exported model')
    parser.add_argument('--format', type=str, choices=['onnx', 'torchscript', 'both'],
                        default='onnx', help='Export format')
    parser.add_argument('--num-obs', type=int, default=56,
                        help='Number of observations (default: 56)')
    parser.add_argument('--num-actions', type=int, default=12,
                        help='Number of actions (default: 12)')
    parser.add_argument('--hidden-dims', type=int, nargs='+', default=[512, 256, 128],
                        help='Hidden layer dimensions')
    parser.add_argument('--activation', type=str, default='elu',
                        choices=['elu', 'relu', 'tanh'],
                        help='Activation function')
    parser.add_argument('--auto-detect', action='store_true',
                        help='Auto-detect architecture from checkpoint')
    args = parser.parse_args()
    
    # Load checkpoint
    actor_weights, normalizer_weights, full_checkpoint = load_rsl_rl_checkpoint(args.checkpoint)
    
    # Determine architecture
    if args.auto_detect and actor_weights:
        num_obs, num_actions, hidden_dims = infer_network_architecture(actor_weights)
        print(f"Auto-detected architecture:")
        print(f"  Observations: {num_obs}")
        print(f"  Actions: {num_actions}")
        print(f"  Hidden dims: {hidden_dims}")
    else:
        num_obs = args.num_obs
        num_actions = args.num_actions
        hidden_dims = args.hidden_dims
    
    # Check if we have normalizer
    has_normalizer = bool(normalizer_weights)
    print(f"  Has normalizer: {has_normalizer}")
    
    # Create policy network
    policy = PolicyNetwork(
        num_obs=num_obs,
        num_actions=num_actions,
        hidden_dims=hidden_dims,
        activation=args.activation,
        use_normalizer=has_normalizer
    )
    
    # Build combined state dict
    combined_weights = {}
    for key, value in actor_weights.items():
        combined_weights[key] = value
    
    if has_normalizer:
        for key, value in normalizer_weights.items():
            combined_weights[f'normalizer.{key}'] = value
    
    # Load weights
    if combined_weights:
        try:
            policy.load_state_dict(combined_weights, strict=False)
            print("Loaded weights successfully!")
        except Exception as e:
            print(f"Warning: Could not load weights directly: {e}")
            print("Trying alternative loading method...")
            
            # Try loading by matching shapes
            policy_state = policy.state_dict()
            loaded = []
            for policy_key in policy_state.keys():
                for ckpt_key, ckpt_val in combined_weights.items():
                    if policy_state[policy_key].shape == ckpt_val.shape:
                        policy_state[policy_key] = ckpt_val
                        loaded.append(f"  {policy_key} <- {ckpt_key}")
                        break
            policy.load_state_dict(policy_state)
            for msg in loaded:
                print(msg)
    else:
        print("Warning: No weights loaded, exporting with random weights!")
    
    # Export
    if args.format in ['onnx', 'both']:
        onnx_path = args.output if args.output.endswith('.onnx') else args.output.replace('.pt', '.onnx')
        if not onnx_path.endswith('.onnx'):
            onnx_path += '.onnx'
        export_to_onnx(policy, onnx_path, num_obs)
    
    if args.format in ['torchscript', 'both']:
        ts_path = args.output.replace('.onnx', '.pt') if args.output.endswith('.onnx') else args.output
        if not ts_path.endswith('.pt'):
            ts_path += '.pt'
        ts_path = ts_path.replace('.pt', '_traced.pt')
        export_to_torchscript(policy, ts_path, num_obs)
    
    # Test inference
    print("\n--- Testing inference ---")
    policy.eval()
    test_obs = torch.randn(1, num_obs)
    with torch.no_grad():
        test_action = policy(test_obs)
    print(f"Input shape: {test_obs.shape}")
    print(f"Output shape: {test_action.shape}")
    print(f"Sample output: {test_action.numpy().flatten()[:4]}...")


if __name__ == "__main__":
    main()

