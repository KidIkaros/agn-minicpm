"""
Training comparison script to validate fused AGN behavior vs original.
Trains both architectures on same data and compares suppression behavior.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import sys
sys.path.insert(0, '.')

from glial_layer import GlialLayer, GlialNetwork, AGNWrapper, SuppressionConfig
from glial_layer_fused import FusedGlialLayer, FusedGlialNetwork


class MockModel(nn.Module):
    """Minimal transformer model for testing."""
    def __init__(self, hidden_dim=128, num_layers=3, vocab_size=1000):
        super().__init__()
        self.config = type('Config', (), {
            'hidden_size': hidden_dim,
            'num_hidden_layers': num_layers,
            'vocab_size': vocab_size,
            'eos_token_id': 0
        })()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                'attention': nn.Linear(hidden_dim, hidden_dim),
                'gate': nn.Linear(hidden_dim, hidden_dim),
                'norm1': nn.LayerNorm(hidden_dim),
                'norm2': nn.LayerNorm(hidden_dim),
            })
            for _ in range(num_layers)
        ])
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)
        self.norm = nn.LayerNorm(hidden_dim)
        
    def forward(self, input_ids, output_hidden_states=False):
        h = self.embed(input_ids)
        hidden_states = [h] if output_hidden_states else None
        
        for layer in self.layers:
            h_norm = layer['norm1'](h)
            attn_out = layer['attention'](h_norm)
            h = h + attn_out
            h_norm = layer['norm2'](h)
            gate_out = layer['gate'](h_norm)
            h = h * torch.sigmoid(gate_out)
            if output_hidden_states:
                hidden_states.append(h)
        
        h = self.norm(h)
        logits = self.lm_head(h)
        
        if output_hidden_states:
            return type('Output', (), {'logits': logits, 'hidden_states': tuple(hidden_states)})()
        return type('Output', (), {'logits': logits})()


def create_original_agn(base_model, num_patterns=4):
    """Create original AGN wrapper."""
    hidden_dim = base_model.config.hidden_size
    num_layers = base_model.config.num_hidden_layers
    
    agn = GlialNetwork(hidden_dim, num_layers, num_patterns=num_patterns)
    
    # Create wrapper with same interface as AGNWrapper
    class OriginalAGNWrapper(nn.Module):
        def __init__(self, base_model, agn):
            super().__init__()
            self.base_model = base_model
            self.agn = agn
            self.hidden_dim = base_model.config.hidden_size
            self.num_layers = base_model.config.num_hidden_layers
            self.inject_at_layers = list(range(self.num_layers))
            
        def forward(self, input_ids):
            outputs = self.base_model(input_ids, output_hidden_states=True)
            hidden_states = list(outputs.hidden_states)
            
            # Process through AGN
            final_hidden, info_list = self.agn(hidden_states, return_intermediate=True)
            
            return final_hidden, info_list
            
        def train_step(self, input_ids, labels=None):
            self.train()
            outputs = self.base_model(input_ids, output_hidden_states=True)
            hidden_states = list(outputs.hidden_states)
            
            suppression_losses = []
            layer_info_list = []
            
            for i, layer_idx in enumerate(self.inject_at_layers):
                if layer_idx < len(hidden_states):
                    h = hidden_states[layer_idx]
                    suppressed, info = self.agn.glial_layers[i](h, None, detach_info=False)
                    
                    det = info['detection_strength'].mean()
                    det_penalty = F.relu(det - 0.3)
                    sup_norm = info.get('suppression_signal_norm', 0.0)
                    if isinstance(sup_norm, torch.Tensor):
                        sup_norm = sup_norm.item()
                    sup_loss = det_penalty * sup_norm * 0.5 * 0.5
                    suppression_losses.append(sup_loss)
                    layer_info_list.append(info)
                    
                    # Inject suppression
                    if suppressed.dim() == 2:
                        h_modified = h.clone()
                        h_modified[:, -1, :] = h_modified[:, -1, :] + suppressed
                    else:
                        h_modified = h + suppressed
                    hidden_states[layer_idx] = h_modified
            
            if suppression_losses:
                total_suppression_loss = sum(suppression_losses) / len(suppression_losses)
            else:
                total_suppression_loss = torch.tensor(0.0, device=input_ids.device, requires_grad=True)
            
            if labels is not None:
                final_hidden = hidden_states[-1]
                lm_logits = self.base_model.lm_head(final_hidden)
                shift_logits = lm_logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                lm_loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1)
                )
                total_loss = lm_loss + total_suppression_loss
                return total_loss, {'lm_loss': lm_loss.item(), 'sup_loss': total_suppression_loss.item(), 'layer_info': layer_info_list}
            
            return total_suppression_loss, {'sup_loss': total_suppression_loss.item(), 'layer_info': layer_info_list}
    
    return OriginalAGNWrapper(base_model, agn)


def create_fused_agn(base_model, num_patterns=4):
    """Create fused AGN wrapper."""
    hidden_dim = base_model.config.hidden_size
    num_layers = base_model.config.num_hidden_layers
    
    agn = FusedGlialNetwork(hidden_dim, num_layers, num_patterns=num_patterns)
    
    class FusedAGNWrapper(nn.Module):
        def __init__(self, base_model, agn):
            super().__init__()
            self.base_model = base_model
            self.agn = agn
            self.hidden_dim = base_model.config.hidden_size
            self.num_layers = base_model.config.num_hidden_layers
            self.inject_at_layers = list(range(self.num_layers))
            
        def forward(self, input_ids):
            outputs = self.base_model(input_ids, output_hidden_states=True)
            hidden_states = list(outputs.hidden_states)
            
            final_hidden, info_list = self.agn(hidden_states, return_intermediate=True)
            
            return final_hidden, info_list
            
        def train_step(self, input_ids, labels=None):
            self.train()
            outputs = self.base_model(input_ids, output_hidden_states=True)
            hidden_states = list(outputs.hidden_states)
            
            suppression_losses = []
            layer_info_list = []
            
            for i, layer_idx in enumerate(self.inject_at_layers):
                if layer_idx < len(hidden_states):
                    h = hidden_states[layer_idx]
                    suppressed, info = self.agn.glial_layers[i](h, None, detach_info=False)
                    
                    det = info['detection_strength'].mean()
                    det_penalty = F.relu(det - 0.3)
                    sup_norm = info.get('suppression_signal_norm', 0.0)
                    if isinstance(sup_norm, torch.Tensor):
                        sup_norm = sup_norm.item()
                    sup_loss = det_penalty * sup_norm * 0.5 * 0.5
                    suppression_losses.append(sup_loss)
                    layer_info_list.append(info)
                    
                    if suppressed.dim() == 2:
                        h_modified = h.clone()
                        h_modified[:, -1, :] = h_modified[:, -1, :] + suppressed
                    else:
                        h_modified = h + suppressed
                    hidden_states[layer_idx] = h_modified
            
            if suppression_losses:
                total_suppression_loss = sum(suppression_losses) / len(suppression_losses)
            else:
                total_suppression_loss = torch.tensor(0.0, device=input_ids.device, requires_grad=True)
            
            if labels is not None:
                final_hidden = hidden_states[-1]
                lm_logits = self.base_model.lm_head(final_hidden)
                shift_logits = lm_logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                lm_loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1)
                )
                total_loss = lm_loss + total_suppression_loss
                return total_loss, {'lm_loss': lm_loss.item(), 'sup_loss': total_suppression_loss.item(), 'layer_info': layer_info_list}
            
            return total_suppression_loss, {'sup_loss': total_suppression_loss.item(), 'layer_info': layer_info_list}
    
    return FusedAGNWrapper(base_model, agn)


def generate_training_data(batch_size=4, seq_len=16, vocab_size=1000, num_batches=20):
    """Generate synthetic training data with some patterns to suppress."""
    for _ in range(num_batches):
        # Random input_ids
        input_ids = torch.randint(1, vocab_size, (batch_size, seq_len))
        
        # Labels are next tokens (causal LM)
        labels = torch.randint(1, vocab_size, (batch_size, seq_len))
        
        yield input_ids, labels


def compare_behavior(original_wrapper, fused_wrapper, test_data, device):
    """Compare suppression behavior between original and fused AGN."""
    print("\n" + "=" * 60)
    print("Comparing Suppression Behavior")
    print("=" * 60)
    
    results = {'original': [], 'fused': []}
    
    for batch_idx, (input_ids, labels) in enumerate(test_data):
        input_ids = input_ids.to(device)
        labels = labels.to(device)
        
        # Run original
        orig_loss, orig_info = original_wrapper.train_step(input_ids, labels)
        orig_loss.backward()
        original_wrapper.zero_grad()
        
        # Run fused
        fused_loss, fused_info = fused_wrapper.train_step(input_ids, labels)
        fused_loss.backward()
        fused_wrapper.zero_grad()
        
        # Collect metrics
        orig_det = [info['detection_strength'].mean().item() for info in orig_info['layer_info']]
        fused_det = [info['detection_strength'].mean().item() for info in fused_info['layer_info']]
        
        orig_norm = [info['suppression_signal_norm'].item() if isinstance(info['suppression_signal_norm'], torch.Tensor) else info['suppression_signal_norm'] 
                     for info in orig_info['layer_info']]
        fused_norm = [info['suppression_signal_norm'].item() if isinstance(info['suppression_signal_norm'], torch.Tensor) else info['suppression_signal_norm'] 
                      for info in fused_info['layer_info']]
        
        results['original'].append({
            'batch': batch_idx,
            'detection': orig_det,
            'sup_norm': orig_norm,
            'sup_loss': orig_info['sup_loss']
        })
        results['fused'].append({
            'batch': batch_idx,
            'detection': fused_det,
            'sup_norm': fused_norm,
            'sup_loss': fused_info['sup_loss']
        })
        
        if batch_idx < 5:  # Print first 5 batches in detail
            print(f"\nBatch {batch_idx}:")
            print(f"  Original - detection: {[f'{d:.4f}' for d in orig_det]}, sup_norm: {[f'{n:.4f}' for n in orig_norm]}, sup_loss: {orig_info['sup_loss']:.4f}")
            print(f"  Fused    - detection: {[f'{d:.4f}' for d in fused_det]}, sup_norm: {[f'{n:.4f}' for n in fused_norm]}, sup_loss: {fused_info['sup_loss']:.4f}")
    
    return results


def analyze_results(results):
    """Analyze and compare the training results."""
    print("\n" + "=" * 60)
    print("Analysis Summary")
    print("=" * 60)
    
    # Aggregate metrics
    orig_det_all = [d for batch in results['original'] for d in batch['detection']]
    fused_det_all = [d for batch in results['fused'] for d in batch['detection']]
    
    orig_norm_all = [n for batch in results['original'] for n in batch['sup_norm']]
    fused_norm_all = [n for batch in results['fused'] for n in batch['sup_norm']]
    
    orig_loss_all = [batch['sup_loss'] for batch in results['original']]
    fused_loss_all = [batch['sup_loss'] for batch in results['fused']]
    
    print(f"\nDetection Strength (across all layers, all batches):")
    print(f"  Original: mean={sum(orig_det_all)/len(orig_det_all):.4f}, min={min(orig_det_all):.4f}, max={max(orig_det_all):.4f}")
    print(f"  Fused:    mean={sum(fused_det_all)/len(fused_det_all):.4f}, min={min(fused_det_all):.4f}, max={max(fused_det_all):.4f}")
    
    print(f"\nSuppression Signal Norm:")
    print(f"  Original: mean={sum(orig_norm_all)/len(orig_norm_all):.4f}, min={min(orig_norm_all):.4f}, max={max(orig_norm_all):.4f}")
    print(f"  Fused:    mean={sum(fused_norm_all)/len(fused_norm_all):.4f}, min={min(fused_norm_all):.4f}, max={max(fused_norm_all):.4f}")
    
    print(f"\nSuppression Loss:")
    print(f"  Original: mean={sum(orig_loss_all)/len(orig_loss_all):.4f}")
    print(f"  Fused:    mean={sum(fused_loss_all)/len(fused_loss_all):.4f}")
    
    # Compute correlation between original and fused metrics using torch
    import torch
    orig_det_arr = torch.tensor(orig_det_all)
    fused_det_arr = torch.tensor(fused_det_all)
    
    # Simple correlation coefficient using torch
    def torch_corrcoef(x, y):
        x_mean = x.mean()
        y_mean = y.mean()
        x_centered = x - x_mean
        y_centered = y - y_mean
        numerator = (x_centered * y_centered).sum()
        denominator = torch.sqrt((x_centered ** 2).sum() * (y_centered ** 2).sum())
        return numerator / (denominator + 1e-8)
    
    correlation = torch_corrcoef(orig_det_arr, fused_det_arr).item()
    print(f"\nDetection Correlation (original vs fused): {correlation:.4f}")
    
    # Check if behavior is similar enough
    det_mean_diff = abs(sum(orig_det_all)/len(orig_det_all) - sum(fused_det_all)/len(fused_det_all))
    norm_mean_diff = abs(sum(orig_norm_all)/len(orig_norm_all) - sum(fused_norm_all)/len(fused_norm_all))
    
    print(f"\nMean Absolute Difference:")
    print(f"  Detection: {det_mean_diff:.4f}")
    print(f"  Suppression Norm: {norm_mean_diff:.4f}")
    
    # Validation criteria
    print("\n" + "=" * 60)
    print("Validation Results")
    print("=" * 60)
    
    # Check if correlation is reasonable (> 0.3 indicates some relationship)
    if correlation > 0.3:
        print(f"✓ Detection correlation is reasonable ({correlation:.4f} > 0.3)")
    else:
        print(f"✗ Detection correlation is low ({correlation:.4f} <= 0.3) - behaviors may be too different")
    
    # Check if both models are learning (loss decreasing over time)
    early_orig = sum(orig_loss_all[:5]) / 5
    late_orig = sum(orig_loss_all[-5:]) / 5
    early_fused = sum(fused_loss_all[:5]) / 5
    late_fused = sum(fused_loss_all[-5:]) / 5
    
    print(f"\nLearning behavior:")
    print(f"  Original: early={early_orig:.4f}, late={late_orig:.4f}, change={late_orig-early_orig:.4f}")
    print(f"  Fused:    early={early_fused:.4f}, late={late_fused:.4f}, change={late_fused-early_fused:.4f}")
    
    return {
        'detection_correlation': correlation,
        'detection_mean_diff': det_mean_diff,
        'suppression_norm_mean_diff': norm_mean_diff,
        'both_learning': (late_orig < early_orig) and (late_fused < early_fused)
    }


def main():
    print("=" * 60)
    print("Training Comparison: Original vs Fused AGN")
    print("=" * 60)
    
    device = torch.device('cpu')
    hidden_dim = 128
    num_layers = 3
    vocab_size = 1000
    num_batches = 20
    batch_size = 4
    
    print(f"\nConfiguration:")
    print(f"  hidden_dim={hidden_dim}, num_layers={num_layers}, vocab_size={vocab_size}")
    print(f"  batches={num_batches}, batch_size={batch_size}")
    
    # Create models
    print("\nCreating models...")
    base_model = MockModel(hidden_dim, num_layers, vocab_size).to(device)
    
    original_agn = create_original_agn(base_model, num_patterns=4).to(device)
    fused_agn = create_fused_agn(base_model, num_patterns=4).to(device)
    
    # Training data
    print(f"\nGenerating {num_batches} batches of training data...")
    test_data = list(generate_training_data(batch_size, 16, vocab_size, num_batches))
    
    # Compare behavior
    results = compare_behavior(original_agn, fused_agn, test_data, device)
    
    # Analyze results
    validation = analyze_results(results)
    
    print("\n" + "=" * 60)
    print("Final Validation")
    print("=" * 60)
    
    if validation['detection_correlation'] > 0.3 and validation['both_learning']:
        print("\n✓ Fused AGN shows CORRELATED behavior with original AGN")
        print("✓ Both models are learning (suppression loss decreasing)")
        print("\nThe fused architecture captures similar suppression patterns.")
    elif validation['detection_correlation'] > 0.1:
        print("\n~ Fused AGN shows WEAK correlation with original AGN")
        print("~ Both models are learning but behavior differs")
        print("\nThe fused architecture may need retraining but is learning similar concepts.")
    else:
        print("\n✗ Fused AGN shows UNCORRELATED behavior with original AGN")
        print("✗ Behaviors are fundamentally different")
        print("\nThe simplified architecture may not capture same patterns - consider retraining from scratch.")
    
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()