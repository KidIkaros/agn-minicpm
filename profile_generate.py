"""
Deep profiling script for generate_with_agn.
Breaks down time spent in each major section to identify bottlenecks.
"""

import torch
import torch.nn as nn
import time
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from glial_layer import AGNWrapper, SuppressionConfig


class MiniCPMLikeConfig:
    """Mock config that mimics MiniCPM structure."""
    def __init__(self, hidden_size=128, num_hidden_layers=3, vocab_size=1000):
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.vocab_size = vocab_size
        self.activation_function = "silu"
        self.eos_token_id = 0


class MiniCPMLikeModel(nn.Module):
    """A minimal model that mimics MiniCPM structure for AGN testing."""
    
    def __init__(self, config: MiniCPMLikeConfig):
        super().__init__()
        self.config = config
        self.hidden_dim = config.hidden_size
        self.num_layers = config.num_hidden_layers
        
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                'attention': nn.Linear(config.hidden_size, config.hidden_size),
                'gate': nn.Linear(config.hidden_size, config.hidden_size),
                'norm1': nn.LayerNorm(config.hidden_size),
                'norm2': nn.LayerNorm(config.hidden_size),
            })
            for _ in range(config.num_hidden_layers)
        ])
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.norm = nn.LayerNorm(config.hidden_size)
        
    def forward(self, input_ids: torch.Tensor, output_hidden_states: bool = False):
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


def profile_generate_with_agn(batch=1, seq=8, hidden_dim=128, num_layers=3, max_new_tokens=10, num_runs=5):
    """Profile generate_with_agn with detailed timing breakdown."""
    
    # Create model
    config = MiniCPMLikeConfig(hidden_size=hidden_dim, num_hidden_layers=num_layers, vocab_size=1000)
    base_model = MiniCPMLikeModel(config)
    
    agn = AGNWrapper(base_model, num_patterns=2, suppression_strength=0.5)
    
    # Create input
    input_ids = torch.randint(1, 1000, (batch, seq))
    
    # Warmup
    for _ in range(2):
        _ = agn.generate_with_agn(input_ids, max_new_tokens=3, suppression_config=SuppressionConfig(), temperature=0.0)
    
    print(f"\n{'='*60}")
    print(f"Deep Profiling: generate_with_agn")
    print(f"Config: batch={batch}, seq={seq}, hidden={hidden_dim}, layers={num_layers}, max_new={max_new_tokens}")
    print(f"{'='*60}")
    
    total_times = []
    hook_times = []
    base_model_times = []
    agn_times = []
    logits_times = []
    sampling_times = []
    
    for run in range(num_runs):
        timings = {}
        
        t0 = time.perf_counter()
        
        agn.eval()
        with torch.no_grad():
            input_ids_clone = input_ids.clone()
            
            # Ensure hooks are registered
            if not agn.hooks:
                agn.register_hooks()
            
            suppression_config = SuppressionConfig()
            
            # Time the generation loop
            for step in range(max_new_tokens):
                step_timings = {}
                
                # Enable generation mode
                t_hook_start = time.perf_counter()
                agn._generation_mode = True
                agn._suppression_cache = {}
                t_hook_end = time.perf_counter()
                step_timings['hook_setup'] = (t_hook_end - t_hook_start) * 1000
                
                # Get hidden states from base model
                t_model_start = time.perf_counter()
                outputs = agn.base_model(input_ids_clone, output_hidden_states=True)
                t_model_end = time.perf_counter()
                step_timings['base_model'] = (t_model_end - t_model_start) * 1000
                base_model_times.append(step_timings['base_model'])
                
                hidden_states = outputs.hidden_states
                
                # Apply AGN to selected layers
                t_agn_start = time.perf_counter()
                for i, layer_idx in enumerate(agn.inject_at_layers):
                    if layer_idx < len(hidden_states):
                        h = hidden_states[layer_idx]
                        if h.dim() == 3:
                            h_2d = h[:, -1, :]
                        else:
                            h_2d = h
                        suppressed, info = agn.agn.glial_layers[i](h_2d, None)
                        
                        # Compute scale
                        det = info['detection_strength'].mean()
                        det_penalty = torch.nn.functional.relu(det - suppression_config.detection_threshold)
                        sup_norm = info.get('suppression_signal_norm', 0.0)
                        if isinstance(sup_norm, torch.Tensor):
                            sup_norm = sup_norm.item()
                        scale = det_penalty.item() * sup_norm * suppression_config.strength * suppression_config.integration_weight
                        agn._suppression_cache[layer_idx] = suppressed * scale
                t_agn_end = time.perf_counter()
                step_timings['agn_processing'] = (t_agn_end - t_agn_start) * 1000
                agn_times.append(step_timings['agn_processing'])
                
                # Disable generation mode
                agn._generation_mode = False
                
                # Get logits for token selection
                t_logits_start = time.perf_counter()
                logits = outputs.logits[:, -1, :].clone()
                probs = torch.softmax(logits, dim=-1)
                t_logits_end = time.perf_counter()
                step_timings['logits_processing'] = (t_logits_end - t_logits_start) * 1000
                logits_times.append(step_timings['logits_processing'])
                
                # Sampling
                t_sample_start = time.perf_counter()
                next_token = torch.multinomial(probs, num_samples=1)
                input_ids_clone = torch.cat([input_ids_clone, next_token], dim=1)
                t_sample_end = time.perf_counter()
                step_timings['sampling'] = (t_sample_end - t_sample_start) * 1000
                sampling_times.append(step_timings['sampling'])
                
                timings[f'step_{step}'] = step_timings
            
            t1 = time.perf_counter()
            total_time = (t1 - t0) * 1000
            total_times.append(total_time)
        
        print(f"\nRun {run+1}: total={total_time:.2f}ms")
        for step, step_t in timings.items():
            print(f"  {step}: hook_setup={step_t['hook_setup']:.2f}ms, base_model={step_t['base_model']:.2f}ms, "
                  f"agn={step_t['agn_processing']:.2f}ms, logits={step_t['logits_processing']:.2f}ms, sampling={step_t['sampling']:.2f}ms")
    
    # Summary statistics
    print(f"\n{'='*60}")
    print("Summary Statistics (across all steps)")
    print(f"{'='*60}")
    
    def stats(vals):
        return f"mean={sum(vals)/len(vals):.2f}ms, min={min(vals):.2f}ms, max={max(vals):.2f}ms"
    
    print(f"Total generate_with_agn: {stats(total_times)}")
    print(f"Hook setup per step:     {stats(hook_times)}")
    print(f"Base model forward:      {stats(base_model_times)}")
    print(f"AGN processing:          {stats(agn_times)}")
    print(f"Logits processing:       {stats(logits_times)}")
    print(f"Sampling:                {stats(sampling_times)}")
    
    # Per-step breakdown (average across runs)
    print(f"\n{'='*60}")
    print("Per-Step Breakdown (average)")
    print(f"{'='*60}")
    
    step_averages = {k: [] for k in ['hook_setup', 'base_model', 'agn_processing', 'logits_processing', 'sampling']}
    for run_timings in [timings]:
        for step_key, step_t in run_timings.items():
            for k in step_averages:
                step_averages[k].append(step_t.get(k, 0))
    
    for k, vals in step_averages.items():
        if vals:
            print(f"{k:20s}: {sum(vals)/len(vals):.2f}ms")
    
    # Calculate percentage breakdown
    all_agn = agn_times
    all_base = base_model_times
    all_logits = logits_times
    all_sample = sampling_times
    
    total_ops = sum(all_agn) + sum(all_base) + sum(all_logits) + sum(all_sample)
    if total_ops > 0:
        print(f"\n{'='*60}")
        print("Time Distribution")
        print(f"{'='*60}")
        print(f"Base model:     {sum(all_base)/total_ops*100:.1f}%")
        print(f"AGN processing: {sum(all_agn)/total_ops*100:.1f}%")
        print(f"Logits:         {sum(all_logits)/total_ops*100:.1f}%")
        print(f"Sampling:       {sum(all_sample)/total_ops*100:.1f}%")
    
    return {
        'total': total_times,
        'base_model': base_model_times,
        'agn': agn_times,
        'logits': logits_times,
        'sampling': sampling_times
    }


def profile_with_cProfile(batch=1, seq=8, hidden_dim=128, num_layers=3, max_new_tokens=5):
    """Profile using cProfile for call-level analysis."""
    import cProfile
    import pstats
    from io import StringIO
    
    config = MiniCPMLikeConfig(hidden_size=hidden_dim, num_hidden_layers=num_layers, vocab_size=1000)
    base_model = MiniCPMLikeModel(config)
    agn = AGNWrapper(base_model, num_patterns=2, suppression_strength=0.5)
    input_ids = torch.randint(1, 1000, (batch, seq))
    
    pr = cProfile.Profile()
    pr.enable()
    
    _ = agn.generate_with_agn(input_ids, max_new_tokens=max_new_tokens, suppression_config=SuppressionConfig(), temperature=0.0)
    
    pr.disable()
    
    s = StringIO()
    ps = pstats.Stats(pr, stream=s).sort_stats('cumulative')
    ps.print_stats(30)
    print(s.getvalue())


if __name__ == "__main__":
    print("=" * 70)
    print("DEEP PROFILING: generate_with_agn")
    print("=" * 70)
    
    # Run detailed timing
    profile_generate_with_agn(batch=1, seq=8, hidden_dim=128, num_layers=3, max_new_tokens=10, num_runs=5)
    
    print("\n" + "=" * 70)
    print("cProfile Analysis (top 30 functions by cumulative time)")
    print("=" * 70)
    profile_with_cProfile(batch=1, seq=8, hidden_dim=128, num_layers=3, max_new_tokens=5)