# generate_task3_tsmc_fixed.py
"""Twisted Sequential Monte Carlo (TSMC) implementation with Task 4 Bonus strategies."""
from __future__ import annotations
import os
import math
import torch
from typing import Dict, List, Tuple, Any, Optional
from transformers import AutoTokenizer, AutoModelForCausalLM
import numpy as np
from api import FastRewardCalculator
from huggingface_hub import login
from plot_histogram import plot_histogram

def load_counts_and_reward(counts_dir: str, epsilon: float = 1e-9) -> FastRewardCalculator:
    """Initialize trigram-based reward calculator for Sequential Importance Sampling.
    
    Args:
        counts_dir: Directory path containing ngrams data with trigram_probs.pkl cache
        epsilon: Smoothing parameter - minimum probability for unseen trigrams (prevents log(0))
        
    Returns:
        FastRewardCalculator: Configured calculator for computing R(x) rewards
    """
    cache_file = os.path.join(counts_dir, "trigram_probs.pkl")
    return FastRewardCalculator(cache_file, epsilon=epsilon)

def load_model(model_name: str, hf_token: str, device: str) -> Tuple[AutoTokenizer, AutoModelForCausalLM, int]:
    """Load and configure Hugging Face model components for Sequential Importance Sampling.
    
    Args:
        model_name: Hugging Face model repository ID (e.g., "meta-llama/Meta-Llama-3-8B-Instruct")
        hf_token: Authentication token for accessing gated models
        device: Target device for model placement ("cuda:0", "cpu", etc.)
        
    Returns:
        Tuple containing:
            - tokenizer: Configured AutoTokenizer with proper padding token
            - model: AutoModelForCausalLM in evaluation mode on target device
            - eos_id: End-of-sequence token ID for generation termination
    """
    # taken from hugginface model page
    model_id = model_name
    login(token=hf_token)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map = "auto",
    )
    terminators = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|eot_id|>")
    ]
    return tokenizer, model, terminators
    raise NotImplementedError("Students must implement this function.")

def cal_intermediate_target_dist(reward_calc: FastRewardCalculator, tokenizer, full_ids: List[int]) -> float:
    """
    Args:
        reward_calc: FastRewardCalculator (token_lm.logp available).
        tokenizer: for ids→tokens conversion.
        full_ids: current full context ids (prompt + generated so far).

    Returns:
        float: Cumulative reward R(x_1:t) ≥ 0.
               Returns 0.0 if fewer than 3 tokens (no trigrams yet).
    """
    if len(full_ids) < 3:
        return 0.0

    tokens = tokenizer.convert_ids_to_tokens(full_ids)
    cumulative_reward = reward_calc.calculate_reward_tokens(tokens, normalize=False)
    return cumulative_reward
    
    raise NotImplementedError("Students must implement this function.")

def cal_twist_function(reward_calc: FastRewardCalculator, tokenizer, seq_ids: List[int]) -> float:
    """
    Inputs:
        reward_calc: FastRewardCalculator with token_lm access.
        tokenizer: to convert ids→tokens.
        seq_ids: current full context ids (prompt + generated).

    Returns:
        Expected positive delta (float) ≥ 0. For t < 2, you may return 0.0.
        
    Note:
        you are allowed to define additional helper functions if needed in FastRewardCalculator class for calculation of expectation.
    """
    
    if len(seq_ids) < 1:
        return 1.0
    
    # Convert to tokens
    tokens = tokenizer.convert_ids_to_tokens(seq_ids)
    t = len(tokens)
    
    if t >= 2:
        # trigram lookahead: E[r(x_t-1, x_t, x_t+1)]
        last_two_tokens = tokens[-2:]
        expected_reward = reward_calc.get_expected_trigram_reward(
            last_two_tokens[0], 
            last_two_tokens[1]
        )
        return expected_reward
    
    elif t == 1:
        # bigram lookahead: E[r(x_t, x_t+1)]
        last_token = tokens[-1]
        expected_reward = reward_calc.get_expected_bigram_reward(last_token)
        return expected_reward
        
    raise NotImplementedError("Students must implement this function.")

# TASK 4 adaptive beta scheduling
def adaptive_beta(t: int, T_max: int, beta_init: float = 1.0, beta_max: float = 5.0, 
                  strategy: str = 'peaked') -> float:
    """
    Compute adaptive β based on position in sequence.
    
    Strategies:
    - 'linear': Gradual increase from beta_init to beta_max
    - 'sigmoid': Smooth S-curve transition
    - 'peaked': Increase then decrease (best for coherence)
    """
    if T_max <= 0:
        return beta_init
    
    #  prevent overflow errors
    t = max(0, min(t, T_max))
    
    if strategy == 'linear':
        # simple linear interpolation from start to end
        return beta_init + (beta_max - beta_init) * (t / T_max)
    
    elif strategy == 'sigmoid':
        x = (t - T_max/2) / (T_max/4)
        sigmoid_val = 1.0 / (1.0 + np.exp(-x))
        return beta_init + (beta_max - beta_init) * sigmoid_val
    
    elif strategy == 'peaked':
        peak_position = 0.6
        
        if t < T_max * peak_position:
            # ramp up phase: linearly increase to peak
            progress = t / (T_max * peak_position)
            return beta_init + (beta_max - beta_init) * progress
        else:
            progress = (t - T_max * peak_position) / (T_max * (1 - peak_position))
            return beta_max - (beta_max - beta_init) * progress * 0.5
    return beta_init



# TASK 4 hierarchical reward function

def calculate_hierarchical_reward(
    tokens: List[str],
    reward_calc: FastRewardCalculator,
    normalize: bool = False,
    weights: Optional[Dict[str, float]] = None
) -> float:
    """
    Multi-component reward combining:
    1. Trigram rarity (baseline)
    2. Lexical diversity (unique token ratio)
    3. Token complexity (average token length)
    """
    if len(tokens) < 3:
        return 0.0
    
    if weights is None:
        weights = {
            'trigram': 0.7,
            'diversity': 0.2,
            'complexity': 0.1
        }
    
    total_reward = 0.0
    T = len(tokens)
    
    # component 1: trigram rarity
    trigram_reward = reward_calc.calculate_reward_tokens(tokens, normalize=False)
    total_reward += weights['trigram'] * trigram_reward
    
    # component 2: lexical diversity
    unique_tokens = len(set(tokens))
    diversity_score = unique_tokens / T
    total_reward += weights['diversity'] * diversity_score * T * 2.0
    
    # component 3: complexity
    avg_length = np.mean([len(tok) for tok in tokens])
    complexity_score = min(avg_length / 5.0, 2.0)
    total_reward += weights['complexity'] * complexity_score * T
    
    if normalize:
        return total_reward / T
    
    return total_reward

def cal_intermediate_target_dist_hierarchical(
    reward_calc: FastRewardCalculator,
    tokenizer,
    full_ids: List[int],
    weights: Optional[Dict[str, float]] = None
) -> float:
    """hierarchical reward version of intermediate target."""
    if len(full_ids) < 3:
        return 0.0
    tokens = tokenizer.convert_ids_to_tokens(full_ids)
    return calculate_hierarchical_reward(tokens, reward_calc, normalize=False, weights=weights)

# TASK 4 dynamic particle count
def compute_ess(weights: List[float]) -> float:
    """compute Effective Sample Size."""
    if not weights or sum(weights) == 0:
        return 0.0
    w_norm = np.array(weights) / sum(weights)
    return 1.0 / np.sum(w_norm ** 2)

def adaptive_particle_count(
    current_count: int,
    ess_ratio: float,
    min_count: int = 4,
    max_count: int = 16,
    threshold_low: float = 0.3,
    threshold_high: float = 0.7
) -> int:
    """adjust particle count based on ESS ratio."""
    if ess_ratio < threshold_low:
        new_count = min(int(current_count * 1.5), max_count)
    elif ess_ratio > threshold_high:
        new_count = max(int(current_count * 0.8), min_count)
    else:
        new_count = current_count
    return new_count

# baseline (Task 3)
@torch.no_grad()
def tsmc_for_prompt(
    tokenizer: Any,
    model: Any,
    reward_calc: Any,
    *,
    prefix: str,
    N: int,
    max_new_tokens: int,
    eos_id: int,
    beta: float,
    k: int,
) -> Dict:
    """Run TSMC for a single prompt.

    Inputs:
      tokenizer, model: HF components from load_model.
      reward_calc: FastRewardCalculator.
      prefix: full prompt string fed to the model (instruction + space + prefix).
      N: number of particles.
      max_new_tokens: continuation budget.
      eos_id: stopping id.
      beta: reward scale.
      k: top-k for base proposal.

    Output dict (minimal for eval):
      {
        "samples": [ {"text": str, "weight": float}, ... ],   # length N
        "normalized_weights": [float, ...]                    # softmax over final log_w
      }
    """

    prompt_ids = tokenizer.encode(prefix, return_tensors='pt')
    prompt_len = prompt_ids.shape[1]+1
    device = model.device

    particles = [prompt_ids.clone().to(device) for _ in range(N)]
    log_p_llama_cumulative = [0.0] * N  # Initialize to 0 (log(1) = 0)
    
    # main loop

    for t in range(1, max_new_tokens+1):
        new_particles = []
        incremental_weights = []
        new_log_p_llama = []
        for particle_idx in range(N):
            current_seq = particles[particle_idx]

            if current_seq[0,-1].item() == eos_id:
                new_particles.append(current_seq)
                new_log_p_llama.append(log_p_llama_cumulative[particle_idx])
                incremental_weights.append(1.0)
                continue

            outputs = model(current_seq)
            logits = outputs.logits[:,-1,:]

            topk_logits, topk_indices = torch.topk(logits,k, dim=-1)
            probs = torch.softmax(topk_logits, dim = -1)

            sampled_idx = torch.multinomial(probs, num_samples=1)
            next_token_id = topk_indices.gather(-1,sampled_idx)
            sampled_prob = probs.gather(-1, sampled_idx).item()

            extended_seq = torch.cat([current_seq, next_token_id], dim=1)
            new_particles.append(extended_seq)
            updated_log_p_llama = log_p_llama_cumulative[particle_idx] + math.log(sampled_prob + 1e-10)
            new_log_p_llama.append(updated_log_p_llama)

            current_ids = extended_seq[0].cpu().tolist()
            previous_ids = current_seq[0].cpu().tolist()
            if t < max_new_tokens:
                # get expected future rewards
                E_future_t = cal_twist_function(reward_calc, tokenizer, current_ids[prompt_len:])
                E_future_t_minus_1 = cal_twist_function(reward_calc, tokenizer, previous_ids[prompt_len:])
            
                # φ_t = exp(β × E_future_t)
                # φ_{t-1} = exp(β × E_future_{t-1})
                log_phi_t = beta * E_future_t
                log_phi_t_minus_1 = beta * E_future_t_minus_1
                log_p_llama_current = math.log(sampled_prob + 1e-10)
                
                log_w_t = log_phi_t - log_phi_t_minus_1 - log_p_llama_current
                w_t = math.exp(min(log_w_t,20))
                
            else:

                # Calculate cumulative reward for π_t
                R_t = cal_intermediate_target_dist(reward_calc, tokenizer, current_ids)
                
                # Get previous twist
                E_future_t_minus_1 = cal_twist_function(reward_calc, tokenizer, previous_ids[prompt_len:])

                
                log_p_llama_prev = log_p_llama_cumulative[particle_idx]
                log_w_t = log_p_llama_prev + beta * (R_t - E_future_t_minus_1)
                w_t = math.exp(min(log_w_t,20))
                
            
            # Handle numerical issues
            if math.isnan(w_t) or math.isinf(w_t):
                w_t = 1.0
            
            incremental_weights.append(w_t)
        
        particles = new_particles
        
        # Only resample if NOT at the final step
        if t < max_new_tokens:
            # check if all particles finished
            all_finished = all(p[0, -1].item() == eos_id for p in particles)
            if all_finished:
                break
            
            # Normalize weights to form a probability distribution
            total_weight = sum(incremental_weights)
            
            if total_weight > 0:
                normalized_weights = [w / total_weight for w in incremental_weights]
            else:
                normalized_weights = [1.0 / N] * N
            
            indices = np.random.choice(N, size=N, replace=True, p=normalized_weights)
            particles = [particles[idx].clone() for idx in indices]
        
        if all(p[0, -1].item() == eos_id for p in particles):
            break

    # main loop end
    final_weights = []
    
    for particle_idx in range(N):
        current_ids = particles[particle_idx][0].cpu().tolist()
        
        R_final = cal_intermediate_target_dist(reward_calc, tokenizer, current_ids[prompt_len:])
        w_final = math.exp(min(beta * R_final,20)) 
        
        final_weights.append(w_final)
    
    # normalize final weights
    total_final_weight = sum(final_weights)
    
    if total_final_weight > 0:
        normalized_weights = [w / total_final_weight for w in final_weights]
    else:
        normalized_weights = [1.0 / N] * N
    

    samples = []
    
    for particle_idx in range(N):
        # extract continuation (excluding prompt)
        full_ids = particles[particle_idx][0].cpu().tolist()
        continuation_ids = full_ids[prompt_len:]
        
        # Decode to text
        continuation_text = tokenizer.decode(continuation_ids, skip_special_tokens=True)

        samples.append({
            "text": continuation_text,
            "weight": normalized_weights[particle_idx]
        })
        
    # plot histogram
    # print(prefix)
    plot_histogram(normalized_weights, save_path=f'task3/{beta}/task3_histogram{beta}_k{k}_prefix_{prefix}.png')
    return {
        "samples": samples,
        "normalized_weights": normalized_weights,
        "raw_weights" : final_weights
    }
            
            
    raise NotImplementedError("Students must implement this function.")

    
# Task 4 - all strategies combined)


@torch.no_grad()
def advanced_tsmc_for_prompt(
    tokenizer: Any,
    model: Any,
    reward_calc: Any,
    *,
    prefix: str,
    N: int,
    max_new_tokens: int,
    eos_id: int,
    beta_init: float = 1.0,
    beta_max: float = 5.0,
    k: int = 10,
    use_adaptive_beta: bool = True,
    use_hierarchical_reward: bool = True,
    use_dynamic_particles: bool = True,
    beta_strategy: str = 'peaked',
    reward_weights: Optional[Dict[str, float]] = None,
) -> Dict:
    """
    Advanced TSMC combining Task 4 bonus strategies:
    1. Adaptive beta scheduling
    2. Hierarchical reward function
    3. Dynamic particle count
    """
    device = model.device
    
    prompt_ids = tokenizer.encode(prefix, return_tensors='pt')
    prompt_len = prompt_ids.shape[1] + 1
    
    particles = [prompt_ids.clone().to(device) for _ in range(N)]
    log_p_llama_cumulative = [0.0] * N
    
    B_min = max(4, N // 2)
    B_max = min(32, N * 2)
    
    for t in range(1, max_new_tokens + 1):
        if use_adaptive_beta:
            beta_t = adaptive_beta(t, max_new_tokens, beta_init, beta_max, beta_strategy)
        else:
            beta_t = beta_max
        
        new_particles = []
        new_log_p_llama = []
        incremental_weights = []
        
        for particle_idx in range(len(particles)):
            current_seq = particles[particle_idx]
            
            if current_seq[0, -1].item() == eos_id:
                new_particles.append(current_seq)
                new_log_p_llama.append(log_p_llama_cumulative[particle_idx])
                incremental_weights.append(1.0)
                continue
            
            outputs = model(current_seq)
            logits = outputs.logits[:, -1, :]
            
            topk_logits, topk_indices = torch.topk(logits, k, dim=-1)
            probs = torch.softmax(topk_logits, dim=-1)
            
            sampled_idx = torch.multinomial(probs, num_samples=1)
            next_token_id = topk_indices.gather(-1, sampled_idx)
            sampled_prob = probs.gather(-1, sampled_idx).item()
            
            extended_seq = torch.cat([current_seq, next_token_id], dim=1)
            new_particles.append(extended_seq)
            
            updated_log_p_llama = log_p_llama_cumulative[particle_idx] + math.log(sampled_prob + 1e-10)
            new_log_p_llama.append(updated_log_p_llama)
            
            current_ids = extended_seq[0].cpu().tolist()
            previous_ids = current_seq[0].cpu().tolist()
            
            if t < max_new_tokens:
                E_future_t = cal_twist_function(reward_calc, tokenizer, current_ids[prompt_len:])
                E_future_t_minus_1 = cal_twist_function(reward_calc, tokenizer, previous_ids[prompt_len:])
                
                log_phi_t = beta_t * E_future_t
                log_phi_t_minus_1 = beta_t * E_future_t_minus_1
                log_p_llama_current = math.log(sampled_prob + 1e-10)
                
                log_w_t = log_phi_t - log_phi_t_minus_1 - log_p_llama_current
                w_t = math.exp(min(log_w_t, 20.0))
            else:
                if use_hierarchical_reward:
                    R_t = cal_intermediate_target_dist_hierarchical(
                        reward_calc, tokenizer, current_ids[prompt_len:], reward_weights
                    )
                else:
                    R_t = cal_intermediate_target_dist(reward_calc, tokenizer, current_ids[prompt_len:])
                
                E_future_t_minus_1 = cal_twist_function(reward_calc, tokenizer, previous_ids[prompt_len:])
                
                log_p_llama_prev = log_p_llama_cumulative[particle_idx]
                log_w_t = log_p_llama_prev + beta_t * (R_t - E_future_t_minus_1)
                w_t = math.exp(min(log_w_t, 50.0))
            
            if math.isnan(w_t) or math.isinf(w_t):
                w_t = 1.0
            
            incremental_weights.append(w_t)
        
        particles = new_particles
        log_p_llama_cumulative = new_log_p_llama
        
        if t < max_new_tokens:
            all_finished = all(p[0, -1].item() == eos_id for p in particles)
            if all_finished:
                break
            
            total_weight = sum(incremental_weights)
            if total_weight > 0:
                normalized_weights = [w / total_weight for w in incremental_weights]
            else:
                normalized_weights = [1.0 / len(particles)] * len(particles)
            
            if use_dynamic_particles:
                ESS = compute_ess(incremental_weights)
                ESS_ratio = ESS / len(particles)
                B_new = adaptive_particle_count(len(particles), ESS_ratio, B_min, B_max)
            else:
                B_new = len(particles)
            
            indices = np.random.choice(len(particles), size=B_new, replace=True, p=normalized_weights)
            particles = [particles[idx].clone() for idx in indices]
            log_p_llama_cumulative = [log_p_llama_cumulative[idx] for idx in indices]
        
        if all(p[0, -1].item() == eos_id for p in particles):
            break
    
    final_weights = []
    for particle_idx in range(len(particles)):
        current_ids = particles[particle_idx][0].cpu().tolist()
        
        if use_hierarchical_reward:
            R_final = cal_intermediate_target_dist_hierarchical(
                reward_calc, tokenizer, current_ids[prompt_len:], reward_weights
            )
        else:
            R_final = cal_intermediate_target_dist(reward_calc, tokenizer, current_ids[prompt_len:])
        
        beta_final = adaptive_beta(max_new_tokens, max_new_tokens, beta_init, beta_max, beta_strategy) if use_adaptive_beta else beta_max
        
        log_p_llama_final = log_p_llama_cumulative[particle_idx]
        log_w_final = log_p_llama_final + beta_final * R_final
        w_final = math.exp(min(log_w_final, 50.0))
        final_weights.append(w_final)
    
    total_final_weight = sum(final_weights)
    if total_final_weight > 0:
        normalized_weights = [w / total_final_weight for w in final_weights]
    else:
        normalized_weights = [1.0 / len(particles)] * len(particles)
    
    samples = []
    for particle_idx in range(len(particles)):
        full_ids = particles[particle_idx][0].cpu().tolist()
        continuation_ids = full_ids[prompt_len:]
        continuation_text = tokenizer.decode(continuation_ids, skip_special_tokens=True)
        
        samples.append({
            "text": continuation_text,
            "weight": normalized_weights[particle_idx]
        })
    

    # create method-specific directory path
    strategy_parts = []
    if use_adaptive_beta:
        strategy_parts.append(f"AdaBeta-{beta_strategy}")
    if use_hierarchical_reward:
        strategy_parts.append("HierRwd")
    if use_dynamic_particles:
        strategy_parts.append("DynPart")
    
    if strategy_parts:
        method_dir = "+".join(strategy_parts)
    else:
        method_dir = "Baseline"
    
    plot_histogram(
        normalized_weights, 
        save_path=f'task4/{method_dir}/beta{beta_init}-{beta_max}_k{k}_prefix_{prefix[:20]}.png'
    )
    
    return {
        "samples": samples,
        "normalized_weights": normalized_weights,
        "raw_weights": final_weights
    }