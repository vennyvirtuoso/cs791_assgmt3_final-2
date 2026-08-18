# generate_task2_smc.py
"""Task 2 — Sequential Monte Carlo (SMC) helpers.
"""
from __future__ import annotations
import os
import math
import torch
from typing import Dict, List, Tuple, Any
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import login
import numpy as np
from plot_histogram import plot_histogram
from api import FastRewardCalculator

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

@torch.no_grad()
def smc_for_prompt(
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
    """
    Inputs:
      tokenizer, model: HF components from load_model.
      reward_calc: FastRewardCalculator.
      prefix: full prompt string fed to the model (instruction + space + prefix).
      N: number of particles.
      max_new_tokens: continuation budget.
      eos_id: stopping id.
      beta: reward scale.
      k: top-k for proposal.

    Outputs:
      {
        "samples": [ {"text": str, "weight": float}, ... ],   
        "normalized_weights": [float, ...]
      }
    """
    prompt_ids = tokenizer.encode(prefix, return_tensors='pt')
    prompt_len = prompt_ids.shape[1] + 1
    device = model.device

    particles = [prompt_ids.clone().to(device) for _ in range(N)]


    
    
    for t in range(1, max_new_tokens + 1):
        new_particles = []
        incremental_weights = []
        for particle_idx in range(N):
            current_seq = particles[particle_idx]
            if current_seq[0, -1].item() == eos_id:
                new_particles.append(current_seq)
                incremental_weights.append(1.0)
                continue
                
            # model next token logits
            with torch.no_grad():
                outputs = model(current_seq)
                logits = outputs.logits[:,-1,:]

            topk_logits, topk_indices = torch.topk(logits,k,dim=-1)
            probs = torch.softmax(topk_logits, dim=-1)

            sampled_idx = torch.multinomial(probs, num_samples=1)
            next_token_id = topk_indices.gather(-1, sampled_idx)

            extended_seq = torch.cat([current_seq, next_token_id],dim=1)
            new_particles.append(extended_seq)

            current_ids = extended_seq[0].cpu().tolist()
            previous_ids = current_seq[0].cpu().tolist()

            R_t = cal_intermediate_target_dist(reward_calc, tokenizer, current_ids[prompt_len:])
            R_t_minus_1 = cal_intermediate_target_dist(reward_calc, tokenizer, previous_ids[prompt_len:])
            # The P_llama terms cancel out 
            delta_R_t = R_t - R_t_minus_1

            log_w_t = beta*delta_R_t
            w_t = math.exp(min(log_w_t,20))
            if math.isnan(w_t) or math.isinf(w_t):
                w_t = 1.0

            incremental_weights.append(w_t)

        particles = new_particles

        # resampling

        if t<max_new_tokens:
            total_weight = sum(incremental_weights)

            if(total_weight) > 0:
                normalized_weights = [w/total_weight for w in incremental_weights]
            else:
                normalized_weights = [1.0/N]*N
            #categorical resampling
            indices = np.random.choice(N,size=N,replace=True,p=normalized_weights)
            particles = [particles[idx].clone() for idx in indices]
            
            
    final_weights = []
    for particle_idx in range(N):
        current_ids = particles[particle_idx][0].cpu().tolist()
        R_final = cal_intermediate_target_dist(reward_calc, tokenizer, current_ids[prompt_len:])
        w_final = math.exp(min(beta * R_final,20))
        final_weights.append(w_final)

    total_final = sum(final_weights)
    if total_final > 0:
        normalized_weights = [w / total_final for w in final_weights]
    else:
        normalized_weights = [1.0 / N] * N

    # output
    samples = []
    for particle_idx in range(N):
        full_ids = particles[particle_idx][0].cpu().tolist()
        continuation_ids = full_ids[prompt_len:]
        continuation_text = tokenizer.decode(continuation_ids, skip_special_tokens=True)
        
        samples.append({
            "text": continuation_text,
            "weight": normalized_weights[particle_idx]
        })
    # plot histogram
    # print(prefix)
    plot_histogram(normalized_weights, save_path=f'task2/{beta}/task2_histogram{beta}_k{k}_prefix_{prefix}.png')
    return {
        "samples": samples,
        "normalized_weights": normalized_weights,
        "raw_weights" : final_weights
    }
            
            
        
    raise NotImplementedError("Students must implement this function.")
