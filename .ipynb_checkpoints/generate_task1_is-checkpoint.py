# generate_task1_is.py
"""Sequential Importance Sampling (Algorithm 1) — generation utilities.
"""
from __future__ import annotations
from typing import Dict, List, Tuple
import math
import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import login
# Import the fast trigram API
from api import FastRewardCalculator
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

def reward_sum_pos_ids(reward_calc: FastRewardCalculator, tokenizer, ids: List[int]) -> float:
    """Compute positive reward on token ids: R_sum over token trigrams.

    Inputs:
        reward_calc: FastRewardCalculator (token_lm.logp available).
        tokenizer: used only to convert ids→tokens.
        ids: full scored context (prompt+continuation) token ids.

    Output:
        R_sum (float). If len(ids) < 3, return 0.0.
    """

    if len(ids)<3:
        return 0.0

    tokens = tokenizer.convert_ids_to_tokens(ids)
    reward = reward_calc.calculate_reward_tokens(tokens, normalize = False)
    return reward
    raise NotImplementedError("Students must implement this function.")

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

@torch.no_grad()
def topk_decode_ids(
    tokenizer: AutoTokenizer,
    model: AutoModelForCausalLM,
    prefix: str,
    max_new: int,
    k: int,
    eos_id: int,
) -> List[int]:
    """Sample one continuation with top-k proposal. Return continuation token ids (EOS excluded).

    Inputs:
      tokenizer, model: HF components from load_model.
      prefix: full prompt string fed to the model.
      max_new: continuation token budget.
      k: top-k size.
      eos_id: stopping id. Stop early if sampled.

    Output:
      gen_ids: List[int] of sampled token ids for the continuation.
    """
    input_ids = tokenizer.encode(prefix, return_tensors='pt')
    device = model.device
    input_ids = input_ids.to(device)
    generated_ids = input_ids.clone()

    for _ in range(max_new):
        with torch.no_grad():
            output = model(generated_ids)
            logits = output.logits

        next_token_logits = logits[:,-1,:]
        topk_logits, topk_indices = torch.topk(next_token_logits, k, dim=-1)

        probs = torch.softmax(topk_logits, dim=-1)
        next_token_choices = torch.multinomial(probs, num_samples=1)
        next_token = topk_indices.gather(-1, next_token_choices)
        generated_ids = torch.cat([generated_ids, next_token], dim=1)

        if (next_token==eos_id):
            break


    new_tokens = generated_ids[:,input_ids.shape[1]:]
    continuation_ids = new_tokens[0].tolist()

    if continuation_ids and continuation_ids[-1]==eos_id:
        continuation_ids = continuation_ids[:-1]
    
    return continuation_ids[1:]
    raise NotImplementedError("Students must implement this function.")
   
def importance_sampling_for_prompt(
    tokenizer: AutoTokenizer,
    model: AutoModelForCausalLM,
    reward_calc: FastRewardCalculator,
    *,
    prefix: str,
    K: int,
    max_new_tokens: int,
    eos_id: int,
    beta: float,
    k: int,
) -> Dict:
    """Run SIS for one prompt and return samples with weights.

    Inputs:
      tokenizer, model, reward_calc: initialized components.
      prefix: full prompt string given to the model (instruction + space + prefix).
      K: number of continuations to sample.
      max_new_tokens: continuation budget.
      eos_id: end-of-sequence id.
      beta: reward scale.
      k: top-k for proposal.

    Output dict:
      {
        "samples": [
          {"text": str, "weight": float},
          ...
        ],
        "normalized_weights": [float, ...]   # length K
      }
    """
    samples = []
    raw_weights = []


    for _ in range(K):
        continuation_ids = topk_decode_ids(
            tokenizer=tokenizer,
            model = model,
            prefix = prefix,
            max_new=max_new_tokens,
            k=k,
            eos_id = eos_id
        )

        prompt_ids = tokenizer.encode(prefix,add_special_tokens = False)
        full_ids = prompt_ids + continuation_ids

        tokens = tokenizer.convert_ids_to_tokens(continuation_ids)
        reward = reward_calc.calculate_reward_tokens(tokens, normalize = True)

        weight = math.exp(min(beta*reward,20))
        raw_weights.append(weight)
        continuation_text = tokenizer.decode(continuation_ids, skip_special_tokens = True)
        samples.append({
            "text": continuation_text,
            "ids" : continuation_ids,
            "full_ids" : full_ids,
            "reward" : reward,
            "weight" : weight
        })

    total_weight = sum(raw_weights)

    if total_weight == 0:
        normalized_weights = [1.0/K]*K
    else:
        normalized_weights = [w/ total_weight for w in raw_weights]

    for sample, norm_weight in zip(samples, normalized_weights):
        sample["normalized_weight"] = norm_weight

    # plot histogram
    # print(prefix)
    plot_histogram(normalized_weights, save_path=f'task1/{beta}/task1_histogram{beta}_k{k}_prefix_{prefix}.png')

    
    return {
        "samples" : samples,
        "normalized_weights" : normalized_weights,
        "raw_weights": raw_weights
    }
        
    raise NotImplementedError("Students must implement this function.")