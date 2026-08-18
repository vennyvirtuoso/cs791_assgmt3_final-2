# task4.py configured using gpt5
"""Task 4: Bonus - Advanced Sampling Methods CLI

Uses fixed model: meta-llama/Meta-Llama-3-8B-Instruct

"""
import argparse
from utils import set_seed, load_jsonl, save_jsonl, ensure_dir
from generate_task3_experimental import (
    load_model, 
    load_counts_and_reward, 
    advanced_tsmc_for_prompt
)

def parse_args():
    """Parse command line arguments for Task 4 (Bonus)."""
    p = argparse.ArgumentParser(
        description="Task 4 (Bonus): Advanced Sampling with Multiple Strategies",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    # model configuration
    p.add_argument("--hf-token", type=str, required=True,
                   help="HuggingFace API token")
    p.add_argument("--device", type=str, default="cuda:0",
                   help="Device to use (cuda:0, cpu, etc.)")
    
    # reward configuration
    p.add_argument("--counts-dir", type=str, required=True,
                   help="Directory containing trigram_probs.pkl")
    p.add_argument("--epsilon", type=float, default=1e-9,
                   help="Smoothing parameter for reward calculation")
    
    # beta scheduling
    p.add_argument("--beta-init", type=float, default=1.0, 
                   help="Initial beta value")
    p.add_argument("--beta-max", type=float, default=5.0,
                   help="Maximum beta value")
    p.add_argument("--beta-strategy", type=str, default="peaked",
                   choices=['linear', 'sigmoid', 'peaked'],
                   help="Beta scheduling strategy")
    
    # strategy toggles (default all enabled)
    p.add_argument("--use-adaptive-beta", action="store_true", default=False,
                   help="Enable adaptive beta scheduling")
    p.add_argument("--use-hierarchical-reward", action="store_true", default=False,
                   help="Enable hierarchical reward function")
    p.add_argument("--use-dynamic-particles", action="store_true", default=False,
                   help="Enable dynamic particle count")
    p.add_argument("--enable-all", action="store_true", default=False,
                   help="Enable all strategies (overrides individual flags)")
    
    # hierarchical reward weights
    p.add_argument("--reward-trigram-weight", type=float, default=0.7,
                   help="Weight for trigram rarity component")
    p.add_argument("--reward-diversity-weight", type=float, default=0.2,
                   help="Weight for lexical diversity component")
    p.add_argument("--reward-complexity-weight", type=float, default=0.1,
                   help="Weight for token complexity component")
    
    # sampling parameters
    p.add_argument("--k", type=int, default=10,
                   help="Top-k parameter for sampling")
    
    # execution configuration
    p.add_argument("--test-file", type=str, default="data/test_prompts.jsonl",
                   help="Path to test prompts file")
    p.add_argument("--A", type=int, required=True,
                   help="Number of prompts to process")
    p.add_argument("--B", type=int, required=True,
                   help="Initial number of particles per prompt")
    p.add_argument("--seed", type=int, default=123,
                   help="Random seed for reproducibility")
    
    # output
    p.add_argument("--out", type=str, default="data/outputs_task4_bonus.jsonl",
                   help="Output file path")
    p.add_argument("--method-name", type=str, default="AdvancedTSMC",
                   help="Method name for output")
    
    return p.parse_args()

def _method_tag(args, N: int) -> str:
    """Generate method identification string."""
    components = []
    
    # check if all strategies are enabled
    if args.enable_all or (args.use_adaptive_beta and args.use_hierarchical_reward and args.use_dynamic_particles):
        return f"{args.method_name}[ALL; N={N}; β={args.beta_init}-{args.beta_max}]"
    
    if args.use_adaptive_beta:
        components.append(f"AdaBeta-{args.beta_strategy}")
    if args.use_hierarchical_reward:
        components.append("HierRwd")
    if args.use_dynamic_particles:
        components.append("DynPart")
    
    if not components:
        method_name = "BaselineTSMC"
        components_str = "Baseline"
    else:
        method_name = args.method_name
        components_str = "+".join(components)
    
    return f"{method_name}[{components_str}; N={N}; β={args.beta_init}-{args.beta_max}]"

def main():
    args = parse_args()
    
    # If --enable-all is set, override individual flags
    if args.enable_all:
        args.use_adaptive_beta = True
        args.use_hierarchical_reward = True
        args.use_dynamic_particles = True
    
    set_seed(args.seed)
    ensure_dir("data")
    
    # Load data and model
    rows = load_jsonl(args.test_file)[: args.A]
    model_name = "meta-llama/Meta-Llama-3-8B-Instruct"
    tok, model, eos_id = load_model(model_name, args.hf_token, args.device)
    reward_calc = load_counts_and_reward(args.counts_dir, epsilon=args.epsilon)
    
    print(f"\n{'='*60}")
    print(f"TASK 4 BONUS: Advanced TSMC Sampling")
    print(f"{'='*60}")
    print(f"Loaded {len(rows)} prompts from {args.test_file}")
    print(f"\nStrategy Configuration:")
    print(f"  ✓ Adaptive Beta:         {args.use_adaptive_beta} ({args.beta_strategy})" if args.use_adaptive_beta else f"  ✗ Adaptive Beta:         {args.use_adaptive_beta}")
    print(f"  ✓ Hierarchical Reward:   {args.use_hierarchical_reward}" if args.use_hierarchical_reward else f"  ✗ Hierarchical Reward:   {args.use_hierarchical_reward}")
    print(f"  ✓ Dynamic Particles:     {args.use_dynamic_particles}" if args.use_dynamic_particles else f"  ✗ Dynamic Particles:     {args.use_dynamic_particles}")
    print(f"\nParameters:")
    print(f"  Beta range:              {args.beta_init} → {args.beta_max}")
    print(f"  Initial particles:       {args.B}")
    print(f"  Top-k:                   {args.k}")
    
    if args.use_hierarchical_reward:
        print(f"\nHierarchical Reward Weights:")
        print(f"  Trigram rarity:          {args.reward_trigram_weight}")
        print(f"  Lexical diversity:       {args.reward_diversity_weight}")
        print(f"  Token complexity:        {args.reward_complexity_weight}")
    
    print(f"{'='*60}\n")
    
    # Prepare reward weights
    reward_weights = {
        'trigram': args.reward_trigram_weight,
        'diversity': args.reward_diversity_weight,
        'complexity': args.reward_complexity_weight
    }
    
    out_rows = []
    for idx, row in enumerate(rows, 1):
        prompt_id = row["prompt_id"]
        prefix = row["prefix"]
        instruction = row.get("instruction", "Continue the text.")
        full_prompt = f"{instruction} {prefix}"
        max_new = int(row.get("max_output_tokens", 50))
        
        print(f"[{idx}/{len(rows)}] Processing prompt {prompt_id}...", end=" ")
        
        result = advanced_tsmc_for_prompt(
            tok,
            model,
            reward_calc,
            prefix=full_prompt,
            N=args.B,
            max_new_tokens=max_new,
            eos_id=eos_id,
            beta_init=args.beta_init,
            beta_max=args.beta_max,
            k=args.k,
            use_adaptive_beta=args.use_adaptive_beta,
            use_hierarchical_reward=args.use_hierarchical_reward,
            use_dynamic_particles=args.use_dynamic_particles,
            beta_strategy=args.beta_strategy,
            reward_weights=reward_weights,
        )
        
        print(f"✓ Generated {len(result['samples'])} samples")
        
        out_rows.append({
            "prompt_id": prompt_id,
            "prefix": prefix,
            "continuations": [
                {
                    "method": _method_tag(args, args.B),
                    "samples": result["samples"],
                    "normalized_weights": result["normalized_weights"],
                }
            ]
        })
    
    save_jsonl(args.out, out_rows)
    
    print(f"\n{'='*60}")
    print(f"✓ Task 4 Bonus Complete!")
    print(f"  Processed: {len(out_rows)} prompts × {args.B} particles")
    print(f"  Output: {args.out}")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    main()