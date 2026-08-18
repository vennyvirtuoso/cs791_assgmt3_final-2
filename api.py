#!/usr/bin/env python3
import pickle
import math
from typing import Dict, List
import os
import json

class FastRewardCalculator:
    def __init__(self, cache_file: str, epsilon: float = 1e-9):
        """
        cache_file: pickle with at least
          - 'trigram_probs': Dict[str, float], key = "tok1,tok2,tok3", value = P(t3|t1,t2)
        Additionally loads from same directory:
          - bigram_counts.json: Dict[str, int], key = "tok1,tok2", value = count
          - unigram_counts.json: Dict[str, int], key = "tok1", value = count
        """
        
        with open(cache_file, "rb") as f:
            cache = pickle.load(f)
        self._tri_probs: Dict[str, float] = cache["trigram_probs"]
        self._eps: float = float(epsilon)

        cache_dir = os.path.dirname(cache_file)
        bigram_counts_path = os.path.join(cache_dir, "bigram_counts.json")
        unigram_counts_path = os.path.join(cache_dir, "unigram_counts.json")
        #  load bigram count
        if os.path.exists(bigram_counts_path):
            with open(bigram_counts_path, 'r') as f:
                self._bigram_counts: Dict[str, int] = json.load(f)
        else:
            self._bigram_counts = {}
            print(f"Warning: {bigram_counts_path} not found.")

            
        #  load unigram count
        if os.path.exists(unigram_counts_path):
            with open(unigram_counts_path, 'r') as f:
                self._unigram_counts: Dict[str, int] = json.load(f)
        else:
            print(f"Warning: {unigram_counts_path} not found.")


        self._bi_probs: Dict[str, float] = self._compute_bigram_probs()

        
        

        # Expose a token LM object with .logp expected by SMC/TSMC code.
        # Keep naming stable: reward_calc.token_lm.logp(...)
        self.token_lm = _TokenLM(self._tri_probs, self._eps)

        self._expected_trigram_rewards: Dict[str, float] = {}
        self._expected_bigram_rewards: Dict[str, float] = {}
        self._precompute_expected_rewards()

        

    def _compute_bigram_probs(self) -> Dict[str, float]:
        """
        Compute bigram probabilities from counts.
        P(tok2 | tok1) = count(tok1, tok2) / count(tok1)
        
        Returns:
            Dict mapping "tok1,tok2" → P(tok2|tok1)
        """
        bigram_probs = {}
        
        for bigram_key, bigram_count in self._bigram_counts.items():
            parts = bigram_key.split(',')
            if len(parts) != 2:
                continue
            
            tok1, tok2 = parts
            unigram_count = self._unigram_counts.get(tok1, 0)
            
            if unigram_count > 0:
                prob = bigram_count / unigram_count
                bigram_probs[bigram_key] = prob
            else:
                bigram_probs[bigram_key] = self._eps
        
        return bigram_probs



    def _precompute_expected_rewards(self):
        """
        Precompute expected future rewards for twist functions.
        
        For trigrams: E[r(t1, t2, t3)] where t3 ~ p_tri(·|t1, t2)
        For bigrams: E[r(t1, t2)] where t2 ~ p_bi(·|t1)
        """
        # trigram expected reward
        trigram_by_prefix : Dict[str, List[tuple]] = {}

        for trigram_key, prob in self._tri_probs.items():
            parts = trigram_key.split(',')
            if len(parts) != 3:
                continue

            tok1, tok2, tok3 = parts
            prefix = f"{tok1},{tok2}"

            if prefix not in trigram_by_prefix:
                trigram_by_prefix[prefix]=[]

            trigram_by_prefix[prefix].append((tok3,prob))

        # compute E[r(tok1, tok2, tok3)]
        for prefix, continuations in trigram_by_prefix.items():
            total_prob = sum(prob for _, prob in continuations)

            if total_prob == 0:
                self._expected_trigram_rewards[prefix] = 0.0
                continue
                
            expected_reward = 0.0
            for tok3, prob in continuations:
                p_normalized = prob/total_prob
                if p_normalized>0:
                    reward = -math.log(p_normalized)
                    expected_reward += p_normalized*reward
            self._expected_trigram_rewards[prefix] = expected_reward


            # bigram expected reward
            bigram_by_prefix: Dict[str, List[tuple]] = {}
        for bigram_key, prob in self._bi_probs.items():
            parts = bigram_key.split(',')
            if len(parts) != 2:
                continue
            
            tok1, tok2 = parts
            
            if tok1 not in bigram_by_prefix:
                bigram_by_prefix[tok1] = []
            
            bigram_by_prefix[tok1].append((tok2, prob))
        
        # compute E[r(tok1, tok2)]
        for prefix, continuations in bigram_by_prefix.items():
            total_prob = sum(prob for _, prob in continuations)
            
            if total_prob == 0:
                self._expected_bigram_rewards[prefix] = 0.0
                continue
            expected_reward = 0.0
            
            for tok2, prob in continuations:
                p_normalized = prob / total_prob
                if p_normalized > 0:
                    reward = -math.log(p_normalized)
                    expected_reward += p_normalized * reward
            
            self._expected_bigram_rewards[prefix] = expected_reward



    def get_expected_trigram_reward(self, tok1: str, tok2: str) -> float:
        """
        Args:
            tok1: First token of context (x_{t-1})
            tok2: Second token of context (x_t)
            
        Returns:
            Expected reward for next token given (tok1, tok2) context
        """
        key = f"{tok1},{tok2}"
        return self._expected_trigram_rewards.get(key, 0.0)

    def get_expected_bigram_reward(self, tok1: str) -> float:
        """
        Args:
            tok1: Context token (x_t)
            
        Returns:
            Expected reward for next token given tok1 context
        """
        return self._expected_bigram_rewards.get(tok1, 0.0)

        

    def calculate_reward_tokens(self, tokens: List[str], normalize: bool = True) -> float:
        """
        Args:
            tokens (List[str]):
                List of token strings

            normalize (bool, optional):
                Whether to compute the average reward per trigram (True)
                or the unnormalized total reward (False).

        Returns:
            float:
                Returns 0.0 if fewer than 3 tokens are provided.
        """
        if len(tokens)<3:
            return 0.0

        total_reward=0.0
        count=0

        for i in range(2,len(tokens)):
            t1, t2, t3 = tokens[i-2], tokens[i-1], tokens[i]
            log_prob = self.token_lm.logp(t1, t2, t3)
            reward = -log_prob
            total_reward+=reward
            count+=1

        if count==0:
            return 0.0

        if normalize:
            return total_reward/len(tokens)
        else:
            return total_reward
        raise NotImplementedError("Students must implement this function.")


class _TokenLM:
    """Minimal token-trigram LM with logp only. Internal use."""
    def __init__(self, tri_probs: Dict[str, float], eps: float):
        self._tri = tri_probs
        self._eps = eps

    @staticmethod
    def _key(t1: str, t2: str, t3: str) -> str:
        return f"{t1},{t2},{t3}"

    def logp(self, t1: str, t2: str, t3: str) -> float:
        """Return log P(t3 | t1, t2) with epsilon floor."""
        p = self._tri.get(self._key(t1, t2, t3), 0.0)
        if p <= 0.0:
            p = self._eps
        return math.log(p)
