"""
Verifies that the SamplerEpochStartCallback fix produces exact mid-epoch resume.

Tests three scenarios for a single epoch:
  1. FRESH RUN  – collect P0, save S0 (pre-randperm) and S1 (post-randperm)
  2. WRONG RESUME – restore S1 (old _save_checkpoint behaviour)
                    → iter() calls randperm(S1) → P2 ≠ P0 → wrong data
  3. CORRECT RESUME – restore S0 (new behaviour via _sampler_pre_epoch_state)
                      → iter() calls randperm(S0) → P0 again → exact continuation

No GPU / model / DataLoader required.
Run with:  conda run -n distillation python test_sampler_resume.py
"""

import sys
import torch
from trl.trainer.utils import RepeatSampler

# ── Parameters (mirror a small version of the actual training config) ─────────
DATASET_SIZE  = 50   # number of unique prompts
BATCH_SIZE    = 4    # generation_batch_size // num_generations
MINI_REPEAT   = 1    # num_generations
REPEAT_COUNT  = 2    # steps_per_generation
SEED          = 42
# Number of DataLoader "steps" consumed before the checkpoint is saved.
# Each step yields BATCH_SIZE * MINI_REPEAT indices from the sampler.
STEP_SIZE     = BATCH_SIZE * MINI_REPEAT
K_STEPS       = 3   # checkpoint after 3 steps into the epoch


def make_sampler(seed=SEED):
    return RepeatSampler(
        data_source=range(DATASET_SIZE),
        mini_repeat_count=MINI_REPEAT,
        batch_size=BATCH_SIZE,
        repeat_count=REPEAT_COUNT,
        shuffle=True,
        seed=seed,
    )


def collect_indices(sampler_iter, n_indices):
    """Drain exactly n_indices from an already-open sampler iterator."""
    return [next(sampler_iter) for _ in range(n_indices)]


# ── FRESH RUN ─────────────────────────────────────────────────────────────────
print("=" * 65)
print("FRESH RUN")
print("=" * 65)

sampler_fresh = make_sampler()

# *** on_epoch_begin fires HERE (before iter) → capture S0 ***
pre_epoch_state_S0 = sampler_fresh.generator.get_state()

it_fresh = iter(sampler_fresh)          # randperm(S0) → P0 ; generator now at S1

# Take K_STEPS worth of indices (simulates training steps before checkpoint)
indices_before_ckpt = collect_indices(it_fresh, K_STEPS * STEP_SIZE)

# *** _save_checkpoint fires HERE ***
# Old code saved this (WRONG):
post_randperm_state_S1 = sampler_fresh.generator.get_state()
# New code saves pre_epoch_state_S0 (captured above) — that's what we test.

# Collect remaining indices to get the ground-truth continuation
indices_after_ckpt_truth = list(it_fresh)

print(f"Epoch has {len(indices_before_ckpt) + len(indices_after_ckpt_truth)} total indices")
print(f"Before checkpoint ({K_STEPS} steps): {indices_before_ckpt}")
print(f"After  checkpoint (ground truth):    {indices_after_ckpt_truth}")


# ── WRONG RESUME (restores S1 = post-randperm state) ─────────────────────────
print("\n" + "=" * 65)
print("WRONG RESUME  (restores S1 — old _save_checkpoint behaviour)")
print("=" * 65)

sampler_wrong = make_sampler()
sampler_wrong.generator.set_state(post_randperm_state_S1)   # restore S1

it_wrong = iter(sampler_wrong)          # randperm(S1) → P2  ← different permutation!

# HF Trainer calls skip_first_batches: consume the first K_STEPS * STEP_SIZE indices
_ = collect_indices(it_wrong, K_STEPS * STEP_SIZE)
# What the resumed run actually sees next:
indices_wrong_resume = list(it_wrong)

print(f"Wrong resumed continuation: {indices_wrong_resume}")
wrong_matches = [a == b for a, b in zip(indices_wrong_resume, indices_after_ckpt_truth)]
wrong_correct_count = sum(wrong_matches)
print(f"Matches with ground truth:  {wrong_matches}")
print(f"  → {wrong_correct_count}/{len(wrong_matches)} correct  "
      f"(expected ≈ 0 matches — random overlap only)")


# ── CORRECT RESUME (restores S0 = pre-randperm state) ────────────────────────
print("\n" + "=" * 65)
print("CORRECT RESUME  (restores S0 — new _sampler_pre_epoch_state fix)")
print("=" * 65)

sampler_correct = make_sampler()
sampler_correct.generator.set_state(pre_epoch_state_S0)     # restore S0

# on_epoch_begin would fire and re-capture S0 (no-op here since we just set it)
it_correct = iter(sampler_correct)      # randperm(S0) → P0  ← same permutation!

# skip_first_batches: consume K_STEPS * STEP_SIZE indices
skipped = collect_indices(it_correct, K_STEPS * STEP_SIZE)
# Verify the skipped prefix also matches (sanity check)
skip_matches = [a == b for a, b in zip(skipped, indices_before_ckpt)]

# What the correctly resumed run sees next:
indices_correct_resume = list(it_correct)

print(f"Skipped prefix matches original:  {skip_matches}  ← should all be True")
print(f"Correct resumed continuation: {indices_correct_resume}")
correct_matches = [a == b for a, b in zip(indices_correct_resume, indices_after_ckpt_truth)]
correct_correct_count = sum(correct_matches)
print(f"Matches with ground truth:    {correct_matches}")
print(f"  → {correct_correct_count}/{len(correct_matches)} correct  (expected ALL matches)")


# ── SUMMARY ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("SUMMARY")
print("=" * 65)

all_skip_ok    = all(skip_matches)
all_resume_ok  = all(correct_matches) and correct_correct_count == len(indices_after_ckpt_truth)
wrong_is_wrong = wrong_correct_count < len(indices_wrong_resume)  # at least some mismatch

if all_skip_ok and all_resume_ok and wrong_is_wrong:
    print("PASS")
    print("  - Correct resume reproduces P0 exactly (all indices match ground truth)")
    print("  - Old wrong resume produces a different permutation (mismatches detected)")
    print("  - Skipped prefix also matches, confirming skip_first_batches is effective")
else:
    print("FAIL")
    if not all_skip_ok:
        print("  ✗ Skipped prefix does not match — permutation differs unexpectedly")
    if not all_resume_ok:
        print(f"  ✗ Correct resume: only {correct_correct_count}/{len(correct_matches)} indices match ground truth")
    if not wrong_is_wrong:
        print("  ✗ Wrong resume accidentally matched ground truth — test is inconclusive")
    sys.exit(1)
