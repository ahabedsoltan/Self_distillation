from distil_trainer import DistilTrainer
from distil_config import DistilConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from datasets import Dataset, load_dataset, load_from_disk, concatenate_datasets
from string import Template
import argparse
import torch.distributed as dist
import os
from datetime import datetime

def parse_args():
    parser = argparse.ArgumentParser(description="Distil Trainer")
    parser.add_argument("--learning_rate", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--num_train_epochs", type=int, default=2, help="Number of training epochs")
    parser.add_argument("--num_prompts_per_batch", type=int, default=32, help="Number of prompts per batch")
    parser.add_argument("--ref_model_mixup_alpha", type=float, default=0.01, help="Reference model mixup alpha")
    parser.add_argument("--output_dir", type=str, help="Output directory", default="/scratch/bbjr/abedsol1/distill/self_distill_ckpnts_new")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-1.5B-Instruct", help="Model name")
    parser.add_argument("--seed", type=int, default=42, help="Seed")
    parser.add_argument("--dataset", type=str, default="tooluse", choices=["tooluse", "deepmath", "math"], help="Dataset to use")
    parser.add_argument("--solution_field", type=str, default="completion", help="Which solution field to use for deepmath (e.g. completion)")
    parser.add_argument("--alpha", type=float, default=1.0, help="KL divergence direction: 0=Forward KL, 1=Reverse KL, 0-1=Generalized JSD")
    parser.add_argument("--kl_top_ratio", type=float, default=1.0, help="Fraction of token positions (by KL magnitude) to include in loss. Default 1.0 uses all.")
    parser.add_argument("--student_model_path", type=str, default=None,
                        help="Path to a pretrained/fine-tuned student model checkpoint. If not set, uses --model_name.")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, nargs='?', const=True,
                        help="Resume from checkpoint. Pass 'True' or 'latest' to auto-resume from latest checkpoint, or specify a checkpoint path")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="If set, truncate the training dataset to the first N samples (after shuffling). Useful for quick debugging runs. Default None uses the full dataset.")
    parser.add_argument("--wandb_project", type=str, default="self-distillation",
                        help="Wandb project name.")
    parser.add_argument("--dataset_path", type=str, default=None,
                        help="Path to the dataset file (e.g. a .jsonl). Used as part of output_dir and wandb run name.")
    return parser.parse_args()

def load_tooluse_dataset(seed=42) -> Dataset:
    """Load and prepare tooluse dataset with formatted prompts."""
    train_path = 'data/tooluse_data/train_data.json'
    test_path = 'data/tooluse_data/eval_data.json'
    train_dataset = Dataset.from_json(train_path)
    test_dataset = Dataset.from_json(test_path)

    def format_example(example):

        teacher_prompt = Template(
            """
            $orig_content

            This is an example for a response to the question:
            $output_text

            Now answer with a response of your own, including the thinking process.
            """
        )

        return {
            "prompt": [{"role": "user", "content": example['prompt']}],
            "teacher_prompt": [{"role": "user", "content": teacher_prompt.substitute(orig_content=example['prompt'], output_text='\n'.join(example['golden_response']))}],
        }
    
    train_dataset = train_dataset.map(format_example, remove_columns=train_dataset.column_names)
    train_dataset = train_dataset.shuffle(seed=seed)
    return train_dataset, None


def load_deepmath_dataset(seed=42, solution_field="completion", data_path="/scratch/bbjr/abedsol1/distill/deepmath_qwen32b_completions_part1.jsonl") -> Dataset:
    """Load and prepare deepmath dataset with formatted prompts."""

    cache_path = data_path + f".processed_{solution_field}_seed{seed}.cache"
    if os.path.isdir(cache_path):
        print(f"Loading cached dataset from {cache_path}")
        return Dataset.load_from_disk(cache_path), None

    # Load the JSONL dataset
    dataset = Dataset.from_json(data_path)

    system_msg = {"role": "system", "content": "You are a careful mathematician. Solve this question step by step and put the final answer in \\boxed{}."}

    def format_example(example):
        solution_text = example.get(solution_field, "")

        teacher_prompt = Template(
        """$question

        This is an example of how to solve this problem step-by-step with detailed reasoning:
        $solution

        Now answer with a response of your own, including the thinking process."""
        )

        return {
            "prompt": [system_msg, {"role": "user", "content": example['question']}],
            "teacher_prompt": [system_msg, {"role": "user", "content": teacher_prompt.substitute(question=example['question'], solution=solution_text)}],
        }

    # Map the formatting function and shuffle
    dataset = dataset.map(format_example, remove_columns=dataset.column_names)
    dataset = dataset.shuffle(seed=seed)

    print(f"Saving processed dataset to {cache_path}")
    dataset.save_to_disk(cache_path)

    return dataset, None


def load_math_dataset(seed=42) -> Dataset:
    """Load and prepare MATH dataset with formatted prompts."""

    subsets = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
               "number_theory", "prealgebra", "precalculus"]

    datasets_list = []
    for subset in subsets:
        subset_data = load_dataset("EleutherAI/hendrycks_math", subset, split="train")
        datasets_list.append(subset_data)

    dataset = concatenate_datasets(datasets_list)

    system_msg = {"role": "system", "content": "You are a careful mathematician. Solve the given problem and give the final answer inside a \\boxed{}."}

    def format_example(example):
        problem = example['problem']
        solution = example['solution']

        teacher_prompt = Template(
        """$question

        This is an example of how to solve this problem step-by-step with detailed reasoning:
        $solution

        Now answer with a response of your own, including the thinking process:"""
        )

        return {
            "prompt": [system_msg, {"role": "user", "content": problem}],
            "teacher_prompt": [system_msg, {"role": "user", "content": teacher_prompt.substitute(question=problem, solution=solution)}],
        }

    # Map the formatting function and shuffle
    dataset = dataset.map(format_example, remove_columns=dataset.column_names)
    dataset = dataset.shuffle(seed=seed)

    return dataset, None


if __name__ == "__main__":
    cache_base = "/scratch/bbjr/abedsol1/distill"

    # Model weights / compilation caches → local NVMe SSD (/tmp) for fast loading
    MODEL_CACHE = f"/tmp/{os.environ['USER']}/hf_models"
    os.environ["HF_HUB_CACHE"] = MODEL_CACHE
    os.environ["TRANSFORMERS_CACHE"] = MODEL_CACHE
    os.environ["TRITON_CACHE_DIR"] = f"/tmp/{os.environ['USER']}/triton_cache"
    os.makedirs(MODEL_CACHE, exist_ok=True)
    os.makedirs(os.environ["TRITON_CACHE_DIR"], exist_ok=True)

    # Persistent / large caches → HDD scratch (survives job restarts)
    os.environ["HF_HOME"] = os.path.join(cache_base, "huggingface")
    os.environ["HUGGINGFACE_HUB_CACHE"] = MODEL_CACHE  # override HF_HOME's default hub subdir
    os.environ["WANDB_DIR"] = os.path.join(cache_base, "wandb")
    os.environ["WANDB_CACHE_DIR"] = os.path.join(cache_base, "wandb")
    os.environ["VLLM_CACHE"] = os.path.join(cache_base, "vllm")
    os.environ["XDG_CACHE_HOME"] = cache_base  # For flashinfer, tvm-ffi, and other tools

    args = parse_args()

    os.environ["WANDB_PROJECT"] = args.wandb_project

    model_short_name = args.model_name.split('/')[-1]
    lr_str = f"lr{args.learning_rate:.0e}"
    dataset_tag = (
        os.path.splitext(os.path.basename(args.dataset_path))[0]
        if args.dataset_path else args.dataset
    )
    if args.student_model_path:
        _sp = args.student_model_path.rstrip('/').split('/')
        student_tag = "_".join(_sp[-5:])
    else:
        student_tag = "base"
    args.output_dir = (
        f"{args.output_dir}/{model_short_name}/{dataset_tag}/{student_tag}"
        f"/{lr_str}_alpha{args.alpha}_kltopratio{args.kl_top_ratio}"
    )

    student_path = args.student_model_path if args.student_model_path else args.model_name
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Loading student model...")
    model = AutoModelForCausalLM.from_pretrained(
        student_path,
        torch_dtype=torch.bfloat16,
    )
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Loading teacher model...")
    teacher_model = AutoModelForCausalLM.from_pretrained(
        student_path,
        torch_dtype=torch.bfloat16,
    )
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(student_path)

    # Load the appropriate dataset based on command-line argument
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Loading dataset...")
    if args.dataset == "tooluse":
        dataset, _ = load_tooluse_dataset(args.seed)
    elif args.dataset == "deepmath":
        kwargs = {"seed": args.seed, "solution_field": args.solution_field}
        if args.dataset_path:
            kwargs["data_path"] = args.dataset_path
        dataset, _ = load_deepmath_dataset(**kwargs)
    elif args.dataset == "math":
        dataset, _ = load_math_dataset(args.seed)
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Dataset loaded.")

    # Optionally truncate to the first N samples (post-shuffle, so subset is random but reproducible)
    if args.max_samples is not None:
        n = min(args.max_samples, len(dataset))
        dataset = dataset.select(range(n))

    # Print dataset statistics and sample examples
    print(f"\n{'='*80}")
    print(f"Dataset loaded: {args.dataset}")
    print(f"Total examples: {len(dataset)}" + (f" (truncated to {args.max_samples})" if args.max_samples is not None else ""))
    print(f"{'='*80}\n")

    # Print 3 random examples
    import random
    sample_indices = random.sample(range(len(dataset)), min(3, len(dataset)))
    for i, idx in enumerate(sample_indices, 1):
        example = dataset[idx]
        print(f"\n{'='*80}")
        print(f"EXAMPLE {i} (Index: {idx}):")
        print(f"{'='*80}")
        print(f"\nPROMPT:")
        for msg in example['prompt']:
            print(f"[{msg['role']}]: {msg['content']}")
        print(f"\n{'-'*80}")
        print(f"TEACHER PROMPT (FULL):")
        for msg in example['teacher_prompt']:
            print(f"[{msg['role']}]: {msg['content']}")
        print(f"{'='*80}\n")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{model_short_name}_{dataset_tag}_{lr_str}_alpha{args.alpha}_kltop{args.kl_top_ratio}_{timestamp}"

    config = DistilConfig(
        run_name=run_name,
        seed=args.seed,
        use_vllm = True,
        vllm_mode="colocate",
        vllm_tensor_parallel_size=1,
        vllm_gpu_memory_utilization=0.8,
        vllm_enable_sleep_mode=True,
        learning_rate = args.learning_rate,
        warmup_ratio = 0.1,
        lr_scheduler_type = "cosine",
        logging_steps = 1,
        bf16 = True,
        fp16 = False,
        per_device_train_batch_size = 4,
        gradient_accumulation_steps = args.num_prompts_per_batch,
        num_generations = 1,  # Generate 1 completion per prompt for distillation
        max_prompt_length = 2048,
        max_teacher_prompt_length = 18000,
        max_completion_length = 5000,
        num_train_epochs = args.num_train_epochs,
        save_strategy="epoch",
        save_total_limit = 2000,
        max_grad_norm = 1,
        report_to = "wandb",
        output_dir = args.output_dir,
        log_completions = False, # True for debugging
        sync_ref_model = False,
        vllm_importance_sampling_correction = True,
        num_loss_tokens_to_skip = 3,
        alpha = args.alpha,
        kl_top_ratio = args.kl_top_ratio,
    )
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Starting DistilTrainer init (vLLM load is the slow part)...")
    trainer = DistilTrainer(
        model=model,
        ref_model=teacher_model,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
        resume_from_checkpoint=args.resume_from_checkpoint,
    )
    print(f"[{datetime.now().strftime('%H:%M:%S')}] DistilTrainer init complete.")

    # Log all params to wandb
    import wandb
    if wandb.run is not None:
        wandb.config.update({
            "model_name": args.model_name,
            "student_model_path": args.student_model_path,
            "dataset": args.dataset,
            "solution_field": args.solution_field,
            "learning_rate": args.learning_rate,
            "num_train_epochs": args.num_train_epochs,
            "num_prompts_per_batch": args.num_prompts_per_batch,
            "ref_model_mixup_alpha": args.ref_model_mixup_alpha,
            "seed": args.seed,
            "alpha": config.alpha,
            "beta": config.beta,
            "sync_ref_model": config.sync_ref_model,
            "max_prompt_length": config.max_prompt_length,
            "max_completion_length": config.max_completion_length,
            "num_loss_tokens_to_skip": config.num_loss_tokens_to_skip,
            "warmup_ratio": config.warmup_ratio,
            "lr_scheduler_type": config.lr_scheduler_type,
            "max_grad_norm": config.max_grad_norm,
            "num_generations": config.num_generations,
            "temperature": config.temperature,
            "vllm_importance_sampling_correction": config.vllm_importance_sampling_correction,
            "kl_top_ratio": config.kl_top_ratio,
            "max_samples": args.max_samples,
            "dataset_size": len(dataset),
            "dataset_columns": dataset.column_names,
        }, allow_val_change=True)

        # Log a sample of the dataset as a wandb Table
        sample_size = min(20, len(dataset))
        table = wandb.Table(columns=["index", "prompt", "teacher_prompt"])
        for idx in range(sample_size):
            ex = dataset[idx]
            prompt_str = "\n".join(f"[{m['role']}]: {m['content']}" for m in ex["prompt"])
            teacher_str = "\n".join(f"[{m['role']}]: {m['content']}" for m in ex["teacher_prompt"])
            table.add_data(idx, prompt_str, teacher_str)
        wandb.log({"dataset_sample": table})

    # Pass resume_from_checkpoint to train() method
    # If it's True or "latest", let Trainer auto-detect the latest checkpoint
    # If it's a path string, use that specific checkpoint
    if args.resume_from_checkpoint:
        trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    else:
        trainer.train()
