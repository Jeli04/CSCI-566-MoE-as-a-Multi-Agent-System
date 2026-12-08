import collections
import functools
import json
import os
import time
from dataclasses import dataclass
from typing import NamedTuple

from . import debugbench, prompts
from .execute import parallel_map
from .run_files import (
    GENERATIONS_FILE,
    REVIEWS_FILE,
    ROUTING_FILE,
    TESTS_FILE,
    append_record,
    drop_partial_last_line,
    key_of,
    read_jsonl,
)

EMO_ID = "allenai/Emo_1b14b_1T"
TINY_RANDOM_MODEL = "tiny-random"
TINY_RANDOM_CONFIG = {
    "hidden_size": 64,
    "intermediate_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "output_router_logits": False,
}
EMO_MOE_BLOCK = "EmoSparseMoeBlock"
MOE_BLOCKS = (EMO_MOE_BLOCK, "OlmoeSparseMoeBlock")
DEFAULT_CONTEXT_TOKENS = 4096
CPU_MEMORY_FOR_OFFLOADED_WEIGHTS = "200GiB"

QUESTION_CHAR_LIMITS_TRIED = (None, 3000, 1500, 600)
CONTEXT_TOKENS_KEPT_FREE = 8
MIN_NEW_TOKENS_FOR_A_FIX = 64
MIN_NEW_TOKENS_FOR_A_WRITTEN_SECTION = 32
FIX_TOKENS_PER_BUGGY_CODE_TOKEN = 1.3
FIX_TOKENS_ON_TOP_OF_BUGGY_CODE = 128
END_OF_FIXED_CODE = ["```"]
END_OF_WRITTEN_SECTION = ["\n###", "```", "\n\n\n"]
# Planner -> Programmer -> Tester order: review (model or dataset), fix, then tests for the fix.
TESTER_AFTER_FIX_MODES = ("reviewer_fixer_tester", "oracle_review_fixer_tester")


class Completion(NamedTuple):
    text: str
    finish: str
    new_tokens: int


@dataclass
class Request:
    task: dict
    record: dict
    prompt: str
    prompt_tokens: int
    max_new_tokens: int
    seed: int
    used_demo: bool


TOO_LONG = Completion("", "too_long", 0)
OUT_OF_MEMORY = Completion("", "oom", 0)


def needs_remote_code(model_id):
    if model_id == TINY_RANDOM_MODEL or not os.path.isdir(model_id):
        return True
    config_path = os.path.join(model_id, "config.json")
    if not os.path.exists(config_path):
        return True
    with open(config_path) as config_file:
        return json.load(config_file).get("model_type") != "olmoe"


class HFBackend:
    def __init__(
        self,
        model_id=EMO_ID,
        dtype="bfloat16",
        device_map="auto",
        max_gpu_mem=None,
        attn="sdpa",
        revision=None,
        router_weights=None,
        adapters=None,
        pools=None,
        routing="free",
        fast_moe=True,
    ):
        import torch
        from transformers import AutoTokenizer

        self.torch = torch
        self.name = model_id
        tokenizer_id = EMO_ID if model_id == TINY_RANDOM_MODEL else model_id
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_id,
            trust_remote_code=needs_remote_code(tokenizer_id),
            revision=revision,
        )
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if model_id == TINY_RANDOM_MODEL:
            self.model = self.tiny_random_model(attn, revision)
        else:
            self.model = self.pretrained_model(
                model_id, dtype, device_map, max_gpu_mem, attn, revision
            )
        self.model.config.output_router_logits = False
        self.model.eval()
        self.load_finetuned(router_weights, adapters, pools, routing, fast_moe)
        self.context_tokens = int(
            getattr(
                self.model.config, "max_position_embeddings", DEFAULT_CONTEXT_TOKENS
            )
        )
        self.device = self.model.get_input_embeddings().weight.device

    def tiny_random_model(self, attn, revision):
        from transformers import AutoConfig, AutoModelForCausalLM

        config = AutoConfig.from_pretrained(
            EMO_ID, trust_remote_code=True, revision=revision
        )
        config.update(TINY_RANDOM_CONFIG)
        self.torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(
            config, trust_remote_code=True, attn_implementation=attn
        )
        return model.to("cuda" if self.torch.cuda.is_available() else "cpu")

    def pretrained_model(
        self, model_id, dtype, device_map, max_gpu_mem, attn, revision
    ):
        from transformers import AutoModelForCausalLM

        load_options = {
            "trust_remote_code": needs_remote_code(model_id),
            "dtype": getattr(self.torch, dtype),
            "revision": revision,
            "attn_implementation": attn,
            "output_router_logits": False,
        }
        if device_map:
            load_options["device_map"] = device_map
            if max_gpu_mem:
                load_options["max_memory"] = {
                    gpu_index: max_gpu_mem
                    for gpu_index in range(self.torch.cuda.device_count())
                }
                load_options["max_memory"]["cpu"] = CPU_MEMORY_FOR_OFFLOADED_WEIGHTS
        return AutoModelForCausalLM.from_pretrained(model_id, **load_options)

    def load_finetuned(self, router_weights, adapters, pools, routing, fast_moe):
        """role_train.py checkpoints (see finetuned.py). Without them the released model runs unchanged."""
        from . import finetuned

        self.pool_routing = None
        if fast_moe and finetuned.use_fast_moe(self.model):
            print("[gen] EMO MoE blocks use fast_moe_forward (selected experts only)", flush=True)
        if router_weights:
            finetuned.load_routers(self.model, router_weights)
            print(f"[gen] loaded router weights {router_weights}", flush=True)
        if adapters:
            wrapped = finetuned.load_lora(self.model, adapters)
            print(f"[gen] loaded {wrapped} LoRA projections from {adapters}", flush=True)
        if routing == "pools":
            if not pools:
                raise ValueError("--routing pools needs --pools path/to/pools.json")
            with open(pools) as pools_file:
                self.pool_routing = finetuned.PoolRouting(self.model, json.load(pools_file))
            print(f"[gen] routing locked to role pools from {pools}", flush=True)

    def set_role(self, role):
        if self.pool_routing is not None:
            self.pool_routing.set_role(role)

    def count_tokens(self, text):
        return len(self.tokenizer(text, add_special_tokens=False).input_ids)

    def padded_batch(self, prompt_texts):
        return self.tokenizer(
            prompt_texts,
            return_tensors="pt",
            padding=True,
            return_token_type_ids=False,
        )

    def on_device(self, padded_batch):
        return {name: tensor.to(self.device) for name, tensor in padded_batch.items()}

    def generate(
        self,
        prompt_texts,
        max_new_tokens,
        stop_strings,
        temperature=0.0,
        top_p=1.0,
        seed=0,
        max_new_tokens_of_each=None,
    ):
        encoded = self.on_device(self.padded_batch(prompt_texts))
        self.torch.manual_seed(seed)
        if temperature and temperature > 0:
            sampling = {"do_sample": True, "temperature": temperature, "top_p": top_p}
        else:
            sampling = {
                "do_sample": False,
                "temperature": None,
                "top_p": None,
                "top_k": None,
            }
        with self.torch.inference_mode():
            output_ids = self.model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                stop_strings=stop_strings,
                tokenizer=self.tokenizer,
                use_cache=True,
                **sampling,
            )
        prompt_length = encoded["input_ids"].shape[1]
        new_ids_of_each = output_ids[:, prompt_length:].tolist()
        if max_new_tokens_of_each is None:
            max_new_tokens_of_each = [max_new_tokens] * len(new_ids_of_each)
        return [
            self.completion_of_new_ids(new_ids, token_limit, stop_strings)
            for new_ids, token_limit in zip(new_ids_of_each, max_new_tokens_of_each)
        ]

    def completion_of_new_ids(self, new_ids, token_limit, stop_strings):
        eos_token_id = self.tokenizer.eos_token_id
        new_ids = [
            token_id for token_id in new_ids if token_id != self.tokenizer.pad_token_id
        ]
        if eos_token_id in new_ids:
            new_ids = new_ids[: new_ids.index(eos_token_id) + 1]
        new_ids = new_ids[:token_limit]
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        stopped = eos_token_id in new_ids or any(
            stop_string in text for stop_string in stop_strings
        )
        return Completion(text, "stop" if stopped else "length", len(new_ids))

    def moe_blocks(self):
        blocks = [
            module
            for module in self.model.modules()
            if module.__class__.__name__ in MOE_BLOCKS
        ]
        if not blocks:
            raise RuntimeError(f"no MoE blocks found on {self.name}")
        return blocks

    def experts_selected_by(self, block, hidden_states):
        torch = self.torch
        logits = block.gate(hidden_states.reshape(-1, hidden_states.shape[-1]))
        always_active_experts = getattr(block, "always_active_experts", None) or []
        shared_experts = getattr(block, "num_shared_experts", 0) or 0
        if always_active_experts:
            weights = torch.softmax(logits.float(), dim=-1)
            _, experts = block._get_top_k_with_always_active(weights)
            return experts
        if shared_experts > 0 and block.__class__.__name__ == EMO_MOE_BLOCK:
            standard_weights = torch.softmax(
                logits[:, :-shared_experts].float(), dim=-1
            )
            shared_weights = torch.softmax(logits[:, -shared_experts:].float(), dim=-1)
            _, standard_selected = torch.topk(
                standard_weights, block.top_k - shared_experts, dim=-1
            )
            _, shared_selected = torch.topk(shared_weights, shared_experts, dim=-1)
            shared_selected = shared_selected + (block.num_experts - shared_experts)
            return torch.cat([standard_selected, shared_selected], dim=-1)
        weights = torch.softmax(logits.float(), dim=-1)
        _, experts = torch.topk(weights, block.top_k, dim=-1)
        return experts

    def experts_selected_in_each_layer(self, encoded):
        selected_by_layer = {}

        def record_selection_of(layer):
            def record(block, block_inputs):
                hidden_states = block_inputs[0]
                experts = self.experts_selected_by(block, hidden_states)
                selected_by_layer[layer] = experts.view(
                    hidden_states.shape[0], hidden_states.shape[1], experts.shape[-1]
                ).detach()

            return record

        hooks = [
            block.register_forward_pre_hook(record_selection_of(layer))
            for layer, block in enumerate(self.moe_blocks())
        ]
        try:
            with self.torch.inference_mode():
                self.model(**encoded, use_cache=False)
        finally:
            for hook in hooks:
                hook.remove()
        return [selected_by_layer[layer] for layer in sorted(selected_by_layer)]

    def prompt_routing(self, prompt_texts, batch_size=4):
        if not prompt_texts:
            return []
        expert_counts_of_each_prompt = []
        for batch_start in range(0, len(prompt_texts), batch_size):
            batch = prompt_texts[batch_start : batch_start + batch_size]
            padded_batch = self.padded_batch(batch)
            is_prompt_token = padded_batch["attention_mask"].bool()
            selected_in_each_layer = self.experts_selected_in_each_layer(
                self.on_device(padded_batch)
            )
            for row in range(len(batch)):
                expert_counts_of_each_prompt.append(
                    [
                        expert_counts(selected[row], is_prompt_token[row])
                        for selected in selected_in_each_layer
                    ]
                )
        return expert_counts_of_each_prompt


def expert_counts(selected_of_prompt, is_prompt_token):
    selected_on_prompt_tokens = selected_of_prompt[
        is_prompt_token.to(selected_of_prompt.device)
    ]
    return dict(collections.Counter(selected_on_prompt_tokens.reshape(-1).tolist()))


class OracleBackend:
    def __init__(self, kind):
        self.kind = kind
        self.name = "baseline:" + kind


def generate_in_batches(
    backend, requests, batch_size, stop_strings, temperature, top_p, save, label
):
    requests = sorted(requests, key=lambda request: -len(request.prompt))
    finished = 0
    current_batch_size = batch_size
    while finished < len(requests):
        batch = requests[finished : finished + current_batch_size]
        started_at = time.time()
        out_of_memory = False
        try:
            completions = backend.generate(
                [request.prompt for request in batch],
                max(request.max_new_tokens for request in batch),
                stop_strings,
                temperature,
                top_p,
                seed=batch[0].seed,
                max_new_tokens_of_each=[request.max_new_tokens for request in batch],
            )
        except Exception as error:
            if "out of memory" not in str(error).lower():
                raise
            out_of_memory = True
        if out_of_memory:
            backend.torch.cuda.empty_cache()
            if current_batch_size > 1:
                current_batch_size = max(1, current_batch_size // 2)
                print(f"[gen] CUDA OOM; batch size -> {current_batch_size}", flush=True)
                continue
            print(
                "[gen] CUDA OOM at batch size 1; recording item as failed", flush=True
            )
            save(batch[0], OUT_OF_MEMORY)
            finished += 1
            continue
        seconds = time.time() - started_at
        for request, completion in zip(batch, completions):
            save(request, completion)
        finished += len(batch)
        new_tokens = sum(completion.new_tokens for completion in completions)
        print(
            f"[gen] {label} {finished}/{len(requests)}  batch={len(batch)}  "
            f"{seconds:.1f}s  {new_tokens / max(seconds, 1e-6):.1f} tok/s",
            flush=True,
        )
        if current_batch_size < batch_size and finished % (4 * current_batch_size) == 0:
            current_batch_size = min(batch_size, current_batch_size * 2)


class GenerationRun:
    def __init__(self, tasks, run_dir, backend, demo, settings):
        self.tasks = tasks
        self.run_dir = run_dir
        self.backend = backend
        self.demo = demo
        self.settings = settings
        self.mode = settings.mode
        self.dataset = tasks[0].get("dataset", "?") if tasks else "?"
        self.todo = []
        self.reviews = {}
        self.tests_written = {}
        self.failure_reports = {}
        self.demo_failure_report = None

    def path_of(self, file_name):
        return os.path.join(self.run_dir, file_name)

    def run(self):
        os.makedirs(self.run_dir, exist_ok=True)
        for file_name in (GENERATIONS_FILE, REVIEWS_FILE, TESTS_FILE):
            drop_partial_last_line(self.path_of(file_name))
        done = {key_of(record) for record in read_jsonl(self.path_of(GENERATIONS_FILE))}
        self.todo = [
            (task, sample)
            for task in self.tasks
            for sample in range(self.settings.num_samples)
            if (task["task_id"], sample) not in done
        ]
        print(
            f"[gen] {self.dataset} | {self.backend.name} | mode={self.mode} | "
            f"{len(self.todo)} to do, {len(done)} already done",
            flush=True,
        )
        if isinstance(self.backend, OracleBackend):
            if self.todo:
                self.write_baseline_fixes()
            return
        if self.todo:
            self.run_first_role()
            self.write_fixes()
        if self.mode in TESTER_AFTER_FIX_MODES:
            self.write_tests_after_fixes()

    def write_baseline_fixes(self):
        code_field = (
            "reference_code" if self.backend.kind == "reference" else "buggy_code"
        )
        with open(self.path_of(GENERATIONS_FILE), "a") as generations_file:
            for task, sample in self.todo:
                append_record(
                    generations_file,
                    {
                        "task_id": task["task_id"],
                        "sample": sample,
                        "mode": self.mode,
                        "review": None,
                        "tests": None,
                        "code": task[code_field] or "",
                        "finish": "stop",
                        "completion": None,
                    },
                )

    def run_first_role(self):
        if self.mode in ("reviewer_fixer", "reviewer_fixer_tester"):
            self.reviews = self.written_reviews()
        elif self.mode == "tester_fixer":
            self.tests_written = self.written_tests()
        elif self.mode == "oracle_tests_fixer":
            self.failure_reports = self.failure_reports_of_buggy_code()
            if self.demo:
                self.demo_failure_report = debugbench.failure_report(self.demo)

    def hints_for_fixer(self, task, sample):
        demo_explanation = self.demo["bug_explanation"] if self.demo else None
        if self.mode in ("reviewer_fixer", "reviewer_fixer_tester"):
            return {
                "review": self.reviews[task["task_id"], sample]["review"],
                "demo_review": demo_explanation,
            }
        if self.mode in ("oracle_review_fixer", "oracle_review_fixer_tester"):
            return {
                "review": task.get("bug_explanation") or "",
                "demo_review": demo_explanation,
            }
        if self.mode == "tester_fixer":
            return {
                "tests": self.tests_written[task["task_id"], sample]["text"],
                "demo_tests": prompts.demo_written_test(self.demo),
            }
        if self.mode == "oracle_tests_fixer":
            return {
                "test_result": self.failure_reports[task["task_id"]],
                "demo_test_result": self.demo_failure_report,
            }
        return {}

    def fitted_request(
        self, task, sample, prompt_with, wanted_new_tokens, min_new_tokens
    ):
        def request(prompt, prompt_tokens, max_new_tokens, used_demo):
            return Request(
                task=task,
                record={"task_id": task["task_id"], "sample": sample},
                prompt=prompt,
                prompt_tokens=prompt_tokens,
                max_new_tokens=max_new_tokens,
                seed=self.settings.seed + sample,
                used_demo=used_demo,
            )

        for use_demo in (True, False):
            for max_question_chars in QUESTION_CHAR_LIMITS_TRIED:
                prompt = prompt_with(
                    self.demo if use_demo else None, max_question_chars
                )
                prompt_tokens = self.backend.count_tokens(prompt)
                room = (
                    self.backend.context_tokens
                    - prompt_tokens
                    - CONTEXT_TOKENS_KEPT_FREE
                )
                if room >= wanted_new_tokens:
                    return request(prompt, prompt_tokens, wanted_new_tokens, use_demo)
        if room >= min_new_tokens:
            return request(prompt, prompt_tokens, room, use_demo)
        return request(None, prompt_tokens, 0, False)

    def run_role_pass(self, role, requests, stop_strings, save):
        if not requests:
            return
        print(f"[gen] {self.dataset} {role} pass: {len(requests)} prompts", flush=True)
        if hasattr(self.backend, "set_role"):
            self.backend.set_role(role)
        if self.settings.log_routing:
            print(f"[route] {self.dataset} {role} prompts: {len(requests)}", flush=True)
            self.log_routing_of(role, requests)
        generate_in_batches(
            self.backend,
            requests,
            self.settings.batch_size,
            stop_strings,
            self.settings.temperature,
            self.settings.top_p,
            save,
            label=f"{self.dataset} {role}",
        )

    def log_routing_of(self, role, requests):
        expert_counts_of_each_prompt = self.backend.prompt_routing(
            [request.prompt for request in requests],
            batch_size=self.settings.batch_size,
        )
        with open(self.path_of(ROUTING_FILE), "a") as routing_file:
            for request, layers in zip(requests, expert_counts_of_each_prompt):
                append_record(
                    routing_file,
                    {
                        "task_id": request.record["task_id"],
                        "sample": request.record["sample"],
                        "role": role,
                        "prompt_tokens": request.prompt_tokens,
                        "layers": layers,
                    },
                )

    def written_reviews(self):
        reviews = {
            key_of(record): record for record in read_jsonl(self.path_of(REVIEWS_FILE))
        }
        with open(self.path_of(REVIEWS_FILE), "a") as reviews_file:

            def save_review(request, completion):
                record = dict(
                    request.record,
                    review=prompts.extract_review(completion.text),
                    raw=completion.text,
                    finish=completion.finish,
                    prompt_tokens=request.prompt_tokens,
                )
                reviews[key_of(record)] = record
                append_record(reviews_file, record)

            self.run_writer(
                "reviewer",
                lambda task, sample: functools.partial(prompts.reviewer_prompt, task),
                self.settings.review_tokens,
                already_written=reviews,
                save=save_review,
            )
        return reviews

    def written_tests(self, role_prompt=None, todo=None):
        written_tests = {
            key_of(record): record for record in read_jsonl(self.path_of(TESTS_FILE))
        }
        with open(self.path_of(TESTS_FILE), "a") as tests_file:

            def save_tests(request, completion):
                written_text = (
                    ""
                    if completion.finish == "too_long"
                    else prompts.extract_tests(completion.text)
                )
                tests, counts = debugbench.parse_written_tests(
                    request.task, written_text, truncated=completion.finish == "length"
                )
                record = dict(
                    request.record,
                    tests=tests,
                    text="\n\n".join(
                        debugbench.render_test(request.task["harness"], test)
                        for test in tests
                    ),
                    counts=counts,
                    raw=completion.text,
                    finish=completion.finish,
                    prompt_tokens=request.prompt_tokens,
                )
                written_tests[key_of(record)] = record
                append_record(tests_file, record)

            self.run_writer(
                "tester",
                role_prompt
                or (lambda task, sample: functools.partial(prompts.tester_prompt, task)),
                self.settings.tester_tokens,
                already_written=written_tests,
                save=save_tests,
                todo=todo,
            )
        return written_tests

    def run_writer(
        self, role, role_prompt, wanted_new_tokens, already_written, save, todo=None
    ):
        requests = []
        for task, sample in self.todo if todo is None else todo:
            if (task["task_id"], sample) in already_written:
                continue
            request = self.fitted_request(
                task,
                sample,
                role_prompt(task, sample),
                wanted_new_tokens,
                MIN_NEW_TOKENS_FOR_A_WRITTEN_SECTION,
            )
            if request.prompt is None:
                save(request, TOO_LONG)
            else:
                requests.append(request)
        self.run_role_pass(role, requests, END_OF_WRITTEN_SECTION, save)

    def write_tests_after_fixes(self):
        """Tester pass for TESTER_AFTER_FIX_MODES: sees the review and the Fixer's code."""
        fixes = {
            key_of(record): record
            for record in read_jsonl(self.path_of(GENERATIONS_FILE))
        }
        tasks_by_id = {task["task_id"]: task for task in self.tasks}
        todo = [
            (tasks_by_id[task_id], sample)
            for task_id, sample in fixes
            if task_id in tasks_by_id
        ]
        demo_review = self.demo["bug_explanation"] if self.demo else None

        def tester_prompt_for(task, sample):
            fix = fixes[task["task_id"], sample]

            def prompt(demo, max_question_chars):
                return prompts.tester_after_fix_prompt(
                    task,
                    fix.get("review"),
                    fix.get("code"),
                    demo=demo,
                    demo_review=demo_review,
                    max_question_chars=max_question_chars,
                )

            return prompt

        self.tests_written = self.written_tests(role_prompt=tester_prompt_for, todo=todo)

    def failure_reports_of_buggy_code(self):
        tasks = list({task["task_id"]: task for task, _ in self.todo}.values())
        print(
            f"[gen] {self.dataset} oracle test results: "
            f"running {len(tasks)} buggy programs",
            flush=True,
        )
        failure_reports = parallel_map(
            debugbench.failure_report, tasks, self.settings.workers
        )
        return {
            task["task_id"]: failure_report
            for task, failure_report in zip(tasks, failure_reports)
        }

    def wanted_fix_tokens(self, task):
        buggy_code_tokens = self.backend.count_tokens(task["buggy_code"])
        return min(
            self.settings.max_new_tokens,
            int(FIX_TOKENS_PER_BUGGY_CODE_TOKEN * buggy_code_tokens)
            + FIX_TOKENS_ON_TOP_OF_BUGGY_CODE,
        )

    def write_fixes(self):
        with open(self.path_of(GENERATIONS_FILE), "a") as generations_file:

            def save_fix(request, completion):
                append_record(
                    generations_file,
                    dict(
                        request.record,
                        code=prompts.extract_code(completion.text),
                        completion=completion.text,
                        finish=completion.finish,
                        new_tokens=completion.new_tokens,
                        prompt_tokens=request.prompt_tokens,
                        used_demo=request.used_demo,
                    ),
                )

            requests = []
            for task, sample in self.todo:
                hints = self.hints_for_fixer(task, sample)

                def fixer_prompt(demo, max_question_chars):
                    return prompts.fixer_prompt(
                        task, demo, max_question_chars=max_question_chars, **hints
                    )

                request = self.fitted_request(
                    task,
                    sample,
                    fixer_prompt,
                    self.wanted_fix_tokens(task),
                    MIN_NEW_TOKENS_FOR_A_FIX,
                )
                request.record.update(
                    mode=self.mode,
                    review=hints.get("review"),
                    tests=hints.get("tests", hints.get("test_result")),
                )
                if request.prompt is None:
                    append_record(
                        generations_file,
                        dict(
                            request.record,
                            code="",
                            finish="too_long",
                            completion="",
                            prompt_tokens=request.prompt_tokens,
                        ),
                    )
                else:
                    requests.append(request)
            self.run_role_pass("fixer", requests, END_OF_FIXED_CODE, save_fix)
