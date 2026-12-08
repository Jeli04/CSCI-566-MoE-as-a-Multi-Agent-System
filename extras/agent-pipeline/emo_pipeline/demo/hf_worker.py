"""Optional worker for standard Transformers checkpoints, ONLY after team confirmation.

Jerry's custom EMO implementation may require a different worker. No custom remote
code is enabled here; unsupported checkpoints fail instead of being substituted.
"""
import contextlib
import json
import platform
import sys
import time
from pathlib import Path

from .data import digest


def local_identity(path):
    root = Path(path)
    if not root.is_dir():
        return None
    # Include all local checkpoint files, including shards, for an exact identity.
    return {str(p.relative_to(root)): digest(p) for p in sorted(root.rglob('*')) if p.is_file()}


def main():
    config = model = tokenizer = torch = None
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                if request['operation'] == 'load':
                    import torch
                    import transformers
                    from transformers import AutoModelForCausalLM, AutoTokenizer
                    config = request['config']
                    loading = config['loading']
                    if not {'device', 'dtype', 'transformers_version'} <= loading.keys():
                        raise ValueError('Explicit device, dtype and transformers_version required')
                    if transformers.__version__ != loading['transformers_version']:
                        raise ValueError('Transformers version differs from confirmed setup')
                    for key in ('checkpoint', 'tokenizer'):
                        if not Path(config[key]).is_dir():
                            import re
                            if not re.fullmatch('[0-9a-f]{40}', config[key + '_revision']):
                                raise ValueError('Remote model/tokenizer revisions must be exact commit hashes')
                    tokenizer = AutoTokenizer.from_pretrained(config['tokenizer'],
                        revision=config['tokenizer_revision'], trust_remote_code=False)
                    dtype = getattr(torch, loading['dtype'])
                    model = AutoModelForCausalLM.from_pretrained(config['checkpoint'],
                        revision=config['checkpoint_revision'], torch_dtype=dtype,
                        trust_remote_code=False).to(loading['device']).eval()
                    result = {k: config[k] for k in ('checkpoint', 'checkpoint_revision', 'tokenizer', 'tokenizer_revision')}
                    result.update(kind='real_model', transformers=transformers.__version__, torch=torch.__version__,
                        platform=platform.platform(), checkpoint_files=local_identity(config['checkpoint']),
                        tokenizer_files=local_identity(config['tokenizer']),
                        resolved_model_commit=getattr(model.config, '_commit_hash', None),
                        hardware=(torch.cuda.get_device_name() if torch.cuda.is_available() else platform.machine()))
                elif request['operation'] == 'generate':
                    if model is None:
                        raise ValueError('Load checkpoint first')
                    role, prompt = request['role'], request['prompt']
                    fmt = config['formatting'][role]
                    if fmt['mode'] == 'template':
                        rendered = fmt['prefix'] + prompt + fmt['suffix']
                    elif fmt['mode'] == 'chat':
                        if not tokenizer.chat_template:
                            raise ValueError('Checkpoint tokenizer has no chat template')
                        messages = ([{'role': 'system', 'content': fmt['system']}] if fmt.get('system') else [])
                        messages.append({'role': 'user', 'content': prompt})
                        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    else:
                        raise ValueError('Unsupported role formatting')
                    inputs = tokenizer(rendered, add_special_tokens=fmt['add_special_tokens'],
                                       return_tensors='pt', truncation=False).to(model.device)
                    settings = dict(config['generation'][role])
                    seed = settings.pop('seed')
                    limit = config['max_context_tokens']
                    if inputs.input_ids.shape[1] + settings['max_new_tokens'] > limit:
                        raise ValueError('Input plus output budget exceeds confirmed context limit; no silent truncation')
                    torch.manual_seed(seed)
                    cuda = model.device.type == 'cuda'
                    if cuda:
                        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    with torch.inference_mode():
                        output = model.generate(**inputs, **settings, use_cache=True)
                    if cuda:
                        torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    n = inputs.input_ids.shape[1]
                    tokens = output[0, n:].tolist()
                    eos = settings.get('eos_token_id', model.generation_config.eos_token_id)
                    eos = eos if isinstance(eos, list) else [eos]
                    finish = 'eos' if tokens and tokens[-1] in eos else ('length' if len(tokens) >= settings['max_new_tokens'] else 'stopped')
                    result = {'text': tokenizer.decode(tokens, skip_special_tokens=True), 'rendered_prompt': rendered,
                        'input_tokens': n, 'output_tokens': len(tokens), 'output_token_ids': tokens,
                        'seconds': elapsed, 'finish_reason': finish,
                        'peak_gpu_bytes': torch.cuda.max_memory_allocated() if cuda else None}
                else:
                    raise ValueError('Unknown worker operation')
            print(json.dumps(result), flush=True)
        except Exception as exc:
            print(json.dumps({'error': f'{type(exc).__name__}: {exc}'}), flush=True)


if __name__ == '__main__':
    main()
