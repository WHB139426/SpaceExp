#!/usr/bin/env bash
# Evaluate checkpoints in order on GPU 2, using only port 8001.
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
source /home/hw139426/workspace/miniconda3/etc/profile.d/conda.sh
conda activate spatial_agent
exec python -u - "$@" <<'PY'
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

import psutil
import main_nav_batch as batch

ROOT = Path.cwd()
OUT = ROOT / 'outputs'
TRAIN = OUT / 'rl/train'
V12 = TRAIN / 'v12-20261220-134504'
V13 = TRAIN / 'v13-20261221-221711'
EVAL = OUT / 'rl/eval'
VLLM = Path('/home/hw139426/workspace/miniconda3/envs/vllm/bin/vllm')
STEPS = (220, 180, 140, 100, 60, 20)
MODEL = 'qwen3.5-9b'
HOST, PORT = '127.0.0.1', 8001
URL = f'http://{HOST}:{PORT}/v1'
GPU = '2'


def read(path):
    return json.loads(path.read_text())


def paths(step):
    ckpt = (V13 if step >= 180 else V12) / f'checkpoint-{step}'
    output = EVAL / ckpt.parent.name / ckpt.name
    return ckpt, output


def finished(output):
    path = output / 'summary.json'
    if not path.exists():
        return False
    s = read(path)
    return (s['complete'] and s['finished'] == s['total'] == 240
            and not s['termination_counts'].get('error'))


def busy():
    with socket.socket() as sock:
        sock.settimeout(2)
        return sock.connect_ex((HOST, PORT)) == 0


def verify(ckpt):
    with urlopen(URL + '/models', timeout=10) as response:
        models = json.load(response)['data']
    if not any(m['id'] == MODEL and m.get('root') == str(ckpt) for m in models):
        raise RuntimeError(f'Unexpected model on {PORT}, expected {ckpt}')


def manual_server():
    # Validate both the API and the exact local command before sending any signal.
    ckpt, _ = paths(220)
    verify(ckpt)
    matches = []
    for proc in psutil.process_iter(['cmdline', 'username']):
        args = proc.info['cmdline'] or []
        if (proc.info['username'] == psutil.Process().username()
                and args[1:4] == [str(VLLM), 'serve', str(ckpt)]
                and '--port' in args and args[args.index('--port') + 1] == str(PORT)):
            matches.append(proc)
    if len(matches) != 1:
        raise RuntimeError('Cannot uniquely identify the manual 220 server. Leaving it alone.')
    return matches[0]


def manual_batch_running():
    for process in psutil.process_iter(['cmdline', 'username']):
        args = process.info['cmdline'] or []
        if process.info['username'] != psutil.Process().username():
            continue
        for arg in args[1:]:
            if Path(arg).name == 'main_nav_batch.py':
                try:
                    if (Path(process.cwd()) / arg).resolve() == ROOT / 'main_nav_batch.py':
                        return True
                except psutil.NoSuchProcess:
                    break
    return False


def start(ckpt, log):
    if busy():
        raise RuntimeError('Port 8001 is occupied. Refusing to replace another server.')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU, VLLM_ENGINE_READY_TIMEOUT_S='3600',
               PATH=f"{VLLM.parent}:{os.environ['PATH']}")
    return subprocess.Popen([
        str(VLLM), 'serve', str(ckpt), '--served-model-name', MODEL,
        '--host', HOST, '--port', str(PORT), '--tensor-parallel-size', '1',
        '--gpu-memory-utilization', '0.18', '--max-model-len', '65536',
        '--max-num-seqs', '1', '--reasoning-parser', 'qwen3',
        '--enable-prefix-caching', '--enforce-eager',
        '--limit-mm-per-prompt', '{"image":64,"video":0}',
    ], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def evaluate(ckpt, output, server=None):
    output.mkdir(parents=True, exist_ok=True)
    if not (output / 'run.json').exists():
        batch.write_json(output / 'benchmark.json', batch.load_benchmark())
        batch.write_json(output / 'run.json', dict(batch.run_metadata(), checkpoint=str(ckpt)))
    print(f'Evaluating {ckpt} -> {output}')
    manual = server is not None
    if not manual:
        with (output / 'vllm.log').open('a') as log:
            server = start(ckpt, log)
    try:
        deadline = time.monotonic() + 3600
        while True:
            if manual:
                break
            if server.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"Server startup failed. See {output / 'vllm.log'}")
            try:
                verify(ckpt)
                break
            except OSError:
                time.sleep(5)
        batch.RESUME_DIR = output
        for attempt in range(2):
            verify(ckpt)
            if batch.main(retry_errors=True):
                raise SystemExit(130)
            if finished(output):
                print(f'Completed {ckpt.name}: {output}')
                return
        raise RuntimeError(f'Unresolved task errors in {output}. Rerun after checking results.json.')
    finally:
        if manual and server != manual_server():
            raise RuntimeError('Server changed during evaluation.')
        if manual or server.poll() is None:
            server.terminate()
            server.wait(timeout=180)
        time.sleep(10)


def main():
    if sys.argv[1:] not in ([], ['--check']):
        raise SystemExit('Usage: bash rl/scripts/eval.sh [--check]')
    lock = os.open(TRAIN, os.O_RDONLY)
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    batch.MODEL, batch.GOAL_MODE, batch.MAX_CONCURRENT_TASKS = MODEL, 'both', 1
    tasks = batch.load_benchmark()
    if not VLLM.is_file() or len(tasks) != 240:
        raise RuntimeError('Expected vLLM executable and 240 test tasks.')
    batch.MODEL_GENERATION_CONFIGS[MODEL]['server_config']['base_url'] = URL
    print(f'Benchmark: {batch.BENCHMARK_JSON} ({len(tasks)} tasks)')
    for step in STEPS:
        ckpt, output = paths(step)
        if (output / 'run.json').exists():
            saved = read(output / 'run.json')
            if (saved.get('checkpoint') != str(ckpt) or saved['settings'] != batch.run_metadata()['settings']
                    or read(output / 'benchmark.json') != tasks):
                raise RuntimeError(f'Checkpoint, settings or benchmark mismatch in {output}')
        elif (output / 'tasks').exists() or (output / 'summary.json').exists():
            raise RuntimeError(f'Missing run.json in existing batch {output}')
        if finished(output):
            print(f'Skip completed {output}')
            continue
        shards = set(read(ckpt / 'model.safetensors.index.json')['weight_map'].values())
        if not shards or not all((ckpt / shard).is_file() for shard in shards):
            raise RuntimeError(f'Missing weights in {ckpt}')
        print(f'Ready: {ckpt.name} -> {output}')
    if sys.argv[1:]:
        if busy():
            print('Manual 220 server PID:', manual_server().pid)
            print('Manual batch running:', manual_batch_running())
        return
    if all(finished(paths(step)[1]) for step in STEPS):
        return
    if manual_batch_running():
        raise RuntimeError('Another manual batch is running. Avoiding duplicate tasks.')
    server = manual_server() if busy() else None
    if server and finished(paths(220)[1]):
        server.terminate()
        server.wait(timeout=180)
        time.sleep(10)
        server = None
    for step in STEPS:
        ckpt, output = paths(step)
        if not finished(output):
            evaluate(ckpt, output, server)
            server = None


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
PY
