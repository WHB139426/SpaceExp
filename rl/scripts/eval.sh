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
V13 = TRAIN / 'v13-20261221-221711'
EVAL = OUT / 'rl/eval'
VLLM = Path('/home/hw139426/workspace/miniconda3/envs/vllm/bin/vllm')
STEPS = (420, 460, 500)
MODEL = 'qwen3.5-9b'
HOST, PORT = '127.0.0.1', 8001
URL = f'http://{HOST}:{PORT}/v1'
GPU = '2'


def read(path):
    return json.loads(path.read_text())


def paths(step):
    ckpt = V13 / f'checkpoint-{step}'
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


def checkpoint_ready(step):
    # Swift updates last-checkpoint after saving. A directory alone may be partial.
    try:
        latest = (V13 / 'last-checkpoint').readlink().name
    except FileNotFoundError:
        # The trainer can briefly remove the link while replacing it.
        return False
    if int(latest.removeprefix('checkpoint-')) < step:
        return False
    ckpt, _ = paths(step)
    if not ckpt.is_dir():
        raise RuntimeError(f'{ckpt} is missing. Check save_total_limit and the training run.')
    if read(ckpt / 'trainer_state.json')['global_step'] != step:
        raise RuntimeError(f'Unexpected trainer step in {ckpt}')
    shards = set(read(ckpt / 'model.safetensors.index.json')['weight_map'].values())
    if not shards or not all(path.is_file() and path.stat().st_size for path in map(ckpt.joinpath, shards)):
        raise RuntimeError(f'Missing or empty weights in {ckpt}')
    return True


def manual_batch_running():
    uid = os.getuid()
    for process in psutil.process_iter(['cmdline', 'uids']):
        args = process.info['cmdline'] or []
        if not process.info['uids'] or process.info['uids'].real != uid:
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


def evaluate(ckpt, output):
    output.mkdir(parents=True, exist_ok=True)
    if not (output / 'run.json').exists():
        batch.write_json(output / 'benchmark.json', batch.load_benchmark())
        batch.write_json(output / 'run.json', dict(batch.run_metadata(), checkpoint=str(ckpt)))
    print(f'Evaluating {ckpt} -> {output}')
    with (output / 'vllm.log').open('a') as log:
        server = start(ckpt, log)
    try:
        deadline = time.monotonic() + 3600
        while True:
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
        if server.poll() is None:
            server.terminate()
            server.wait(timeout=180)
        time.sleep(10)


def main():
    if sys.argv[1:] not in ([], ['--check']):
        raise SystemExit('Usage: bash rl/scripts/eval.sh [--check]')
    lock = os.open(TRAIN, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_queue()
    finally:
        os.close(lock)


def run_queue():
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
        if sys.argv[1:]:
            status = 'Ready' if checkpoint_ready(step) else 'Waiting for save'
            print(f'{status}: {ckpt.name} -> {output}')
            continue
        while not checkpoint_ready(step):
            print(f'Waiting for {ckpt.name} to finish saving. Checking again in 60 seconds.')
            time.sleep(60)
        if manual_batch_running():
            raise RuntimeError('Another manual batch is running. Avoiding duplicate tasks.')
        evaluate(ckpt, output)
    if sys.argv[1:]:
        if busy():
            raise RuntimeError('Port 8001 is occupied. Existing server left untouched.')
        print('Port 8001 is free. Manual batch running:', manual_batch_running())


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
PY
