"""Bounded process queue. Inspect job JSON first; training requires --execute.

Schema: {"common_args": [...], "jobs": [{"name": "...", "args": [...]}]}.
Every job needs one unique --output-dir. Same GPU sharing is optional, not DDP.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def validate_jobs(spec):
    common = spec.get('common_args', [])
    jobs = spec['jobs']
    if not jobs:
        raise ValueError('Empty queue')
    names, outputs, prepared = set(), set(), []
    for job in jobs:
        name = job['name']
        args = common + job['args']
        if not isinstance(name, str) or not name or Path(name).name != name or '/' in name or '\\' in name:
            raise ValueError('Invalid job name')
        if not all(isinstance(a, str) for a in args) or '--execute' in args:
            raise ValueError('Arguments must be strings; --execute belongs to the queue launcher')
        if args.count('--output-dir') != 1:
            raise ValueError('Each job requires exactly one --output-dir')
        index = args.index('--output-dir') + 1
        if index >= len(args):
            raise ValueError('Missing output path')
        output = Path(args[index]).resolve()
        if name in names or str(output) in outputs or output.exists():
            raise ValueError(f'Duplicate job/output or existing output: {name}')
        names.add(name); outputs.add(str(output))
        prepared.append(dict(name=name, args=args, output_dir=str(output), status='queued'))
    return prepared


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs-json', required=True)
    p.add_argument('--queue-dir', required=True, help='New directory for logs and queue state')
    p.add_argument('--parallel', type=int, choices=(1, 2), default=1)
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    jobs = validate_jobs(json.loads(Path(a.jobs_json).read_text()))
    queue_dir = Path(a.queue_dir)
    if queue_dir.exists():
        raise FileExistsError(queue_dir)
    print(json.dumps(dict(parallel=a.parallel, jobs=jobs), indent=2), flush=True)
    if not a.execute:
        print('QUEUE VALIDATED. No training started. Add --execute only after throughput verification.')
        return
    queue_dir.mkdir(parents=True)
    running, next_index, failed = {}, 0, False
    script = Path(__file__).with_name('colab_voc_yolo_rtdetr_train.py')

    def save_state():
        temporary = queue_dir / 'state.tmp'
        temporary.write_text(json.dumps(jobs, indent=2))
        temporary.replace(queue_dir / 'state.json')

    while next_index < len(jobs) or running:
        while not failed and next_index < len(jobs) and len(running) < a.parallel:
            job = jobs[next_index]; next_index += 1
            logfile = queue_dir / (job['name'] + '.log')
            env = dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
            with logfile.open('x') as log:
                process = subprocess.Popen([sys.executable, '-u', str(script), *job['args'], '--execute'],
                                           stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            job.update(status='running', pid=process.pid, log=str(logfile))
            running[job['name']] = (process, job)
            print(f"START {job['name']} pid={process.pid}", flush=True)
            save_state()
        for name, (process, job) in list(running.items()):
            result = process.poll()
            if result is None:
                continue
            job.update(status='completed' if result == 0 else 'failed', returncode=result)
            failed = failed or result != 0
            del running[name]
            print(f'END {name} returncode={result}', flush=True)
            save_state()
        if failed and not running:
            for job in jobs[next_index:]:
                job['status'] = 'not_started_after_failure'
            save_state()
            break
        if running:
            time.sleep(5)
    if failed:
        raise SystemExit(1)
    print('QUEUE COMPLETE', flush=True)


if __name__ == '__main__':
    main()
