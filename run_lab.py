"""Re-run one or all DEL reference labs without modifying recorded outputs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT / '.data'

LABS = {
  1: ('01_neuron/main.py', '--output-dir', []),
  2: ('02_mlp/main.py', '--output-dir', ['--data-dir', str(DATA/'fashion'), '--epochs', '10']),
  3: ('03_training/training.py', '--output-dir', ['--data-dir', str(DATA/'fashion')]),
  4: ('04_cnn/program.py', '--output', ['--cache', str(DATA/'cifar10'), '--train-size', '2000', '--val-size', '500', '--test-size', '500', '--epochs', '5']),
  5: ('05_residual_transfer/program.py', '--output', ['--cache', str(DATA/'cifar10'), '--ablation', '--seed', '42', '--threads', '2']),
  6: ('06_text_cnn/experiment.py', '--output', ['--cache', str(DATA/'agnews'), '--train', '2400', '--val', '480', '--test', '480', '--epochs', '3']),
  7: ('07_numpy_rnn/rnn_mfcc.py', '--output', ['--data', str(DATA/'fsdd.zip')]),
  8: ('08_recurrent_models/recurrent_comparison.py', '--output', ['--data', str(DATA/'sentiment.zip')]),
  9: ('09_attention_rnn/attention_rnn.py', '--out', ['--cache', str(DATA/'fashion'), '--train', '2000', '--test', '600', '--epochs', '4', '--seed', '42']),
  10: ('10_transformer/transformer.py', '--out', ['--cache', str(DATA/'fashion'), '--train', '2000', '--test', '600', '--epochs', '4', '--seed', '42']),
}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('lab', help='Lab number 1–10 or all')
    p.add_argument('--dry-run', action='store_true', help='Print commands without training')
    args = p.parse_args()
    if args.lab != 'all' and args.lab not in {str(n) for n in LABS}:
        p.error('choose 1–10 or all')
    numbers = list(LABS) if args.lab == 'all' else [int(args.lab)]
    for n in numbers:
        script, output_arg, extra = LABS[n]
        dest = ROOT / 'reruns' / f'{n:02d}'
        cmd = [sys.executable, '-u', str(ROOT/script), output_arg, str(dest), *extra]
        print('Running:', ' '.join(cmd), flush=True)
        if args.dry_run:
            continue
        dest.mkdir(parents=True, exist_ok=True)
        DATA.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'MPLBACKEND': 'Agg'}
        with (dest/'runner_console.txt').open('w', encoding='utf-8') as log:
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
            for line in proc.stdout:
                print(line, end='', flush=True)
                log.write(line); log.flush()
            rc = proc.wait()
        if rc:
            raise SystemExit(f'Lab {n} failed (exit {rc}); see {dest}/runner_console.txt')
        print(f'Lab {n} outputs: {dest}', flush=True)

if __name__ == '__main__':
    main()
