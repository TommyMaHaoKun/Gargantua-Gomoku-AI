"""Run the published g16 Botzone adapter using the included model."""
from pathlib import Path
import argparse, os, subprocess, sys
ROOT = Path(__file__).resolve().parents[1]
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--opening', action='store_true', help='request the first move')
    args = ap.parse_args()
    payload = '{"requests":[{"x":-1,"y":-1}],"responses":[]}\n' if args.opening else sys.stdin.readline()
    if not payload.strip():
        ap.error('Supply a Botzone request on stdin or use --opening')
    env = dict(os.environ, GARGANTUA_WEIGHTS=str(ROOT/'models/gargantua_bz15_g16.bin'))
    p = subprocess.run([sys.executable, str(ROOT/'botzone/gargantua_bz15_g16.py')], input=payload, text=True, env=env, timeout=15)
    return p.returncode
if __name__ == '__main__':
    raise SystemExit(main())
