"""
Runs the India sampler for urban, water, and landuse back-to-back.
Deforestation is assumed already done.
"""
import subprocess
import sys
import time
from pathlib import Path

SCRIPT = Path(__file__).parent / 'india_sampler.py'

JOBS = [
    ('urban',   60),
    ('water',   40),
    ('landuse', 60),
]

for cat, n in JOBS:
    print(f'\n{"=" * 60}\n▶  Sampling {cat} ({n} tiles)\n{"=" * 60}')
    t0 = time.time()
    r = subprocess.run(
        [sys.executable, str(SCRIPT), '--category', cat, '--n-tiles', str(n)],
        cwd=str(SCRIPT.parent),
    )
    if r.returncode != 0:
        print(f'❌ {cat} sampler failed with exit code {r.returncode}')
        sys.exit(r.returncode)
    print(f'✅ {cat} done in {(time.time() - t0) / 60:.1f} min')

print('\n🎉 All categories sampled.')
