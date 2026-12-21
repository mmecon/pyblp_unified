"""Compile optional C acceleration kernels for the current host."""
import hashlib
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import tempfile


def compile_library(source: Path) -> Path:
    """Build in a private per-user cache and publish a complete library atomically."""
    if sys.platform == 'win32':
        raise OSError("Automatic C kernel compilation requires a Unix C compiler.")
    compiler = shlex.split(os.environ.get('CC') or 'cc')
    flags = ['-O3', '-shared', '-fPIC']
    target = [*compiler, *flags, sys.platform, platform.machine()]
    key = hashlib.sha256(source.read_bytes() + repr(target).encode()).hexdigest()[:20]
    cache = Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache') / 'pyblp-unified'
    try:
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not os.access(cache, os.W_OK):
            raise PermissionError
    except OSError:
        cache = Path(tempfile.gettempdir()) / f'pyblp-unified-{os.getuid()}'
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    suffix = '.dylib' if sys.platform == 'darwin' else '.so'
    path = cache / f'{source.stem}-{key}{suffix}'
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=cache) as build:
            library = Path(build) / path.name
            subprocess.run([*compiler, *flags, '-o', str(library), str(source), '-lm'],
                           check=True, capture_output=True, timeout=300)
            os.replace(library, path)
    return path
