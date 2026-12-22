"""Preserve the complete scalar fit and the order of every reduction."""
import os
import exact1, fused
def install():
    os.environ.setdefault('PAIRED','paired2')
    exact1.install()
    fused.install()
