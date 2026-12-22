"""A full exact candidate. Keep both standard error and refinement code paths."""
import os
import exact2
def install():
    os.environ['PAIRED']='paired7'
    exact2.install()
