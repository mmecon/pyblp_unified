"""Run one full dynamic fit. Load only the public static start and sample."""
from pathlib import Path
import sys,os,re
here=Path(__file__).resolve().parent
engine=here/'engine'
sys.path[:0]=[str(engine/'paired'),str(engine/'optimized'),str(engine)]
import timed
def main(tag,mode):
    if not __debug__:raise RuntimeError('Assertions required')
    if not re.fullmatch('[a-zA-Z0-9_]+',tag):raise ValueError('invalid tag')
    if mode=='previous':
        import exact5
        exact5.install()
    elif mode=='paired':
        import install_panel
        os.environ['MINUTE_PANEL']='reuse4'
        install_panel.install()
    else:raise ValueError('expected previous or paired')
    timed.run(tag)
if __name__=='__main__':main(*sys.argv[1:])
