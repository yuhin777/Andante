"""Stage geometry-specific predictors without changing the primary source."""
import argparse
from pathlib import Path

from stress import once


def split(source):
    # Exact even and odd prefixes of every history are in different CTAs.
    s=once(source,'stride,logical,unique=0;', 'stride,logical,unique=0,twice=0;')
    s=once(s,'unique+=end[fan-1];', '''unique+=end[fan-1];
      check(fan>=2 && fan%2==0,"paired K readers");
      twice+=end[fan-1]+end[fan-2];''')
    start=s.index('          if (variant=="skew")')
    end=s.index('        }\\n      });'.replace('\\n','\n'), start)
    s=s[:start]+'''          const double gap=double((length/ratio/16)*512ull*1000/2730);
          check(ti>gap,"solo shorter than the programmed launch gap");
          double lead=variant=="aligned"?0:gap/ti;
          int odd=(fan-lo+1)/2;
          push(q*(1-lead),fan-lo-odd);
          push(lead+q*(1-lead),odd);
'''+s[end:]
    s=once(s,'// Each history has a single launch cohort in the real panel.',
           '// Two cohorts, including even and odd tails, per history.')
    s=once(s,'il*.5:unique','il*.5:variant=="M3"&&unique>64*MiB?twice:unique')
    return s


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("geometry",choices=("wide","split"))
    p.add_argument("staged",type=Path)
    args=p.parse_args()
    here=Path(__file__).resolve().parent
    if args.staged.resolve()==here:
        raise ValueError("Use a separate staging tree")
    args.staged.mkdir(parents=True,exist_ok=True)
    source=(here/"real.cpp").read_text()
    script=(here/"real_predict.py").read_text()
    if args.geometry=="split":
        source=split(source)
        script=once(script,'no_merge skew','no_merge aligned')
        script=once(script,'/2.73)),','/2.73)+int(r[0]["split_delay_ns"])),')
        script=once(script,'path = args.maps/files[r["key"]]["file"]','''path = args.maps/files[r["key"]]["file"]
        require(int(r["split_delay_ns"])==int(r["length"])//int(r["ratio"])//16*512*1000//2730,
                "commanded lag")''')
    else:
        source=once(source,'ni==8 ','ni==64 ')
    (args.staged/"real.cpp").write_text(source)
    (args.staged/"real_predict.py").write_text(script)
