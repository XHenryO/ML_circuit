from pathlib import Path
import sys,platform
out=Path(__file__).resolve().parent
home=out.parents[3]
sys.path.insert(0,str(home/'inverse/step_c3b'))
import evaluate as ev,generate as gen
if __name__=='__main__':
    dest=out/'official'
    ev.REPORT=ev.OUT=dest
    print(platform.python_version(),ev.np.__version__,gen.sha(Path(ev.__file__)))
    assert gen.build()==gen.load(gen.MANIFEST)
    if '--evaluate' in sys.argv:
        assert gen.load(dest/'availability.json')['status']=='READY' and not (dest/'evaluation').exists()
        assert ev.inspect()[0]['status']=='READY'
    else:
        assert not dest.exists() and len(sys.argv)==1
    ev.main()
