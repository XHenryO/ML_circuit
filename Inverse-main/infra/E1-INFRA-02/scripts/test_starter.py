"""Local Git Bash syntax test and isolated mock of worker entry; never calls serve."""
from core02 import *
import tempfile,subprocess,shutil

def main():
    src=ROOT/"start_ctle_vm.sh"
    need(b"\r" not in src.read_bytes(),"LF")
    bash=Path(shutil.which("git")).parents[1]/"bin/bash.exe"
    cmd=[str(bash),"--noprofile","--norc"]
    subprocess.run(cmd+["-n",str(src)],check=True)
    results=[]
    with tempfile.TemporaryDirectory(dir=RUN,prefix="mock starter ") as d:
        d=Path(d)
        (d/src.name).write_bytes(src.read_bytes().replace(b"exec /usr/bin/python3 -I",b"exec python -I"))
        (d/"ctle_vm.py").write_text('import sys,os,json\nprint(json.dumps([sys.flags.isolated,sys.argv[1:],os.getenv("LD_LIBRARY_PATH"),os.getenv("LD_PRELOAD")]))\n')
        args=["--max-runs","24","--candidates","--idle","7200"]
        for a,b,opts in [(None,None,[]),("cad A:cad B","mock.so",args),("","",args)]:
            env=os.environ.copy()
            for k,v in [("LD_LIBRARY_PATH",a),("LD_PRELOAD",b)]:
                env.pop(k,None)
                if v is not None:
                    env["STUB_"+k]=v
            init='if [[ -v STUB_LD_LIBRARY_PATH ]]; then export LD_LIBRARY_PATH="$STUB_LD_LIBRARY_PATH" LD_PRELOAD="$STUB_LD_PRELOAD"; fi; launcher="$1"; shift; source "$launcher" "$@"'
            result=subprocess.run(cmd+["-c",init,"mock",(d/src.name).as_posix(),*opts],cwd=d.parent,env=env,capture_output=True,text=True)
            need(result.returncode==0,result.stderr)
            obj=json.loads(result.stdout)
            need(obj==[1,["serve",*opts],a,b],obj)
            results.append(obj)
    save(RUN/"starter_test.json",dict(sha256=sha(src),syntax="Git Bash -n",lf=True,
         test_cases=results,real_linux_launch=False,substitution="Windows python -I plus isolated recording stub"))
    print("LF + syntax + isolated env tests",results)
if __name__=="__main__":
    main()




