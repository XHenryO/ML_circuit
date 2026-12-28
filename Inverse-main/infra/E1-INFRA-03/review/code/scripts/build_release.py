"""Pin local installer input. No calls to a simulator or Linux."""
import hashlib,json,sys
from pathlib import Path
EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]
sys.path[:0]=[str(EXP/"client"),str(ROOT)]
import ctle_vm,ctle_protocol as protocol

def main():
    sources={}
    for name in ("worker/engine.py","worker/ledger.py","worker/service.py","client/ctle_protocol.py",
                 "linux/deploy.py","linux/manage.py","linux/ctle-spectre.service","linux/control.sh","configs/policy.json"):
        sources[Path(name).name]=(EXP/name).relative_to(ROOT).as_posix()
    sources["ctle_vm.py"]="ctle_vm.py"
    for n,(src,expected) in ctle_vm.FILES.items():
        protocol.require(protocol.sha(ROOT/src)==expected,"template changed")
        sources["templates/"+n]=src
    hashes={n:protocol.digest((ROOT/rel).read_bytes().replace(b"\r\n",b"\n")) for n,rel in sources.items()}
    protocol.require(hashes["ctle_vm.py"]==protocol.PIN,"legacy")
    protocol.write(EXP/"configs/release.json",dict(version=protocol.VERSION,sha256=hashes,source=sources))
    manifest=protocol.sha(EXP/"configs/release.json")
    script=(EXP/"linux/install.sh.in").read_text(encoding="utf-8").replace("@DEPLOY@",hashes["deploy.py"]).replace("@RELEASE@",manifest)
    (EXP/"linux/install.sh").write_bytes(script.encode())
    print("release",protocol.VERSION,manifest)
if __name__=="__main__":
    main()
