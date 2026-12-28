"""One-time local installation, invoked with LD_* removed and Python -I."""
import hashlib, json, os, platform, re, shutil, subprocess, sys, tempfile
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[3]
EXP=PROJECT/"infra/E1-INFRA-03"
HOME=Path.home()
BASE=HOME/".local/share/ctle-spectre"
CONFIG=HOME/".config/ctle-spectre"
STATE=BASE/"state"

def check(ok,why):
    if not ok: raise ValueError(why)
def connect_environment():
    data={}
    for k in ("PATH","HOME","USER","LOGNAME","SHELL","LANG","LC_ALL","LC_CTYPE","TZ","CDS_ROOT","CDSHOME",
              "CDS_INST_DIR","CDS_AUTO_64BIT","CDS_LIC_FILE","LM_LICENSE_FILE","CDS_LIC_ONLY",
              "CDS_LIC_TIMEOUT","CDS_Netlisting_Mode","CDS_LOAD_ENV","CDS_SITE","MMSIM_HOME",
              "SPECTRE_HOME","MMSIMHOME","OA_HOME","OA_UNSUPPORTED_PLAT","IC_HOME","ICDIR","IUSDIR",
              "PDK_HOME","PDK_ROOT","CDS_ARCH","CDS_USE_64BIT","LANGUAGE"):
        if k in os.environ: data[k]=os.environ[k]
    for k in ("LD_LIBRARY_PATH","LD_PRELOAD"):
        if os.environ.get("CTLE_HAS_"+k): data[k]=os.environ["CTLE_SAVE_"+k]
    data["HOME"]=str(HOME)
    data["PATH"]=":".join(v for v in data["PATH"].split(":") if v.startswith("/") and not v.startswith("/mnt/hgfs"))
    tools={}
    for tool in ("spectre","ocean"):
        path=shutil.which(tool,path=data["PATH"])
        check(path and os.access(path,os.X_OK) and not os.path.realpath(path).startswith("/mnt/hgfs/"),"MISSING_"+tool.upper())
        tools[tool]=path
    return dict(env=data,tools=tools,project=str(PROJECT))
def main():
    os.umask(0o077)
    check(sys.platform.startswith("linux") and os.geteuid()!=0 and sys.version_info>=(3,6,0),"NEED_LINUX_NONROOT_PY36")
    check(not os.environ.get("LD_PRELOAD") and not os.environ.get("LD_LIBRARY_PATH"),"PYTHON_NOT_ISOLATED")
    check(re.fullmatch(r"/[A-Za-z0-9_./-]+",str(HOME)) and HOME.resolve()==HOME,"UNSAFE_HOME")
    check(PROJECT==Path("/mnt/hgfs/Inverse-main"),"CHECK_SHARED_ROOT")
    opt=sys.argv[1:]
    check(opt in ([],["--upgrade"],["--refresh-env"]),"USAGE")
    fs=subprocess.check_output(["findmnt","-n","-o","FSTYPE","-T",str(PROJECT)]).decode().strip()
    check(fs in ("fuse.vmhgfs-fuse","vmhgfs","fuse.vmhgfs") and os.access(str(PROJECT),os.R_OK|os.W_OK),"SHARE_NOT_MOUNTED")
    release=(EXP/"configs/release.json").read_bytes()
    doc=json.loads(release.decode())
    check(doc["sha256"]["deploy.py"]==hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"DEPLOY_HASH")
    check(Path("/proc/1/comm").read_text().strip()=="systemd","INIT_NOT_SYSTEMD")
    sd=subprocess.check_output(["systemctl","--version"]).decode().splitlines()[0]
    check(int(sd.split()[1])>=219,"SYSTEMD_TOO_OLD")
    print("Platform",Path("/etc/os-release").read_text().splitlines()[0],sd,"Python",platform.python_version())
    env=connect_environment()
    for key in ("CTLE_SAVE_LD_PRELOAD","CTLE_SAVE_LD_LIBRARY_PATH","CTLE_HAS_LD_PRELOAD","CTLE_HAS_LD_LIBRARY_PATH"):
        os.environ.pop(key,None)
    for base in (BASE,CONFIG,STATE,BASE/"releases",HOME/".ctle_vm"):
        base.mkdir(mode=0o700,parents=True,exist_ok=True)
        check(base.resolve()==base and base.stat().st_uid==os.getuid(),"LOCAL_DIRECTORY")
        check(subprocess.check_output(["findmnt","-n","-o","FSTYPE","-T",str(base)]).decode().strip() in
              ("ext2","ext3","ext4","xfs","btrfs","f2fs"),"LOCAL_STORAGE")
        if base!=HOME/".ctle_vm": base.chmod(0o700)
    version=doc["version"]+"-"+hashlib.sha256(release).hexdigest()[:12]
    dest=BASE/"releases"/version
    if not dest.exists():
        stage=Path(tempfile.mkdtemp(dir=str(BASE/"releases"),prefix=".staging-"))
        for n,rel in doc["source"].items():
            check(not Path(n).is_absolute() and ".." not in Path(n).parts and not Path(rel).is_absolute()
                  and ".." not in Path(rel).parts,"BAD_RELEASE_PATH")
            raw=(PROJECT/rel).read_bytes().replace(b"\r\n",b"\n")
            check(hashlib.sha256(raw).hexdigest()==doc["sha256"][n],"HASH_MISMATCH_"+Path(n).name)
            (stage/n).parent.mkdir(parents=True,exist_ok=True)
            (stage/n).write_bytes(raw)
        (stage/"release.json").write_bytes(release)
        stage.rename(dest)
    check(not dest.is_symlink() and (dest/"release.json").read_bytes()==release,"RELEASE_ID")
    for n,h in doc["sha256"].items():
        check(hashlib.sha256((dest/n).read_bytes()).hexdigest()==h,"LOCAL_RELEASE_HASH")
    sys.path.insert(0,str(dest))
    import manage as m
    check(m.mounted(PROJECT),"SHARE_MARKER")
    lock=m.lock(BASE/"install.lock")
    current=BASE/"current"
    same=current.is_symlink() and current.resolve()==dest
    check(not current.exists() or same or opt==["--upgrade"],"USE_UPGRADE")
    if (CONFIG/"mode").exists() and m.active():
        if same and not opt:
            status=m.healthy(20)
            print("ALREADY_INSTALLED","MODE="+("systemd" if m.system() else "login"),"STATE="+status,"LINGER="+m.linger())
            check(status in ("IDLE","BUSY"),"SERVICE_NOT_READY")
            print("CTLE_INSTALL_OK")
            return
        raise ValueError("STOP_SERVICE_BEFORE_UPDATE")
    check(not m.in_use(m.OLDLOCK),"OLD_WORKER_ACTIVE")
    check(not (STATE/"status.json").exists() or m.load(STATE/"status.json")["state"]!="BUSY","REVIEW_INTERRUPTED_JOB")
    check(not (STATE/"identity").exists() or (STATE/"ledger.sqlite").is_file(),"MISSING_EXISTING_LEDGER")
    envfile=CONFIG/"cadence.json"
    if not envfile.exists() or opt==["--refresh-env"]:
        m.write(envfile,env,True)
    env=m.load(envfile)
    check(envfile.stat().st_mode&0o077==0 and m.Engine(dest,env,None).probe()["ready"],"CADENCE_OR_TEMPLATE_CHECK_FAILED")
    policy=CONFIG/"policy.json"
    if not policy.exists(): m.write(policy,(dest/"policy.json").read_bytes(),True)
    m.policy_ok(m.load(policy))
    mode=("systemd" if m.systemd_ready() else "login")
    if (CONFIG/"mode").exists():
        mode=(CONFIG/"mode").read_text().strip()
        check(mode!="systemd" or m.systemd_ready(),"USER_MANAGER_UNAVAILABLE")
    if not same:
        if current.is_symlink(): m.switch(BASE/"previous",current.resolve())
        m.switch(current,dest)
    if mode=="login": print("USER_SYSTEMD_UNAVAILABLE: using local supervisor and XDG login autostart")
    m.provision(mode)
    m.start()
    state=m.healthy(30)
    print("MODE="+mode,"RELEASE="+version,"STATE="+state,"LINGER="+m.linger())
    check(state in ("IDLE","BUSY"),"SERVICE_NOT_READY")
    print("CTLE_INSTALL_OK")
if __name__=="__main__":
    try: main()
    except Exception as exc:
        msg=str(exc) if isinstance(exc,ValueError) and re.fullmatch(r"[A-Za-z0-9_.-]{1,90}",str(exc)) else type(exc).__name__
        print("CTLE_INSTALL_FAILED",msg,file=sys.stderr)
        sys.exit(1)
