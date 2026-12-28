"""Only run from a verified Linux-local release, never from a shared queue."""
import sys, os, time, signal, logging, logging.handlers, fcntl, subprocess
from pathlib import Path
RELEASE=Path(__file__).resolve().parent
BASE=Path.home()/".local/share/ctle-spectre"
CONFIG=Path.home()/".config/ctle-spectre"
STATE=BASE/"state"
SERVICE="ctle-spectre.service"
UNIT=Path.home()/".config/systemd/user"/SERVICE
DESKTOP=Path.home()/".config/autostart/ctle-spectre.desktop"
ENTRY=BASE/"current/control.sh"
sys.path.insert(0,str(RELEASE))
from ctle_protocol import *
from service import Worker,mount_type,policy_ok,mounted
from engine import Engine
PY="/usr/bin/python3"
OLDLOCK=Path.home()/".ctle_vm/worker.lock"
MANAGED="# ctle-spectre managed v2\n"

def lock(path):
    f=path.open("a+b")
    try: fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        raise ValueError("LOCKED")
    return f

def in_use(p):
    try: f=lock(p)
    except ValueError: return True
    f.close()
    return False

def ctl(*args):
    return subprocess.run(["systemctl","--user"]+list(args),stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode==0
def systemd_ready():
    try:
        p=subprocess.run(["systemctl","--user","show","default.target","-p","LoadState"],
                         stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=8)
        return p.returncode==0 and b"LoadState=loaded" in p.stdout
    except (OSError,subprocess.TimeoutExpired):
        return False
def linger():
    try:
        p=subprocess.run(["loginctl","show-user",str(os.getuid()),"-p","Linger"],
                         stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=8)
        return "yes" if b"Linger=yes" in p.stdout else "no" if b"Linger=no" in p.stdout else "unknown"
    except (OSError,subprocess.TimeoutExpired): return "unknown"
def verify_release(path):
    m=load(path/"release.json")
    for n,h in m["sha256"].items():
        require(not Path(n).is_absolute() and ".." not in Path(n).parts and sha(path/n)==h,"LOCAL_HASH_MISMATCH")
    return sha(path/"release.json")
def logging_setup():
    h=logging.handlers.RotatingFileHandler(str(STATE/"service.log"),maxBytes=1024*1024,backupCount=3)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(message)s",handlers=[h,logging.StreamHandler()])
def worker():
    guard=lock(OLDLOCK)
    code=verify_release(RELEASE)
    require(mount_type(STATE) in ("ext2","ext3","ext4","xfs","btrfs","f2fs"),"LOCAL_STATE_REQUIRED")
    policy=load(CONFIG/"policy.json")
    envfile=CONFIG/"cadence.json"
    require(envfile.stat().st_mode & 0o077==0 and not envfile.is_symlink(),"ENV_PERMISSIONS")
    env=load(envfile)
    os.chdir(str(BASE))
    logging_setup()
    task=Worker(Path(env["project"]),STATE,Engine(RELEASE,env,guard.fileno()),policy,code)
    def stop(sig,frame):
        task.quit.set()
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    task.loop()

def system():
    return (CONFIG/"mode").read_text().strip()=="systemd"
def active():
    return ctl("is-active","--quiet",SERVICE) if system() else in_use(STATE/"supervisor.lock")
def supervise():
    guard=lock(STATE/"supervisor.lock")
    stop=STATE/"stop"
    tries=[]
    logging_setup()
    def finish(sig,frame):
        stop.touch()
    signal.signal(signal.SIGTERM,finish)
    signal.signal(signal.SIGINT,finish)
    while not stop.exists():
        t=time.monotonic()
        tries=[x for x in tries if t-x<300]
        if len(tries)>=4:
            logging.error("restart limit hit")
            return 1
        tries.append(t)
        proc=subprocess.Popen(["/bin/bash",str(ENTRY),"worker"],stdin=subprocess.DEVNULL)
        while proc.poll() is None:
            if stop.exists():
                proc.terminate()
                proc.wait()
                return 0
            time.sleep(.5)
        if not proc.returncode: return 0
        logging.error("worker exited with %s",proc.returncode)
        for _ in range(30):
            if stop.exists(): return 0
            time.sleep(.5)
    return 0

def start():
    if active(): return
    require(not in_use(OLDLOCK),"WORKER_ALREADY_ACTIVE")
    if system():
        require(ctl("start",SERVICE),"SYSTEMD_START_FAILED")
    else:
        try: (STATE/"stop").unlink()
        except FileNotFoundError: pass
        subprocess.Popen(["/bin/bash",str(ENTRY),"supervise"],start_new_session=True,
                         stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                         cwd=str(BASE))
def stop():
    if system():
        require(ctl("stop",SERVICE),"SYSTEMD_STOP_FAILED")
    elif active():
        (STATE/"stop").touch()
        for _ in range(3200):
            if not active(): break
            time.sleep(.5)
        require(not active(),"DRAIN_STILL_RUNNING")
def healthy(timeout):
    env=load(CONFIG/"cadence.json")
    project=Path(env["project"])
    end=time.monotonic()+timeout
    last=None
    code=verify_release(BASE/"current")
    while time.monotonic()<end:
        try:
            local=load(STATE/"status.json")
            if local["state"]=="WAITING_FOR_SHARE" and not mounted(project):
                return "WAITING_FOR_SHARE"
            h=load(project/CHANNEL/"heartbeat.json")
            if (h["worker_instance_id"]==local["worker_instance_id"] and h["code_sha256"]==code and
                  h["state"] in ("IDLE","BUSY","DEGRADED") and active()):
                if last and last[0]==h["worker_instance_id"] and last[1]<h["sequence"]:
                    return h["state"]
                last=(h["worker_instance_id"],h["sequence"])
        except (ValueError,KeyError,OSError): pass
        time.sleep(.4)
    return "NO_HEARTBEAT"
def provision(mode):
    require(mode in ("systemd","login"),"MODE")
    target=UNIT if mode=="systemd" else DESKTOP
    target.parent.mkdir(parents=True,exist_ok=True)
    require(not target.is_symlink() and (not target.exists() or target.read_text().startswith(MANAGED)),"FOREIGN_SERVICE")
    body=(BASE/"current/ctle-spectre.service").read_text() if mode=="systemd" else (
       "[Desktop Entry]\nType=Application\nName=CTLE Spectre worker\nExec=/bin/bash "+str(ENTRY)+" start\nTerminal=false\n")
    write(target,(MANAGED+body).encode(),True)
    write(CONFIG/"mode",mode.encode(),True)
    if mode=="systemd":
        require(ctl("daemon-reload") and ctl("enable",SERVICE),"SYSTEMD_ENABLE_FAILED")
def uninstall():
    stop()
    target=UNIT if system() else DESKTOP
    if system(): require(ctl("disable",SERVICE),"SYSTEMD_DISABLE_FAILED")
    if target.exists():
        require(target.read_text().startswith(MANAGED) and not target.is_symlink(),"FOREIGN_SERVICE")
        target.unlink()
    if system(): require(ctl("daemon-reload"),"RELOAD_FAILED")
    print("DISABLED; retained private configuration, versions and all records")
def switch(link,dest):
    require(dest.parent==BASE/"releases" and dest.is_dir() and not dest.is_symlink(),"VERSION_PATH")
    verify_release(dest)
    tmp=BASE/(".link-"+uid())
    tmp.symlink_to(dest)
    os.replace(str(tmp),str(link))
def rollback():
    prev=(BASE/"previous").resolve()
    current=(BASE/"current").resolve()
    verify_release(prev)
    stop()
    switch(BASE/"current",prev)
    switch(BASE/"previous",current)
    provision("systemd" if system() else "login")
    start()
    print("ROLLBACK",healthy(25))
def main():
    require(os.geteuid()!=0 and RELEASE.parent==BASE/"releases","LOCAL_USER_ONLY")
    os.umask(0o077)
    cmd=sys.argv[1]
    if cmd=="worker": return worker()
    if cmd=="supervise": return supervise()
    if cmd=="uninstall": return uninstall()
    if cmd=="resolve-failed":
        require(len(sys.argv)==4 and sys.argv[3]=="--reviewed" and not active(),"STOP_AND_REVIEW_FIRST")
        from ledger import Ledger
        j=token(sys.argv[2])
        guard=lock(OLDLOCK)
        require((STATE/"ledger.sqlite").is_file(),"MISSING_EXISTING_LEDGER")
        db=Ledger(STATE,load(CONFIG/"policy.json"))
        with db.db:
            require(db.get(j)["status"]=="UNRESOLVED","NOT_UNRESOLVED")
            db.change(j,"FAILED",failure_type="INTERRUPTED",failure_reason="OPERATOR_REVIEWED_NO_RETRY")
        db.db.close()
        print("MARKED_FAILED_NO_REFUND",j)
        return
    if cmd=="rollback": return rollback()
    if cmd in ("stop","restart"): stop()
    if cmd in ("start","restart"): start()
    require(cmd in ("start","stop","restart","status"),"BAD_ACTION")
    print("MODE="+("systemd" if system() else "login"),"ACTIVE="+str(active()),
          "STATE="+(healthy(12) if active() else "OFFLINE"),"LINGER="+linger())

if __name__=="__main__":
    try: sys.exit(main())
    except Exception as ex:
        reason=str(ex) if isinstance(ex,ValueError) and re.fullmatch("[A-Z0-9_]{1,60}",str(ex)) else type(ex).__name__
        print("CTLE_MANAGER_ERROR",reason,file=sys.stderr)
        sys.exit(1)
