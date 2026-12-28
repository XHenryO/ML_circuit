"""Passive Windows side telemetry. Does not issue any requests."""
import argparse,datetime,json,time,sys
from pathlib import Path

EXP=Path(__file__).resolve().parents[1]
BEAT=EXP.parents[1]/".ctle_spectre_v2/heartbeat.json"

def observe(label,seconds):
    prev=None
    t0=time.monotonic()
    with (EXP/"runs"/(label+".jsonl")).open("x",encoding="utf8") as out:
        while time.monotonic()-t0<seconds:
            t=time.monotonic()
            try:
                row=json.loads(BEAT.read_bytes())
                k=(row["worker_instance_id"],row["sequence"])
            except (OSError,ValueError,KeyError):
                k=("gap",0)
                row=None
            if k!=prev:
                prev=k
                line=dict(host_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),observed_s=t-t0,
                          read_s=time.monotonic()-t,heartbeat=row)
                print(json.dumps(line,separators=(",",":")),file=out,flush=True)
                if row:
                    print(round(t-t0,3),row["sequence"],row["state"],row["started"],row["current_job"],flush=True)
            time.sleep(.12)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("label",choices=["live_monitor","terminal_monitor","restart_monitor","boot_monitor","share_monitor"])
    p.add_argument("seconds",type=int)
    a=p.parse_args()
    observe(a.label,a.seconds)
