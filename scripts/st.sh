#!/usr/bin/env bash
# Compact one-screen status of every run.   ! scripts/st.sh
# State comes from metrics.csv mtime, not pids: pidfiles record only the algo
# name, so seed 0 and seed 1 of the same arm are indistinguishable there.
set -u; cd "$(dirname "$0")/.."
python3 - <<'PY'
import csv, os, time
RUNS=[("qmix","obs_ladderB/qmix/qmix_n6_s0",6),("oracle s0","obs_ladderB/oracle/oracle_n6_s0",6),
 ("uniform_s s0","obs_ladderB/uniform_s/uniform_s_n6_s0",6),("full s0","obs_ladderB/full/full_n6_s0",6),
 ("oracle_sa s0","sa_ladder/oracle_sa/oracle_sa_n6_s0",6),("uniform_sa s0","sa_ladder/uniform_s_sa/uniform_s_sa_n6_s0",6),
 ("full_sa s0","sa_ladder/full_sa/full_sa_n6_s0",6),("oracle s1","seed_ladder/oracle/oracle_n6_s1",3),
 ("oracle s2","seed_ladder/oracle/oracle_n6_s2",3),("uniform_s s1","seed_ladder/uniform_s/uniform_s_n6_s1",3),
 ("uniform_s s2","seed_ladder/uniform_s/uniform_s_n6_s2",3),("detached","dose_ladder/detached/detached_n6_s0",3)]
paused=0
for root,_,fs in os.walk("experiments"):
    for f in fs:
        if f.startswith(".pids"):
            for ln in open(os.path.join(root,f)):
                q=ln.split()
                if len(q)==2 and os.path.exists(f"/proc/{q[1]}"):
                    try:
                        if open(f"/proc/{q[1]}/stat").read().split()[2]=="T": paused+=1
                    except Exception: pass
now=time.time()
print(f"{'run':<15}{'step':>11}{'tgt':>5}{'del':>7}  state")
for n,p,t in RUNS:
    f=f"experiments/{p}/metrics.csv"
    if not os.path.exists(f):
        print(f"{n:<15}{'-':>11}{t:>4}M{'-':>7}  not started"); continue
    r=[x for x in csv.DictReader(open(f)) if x["env_step"]]
    s=int(float(r[-1]["env_step"])); d=[float(x["packages_delivered"]) for x in r[-8:]]
    age=now-os.path.getmtime(f)
    st="done" if s>=t*1_000_000-60_000 else ("RUNNING" if age<400 else f"idle {age/3600:.1f}h")
    print(f"{n:<15}{s:>11,}{t:>4}M{sum(d)/len(d):>7.2f}  {st}")
if paused: print(f"\n!! {paused} process(es) PAUSED -- scripts/allctl.sh continue")
PY
w=$(for p in $(cat experiments/.watcher_pid 2>/dev/null); do [ -d "/proc/$p" ] && printf '%s ' "$p"; done)
echo "queued: ${w:-none}"
free -m | awk '/^Mem:/{printf "RAM %.1f/%.1f GB  ",$3/1024,$2/1024}'; uptime | sed 's/.*load/load/'
