#!/bin/bash
# HOLD (coordinator 12-10): the auto-launch chain was stopped; this guards the still-running dry_full_1210d python (pid $1):
# records its VmHWM peak (polled every 5 s; VmHWM is a high-water mark) and kills it if cgroup headroom < 3 GB.
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209; CG=/sys/fs/cgroup/system.slice/jupyter-kmckinnon.service; p=$1; peak=0
while kill -0 $p 2>/dev/null; do
  r=$(awk '/VmHWM/{print $2}' /proc/$p/status 2>/dev/null); [ -n "$r" ] && [ "$r" -gt "$peak" ] && peak=$r
  h=$(( ($(cat $CG/memory.max)-$(cat $CG/memory.current)+$(awk '/^inactive_file /{print $2}' $CG/memory.stat))/1073741824 ))
  [ $h -lt 3 ] && { kill $p; echo "$(date '+%F %T') KILLED $p headroom $h GB"; }
  sleep 5; done
echo "$(date '+%F %T') dry_full_1210d ended; peak_VmHWM_GB=$(awk "BEGIN{print $peak/1048576}"); outputs: $(ls out/dry_full_1210d* 2>/dev/null | tr '\n' ' ')"
