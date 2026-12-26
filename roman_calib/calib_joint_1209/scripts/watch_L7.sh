#!/bin/bash
# headroom-kill watcher for the L7 chain: kill my job if Jupyter-cgroup headroom (excl. inactive_file) < 3 GB
cd /home/jupyter-kmckinnon/data_bootes/bp3m/roman/calib_joint_1209; CG=/sys/fs/cgroup/system.slice/jupyter-kmckinnon.service
while pgrep -f "run_L7[.]sh" >/dev/null; do
  p=$(pgrep -f "^[^ ]*python -u scripts/j0[89][bc]_[a-z]+[.]py g?test7b?_L" | head -1)
  if [ -n "$p" ]; then h=$(( ($(cat $CG/memory.max)-$(cat $CG/memory.current)+$(awk '/^inactive_file /{print $2}' $CG/memory.stat))/1073741824 ))
    [ $h -lt 3 ] && { kill $p; echo "$(date '+%F %T') KILLED $p headroom $h GB"; }; fi; sleep 15; done
echo "$(date '+%F %T') chain ended"
