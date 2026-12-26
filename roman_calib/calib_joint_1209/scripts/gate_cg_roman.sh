# calib_joint_1209 RAM gate (own copy; coordinator 12-09): host MemAvailable >= 36 + NEED and Jupyter-cgroup headroom
# memory.max - (memory.current - inactive_file) >= NEED + 6 (GB); inactive_file from memory.stat (reclaimed before any OOM kill).
CG=/sys/fs/cgroup/system.slice/jupyter-kmckinnon.service
gate(){ local need=$1; while true; do
  local a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  local inact=$(awk '/^inactive_file /{print $2}' $CG/memory.stat)
  local h=$(( ($(cat $CG/memory.max) - $(cat $CG/memory.current) + inact) / 1073741824 ))
  [ $a -ge $((36+need)) ] && [ $h -ge $((need+6)) ] && break
  echo "[$(date '+%m-%d %H:%M:%S')] gate: host $a GB (need 36+$need), cgroup headroom excl. inactive cache $h GB (need $need+6), waiting"; sleep 120; done; }
