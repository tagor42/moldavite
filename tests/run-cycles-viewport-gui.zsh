#!/bin/zsh
# Cycles viewport V1 check in a separate GUI Maya (tests/gui_cycles_viewport.py), then the analysis
# (tests/analyze_cycles_viewport.py). Uses the installed Moldavite.mod: run install-maya-module.zsh
# first; nothing here sets the Hydra plugin path, so the run also checks the module.
#
#   zsh tests/run-cycles-viewport-gui.zsh OUT_DIR
#
# Each pass is one Maya process ("label:steps:mtoa"); default: with MtoA (all steps) and without
# MtoA (look, lights, dome, camera, curves, objects and motion, where Moldavite writes light exposure to its own "exposure" attribute).
#   SILICA_VP_PASSES   e.g. "mtoa:dome:1 nomtoa:dome:0" for just the HDRI dome
#                      "proxylinks:proxylinks:0" for the live USD proxy light-link edit
#   SILICA_VP_LIMIT    seconds before a pass is killed (default 1500)
#   SILICA_VP_SINGLE   1: the old default, one Maya process per mode (the default splits each mode in three)
#   SILICA_VP_HANG     seconds without a new event in events.jsonl before a pass counts as hung:
#                      every thread's stack goes to hang-sample.txt and the pass is killed (default 600;
#                      the longest quiet stretch is a first Metal kernel compile after a build, ~4 min)
#   SILICA_VP_SPP      samples (default 64)
#   SILICA_VP_MIN_FREE_GB   free space required on the OUT_DIR volume (default 15, decimal GB)
#   SILICA_VP_ICON_CASES   for an opt-in icons pass, comma separated
#                         default: fresh,after_new,after_open,open_saved_vp2,open_saved_cycles,build_with_icons,after_final_render,maya_reset,raw_switch
#   SILICA_VP_ICON_EXTRA_LIGHTS   light kinds added to the icons scene, e.g. areaLight,directionalLight
#   SILICA_VIEWPORT_EVENT_REDRAW=0   MayaHydra's 0.1 s redraw timer only (Moldavite's redraw on each new
#                      Cycles image off), to measure against it
# Maya opens a window for each pass and exits by itself (os._exit: its preferences are not saved).
set -uo pipefail

here=${0:A:h}
project=${here:h}
out=${1:?usage: run-cycles-viewport-gui.zsh OUT_DIR}
# Default: each mode in three Maya processes. On this Mac (macOS 27.2, 24-25 Nov 2026) Maya leaks threads
# parked in -[NSAnimation _runBlocking] (32 after 90 s idle); a ~14 min pass filled GCD's
# user-interactive pool (71) and the next VP2 texture upload deadlocked the main thread
# (glgProcessPixelsWithProcessor -> _dispatch_group_wait). SILICA_VP_SINGLE=1: one process per mode.
single="mtoa:wiring,rslayout,look,lights,dome,camera,curves,objects,motion,open,displaced,latency:1 nomtoa:look,lights,dome,camera,curves,objects,motion,open,displaced,griddepth:0"
# Measured 25 Nov 2026 (two processes per mode): every Maya starts with 34 parked threads; look, lights,
# camera and curves add ~28 (ending at 61-62), the other steps ~10. Three processes per mode keep each
# well under the ~70 where the pool ran out.
split="mtoa1:wiring,rslayout,look:1 mtoa2:lights,camera,curves:1 mtoa3:objects,motion,open,displaced,latency,dome:1 nomtoa1:look,griddepth:0 nomtoa2:lights,camera,curves:0 nomtoa3:objects,motion,open,displaced,dome:0"
[[ "${SILICA_VP_SINGLE:-0}" == 1 ]] && default_passes=$single || default_passes=$split
passes=(${=SILICA_VP_PASSES:-$default_passes})
limit=${SILICA_VP_LIMIT:-1500}
hang=${SILICA_VP_HANG:-600}
maya_bin=/Applications/Autodesk/maya2027/Maya.app/Contents/MacOS/Maya
mod="${MAYA_APP_DIR:-$HOME/Library/Preferences/Autodesk/maya}/2027/modules/Moldavite.mod"

# Check the output volume before creating anything, even when OUT_DIR's parents do not exist yet.
out_parent=$out
[[ "$out_parent" == /* ]] || out_parent="$PWD/$out_parent"
while [[ ! -d "$out_parent" ]]; do
  out_parent=${out_parent:h}
done
if ! free_kib=$(df -k "$out_parent" | awk 'NR == 2 && $4 ~ /^[0-9]+$/ { print $4 }') || [[ -z "$free_kib" ]]; then
  echo "run-cycles-viewport-gui: could not determine free space on the volume holding $out" >&2
  exit 1
fi
if ! LC_ALL=C awk -v free_kib="$free_kib" -v required="${SILICA_VP_MIN_FREE_GB:-15}" '
  BEGIN {
    if (required !~ /^[0-9]+([.][0-9]+)?$/) {
      print "run-cycles-viewport-gui: SILICA_VP_MIN_FREE_GB must be a nonnegative number"
      exit 1
    }
    free_gb = free_kib * 1024 / 1000000000
    if (free_gb < required + 0) {
      printf "run-cycles-viewport-gui: %.2f GB free, %s GB required (PFM snapshots use about 5 GB per mode)\n", free_gb, required
      exit 1
    }
  }' >&2; then
  exit 1
fi

if ! grep -q "^MAYA_PXR_PLUGINPATH_NAME += .*/install-maya/hydra" "$mod" 2>/dev/null; then
  echo "run-cycles-viewport-gui: $mod has no Cycles Hydra path; run install-maya-module.zsh" >&2
  exit 1
fi
if pgrep -f "Maya.app/Contents/MacOS/Maya" >/dev/null; then
  echo "run-cycles-viewport-gui: another Maya is running; close it first (the check measures timings)" >&2
  exit 1
fi
# While the display sleeps Viewport 2.0 gets no GPU memory ("insufficient memory (0 MB)") and the Hydra
# viewports draw nothing (25 Nov 2026); each Maya below also keeps the display awake (caffeinate -d -i).
if python3 -c 'import ctypes, sys
g = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
g.CGMainDisplayID.restype = ctypes.c_uint32
g.CGDisplayIsAsleep.argtypes = [ctypes.c_uint32]
g.CGDisplayIsAsleep.restype = ctypes.c_uint32
sys.exit(0 if g.CGDisplayIsAsleep(g.CGMainDisplayID()) else 1)'; then
  echo "run-cycles-viewport-gui: the display is asleep; wake it and run again (the viewport draws nothing)" >&2
  exit 1
fi
if [[ -d "$out" && -n "$(ls -A "$out")" ]]; then
  echo "run-cycles-viewport-gui: $out is not empty" >&2
  exit 1
fi

nsanimation_count() {  # PID WHEN: one 1 s sample, threads in -[NSAnimation _runBlocking]
  sample $1 1 -file "$dir/nsanimation-$2.txt" >/dev/null 2>&1
  local n=$(awk '/Thread_[0-9]+/{t=$0} /NSAnimation _runBlocking/{print t}' "$dir/nsanimation-$2.txt" 2>/dev/null | sort -u | wc -l | tr -d ' ')
  echo "$2 $n" >> "$dir/nsanimation.txt"
  echo "$label: NSAnimation threads at $2: $n" | tee -a "$dir/maya.log"
}

drop_snapshots() {  # a killed pass never reaches finish(), which deletes its PFM snapshots (~5 GB)
  rm -f "$dir"/snapshots/*.pfm 2>/dev/null
}

labels=()
for spec in $passes; do
  parts=(${(s.:.)spec})
  label=$parts[1]
  dir="$out/$label"
  labels+=("$dir")
  mkdir -p "$dir/snapshots"
  env SILICA_VP_OUT="$dir" SILICA_VP_STEPS="$parts[2]" SILICA_VP_MTOA="${parts[3]:-0}" \
      SILICA_VP_PROJECT="$project" SILICA_VP_SPP="${SILICA_VP_SPP:-64}" \
      CYCLES_HYDRA_SNAPSHOT_DIR="$dir/snapshots" CYCLES_HYDRA_TIMING_LOG="$dir/timing.jsonl" \
      MAYA_DISABLE_CIP=1 MAYA_DISABLE_CER=1 \
      "$maya_bin" -command "python(\"exec(open(\\\"$here/gui_cycles_viewport.py\\\").read())\")" \
      > "$dir/maya.log" 2>&1 &
  pid=$!
  caffeinate -d -i -w $pid &  # the display and the system stay awake while this Maya runs
  # Maya's CPU time (all threads) every 0.2 s; analyze_cycles_viewport.py puts it against the edits.
  ( while kill -0 $pid 2>/dev/null; do
      print -r -- "$(date +%s.%N | cut -c1-14) $(ps -o time= -p $pid 2>/dev/null)"
      sleep 0.2
    done ) > "$dir/cpu.log" 2>/dev/null &
  cpu_sampler=$!
  sampled=0
  anim_start=0; anim_end=0
  for (( waited = 0; waited < limit; waited++ )); do
    kill -0 $pid 2>/dev/null || break
    # A crash: Arnold's handler prints this and Maya's crash dialog keeps the process alive, so
    # take every thread's stack (the faulting one sits just above _sigtramp) and stop the pass.
    if (( ! sampled )) && grep -q "signal caught: SIG" "$dir/maya.log" 2>/dev/null; then
      sampled=1
      sleep 2
      sample $pid 3 -file "$dir/crash-sample.txt" >/dev/null 2>&1
      echo "$label: crashed; thread stacks in $dir/crash-sample.txt" | tee -a "$dir/maya.log"
      kill -KILL $pid 2>/dev/null
      drop_snapshots
      break
    fi
    # A hang: the step generator runs on Maya's main thread and logs every few seconds (a converge
    # wait times out after 90 s), so a long silence with Maya alive means the main thread is blocked
    # (24 Nov 2026: 847 s, Maya idle). Take every thread's stack before stopping the pass.
    if (( ! sampled )) && [[ -f "$dir/events.jsonl" ]]; then
      quiet=$(( $(date +%s) - $(stat -f %m "$dir/events.jsonl") ))
      if (( quiet > hang )); then
        sampled=1
        sample $pid 5 -file "$dir/hang-sample.txt" >/dev/null 2>&1
        # Cycles' render driver / helper processes Maya started (the IPR driver, preview sessions).
        for helper in $(pgrep -f "silica-cycles-render|silica_oidn.py" 2>/dev/null); do
          sample $helper 3 -file "$dir/hang-sample-$helper.txt" >/dev/null 2>&1
          ps -o pid=,ppid=,etime=,command= -p $helper >> "$dir/hang-helpers.txt" 2>/dev/null
        done
        [[ -f "$dir/timing.jsonl" ]] && tail -40 "$dir/timing.jsonl" > "$dir/hang-timing-tail.jsonl"
        tail -20 "$dir/events.jsonl" > "$dir/hang-events-tail.jsonl"
        echo "$label: no event for ${quiet}s (hung); thread stacks in $dir/hang-sample*.txt" | tee -a "$dir/maya.log"
        kill -KILL $pid 2>/dev/null
        drop_snapshots
        break
      fi
    fi
    # Count the threads parked in -[NSAnimation _runBlocking] once Maya is up and again just before it
    # quits (the step script logs "ending" and waits 3 s), so every run shows whether the leak is there.
    if (( ! anim_start )) && grep -q '"event": "start"' "$dir/events.jsonl" 2>/dev/null; then
      anim_start=1; nsanimation_count $pid start
    fi
    if (( ! anim_end )) && grep -q '"event": "ending"' "$dir/events.jsonl" 2>/dev/null; then
      anim_end=1; nsanimation_count $pid end
    fi
    sleep 1
  done
  if kill -0 $pid 2>/dev/null; then
    kill -KILL $pid
    drop_snapshots
    echo "$label: killed after ${limit}s" | tee -a "$dir/maya.log"
  fi
  wait $pid
  rc=$?  # not "status": read-only in zsh
  kill $cpu_sampler 2>/dev/null
  echo "$label: exit $rc after ${waited}s" | tee -a "$dir/maya.log"
done

python3 "$here/analyze_cycles_viewport.py" "${labels[@]}"
