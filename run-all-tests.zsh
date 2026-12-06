#!/bin/zsh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
# Some unit tests import "tests.<module>": run from this tree, not from a folder with its own tests/.
cd "$ROOT"
MAYAPY="/Applications/Autodesk/maya2027/Maya.app/Contents/bin/mayapy"
# Autodesk's analytics client queues every kick/MtoA session; a day of suites grew it to 65 GB of memory
# (6 Dec 2026). Arnold (kick and MtoA in mayapy) honours this switch.
export ARNOLD_ADP_DISABLE="${ARNOLD_ADP_DISABLE:-1}"

echo "=== 1/2 Saf Python Birim Testleri ==="
python3 -m unittest discover -s "$ROOT/tests" -p "test_*.py" -v

if [[ ! -x "$MAYAPY" ]]; then
  echo "UYARI: mayapy bulunamadi: $MAYAPY"
  exit 1
fi
# mayapy applies the Moldavite.mod of MAYA_APP_DIR (default: the user's preferences), which sets
# SILICA_CYCLES_DIR and the Hydra plug-in path. If that module loads another Moldavite (the stable
# release, another worktree), this run would test that one's Cycles, not this tree's.
prefs="${MAYA_APP_DIR:-$HOME/Library/Preferences/Autodesk/maya}"
loaded="$(sed -n '1s/^+ MAYAVERSION:2027 Moldavite 1.0 //p' "$prefs/2027/modules/Moldavite.mod" 2>/dev/null || true)"
if [[ -n "$loaded" && "$loaded" != "$ROOT" ]]; then
  echo "HATA: $prefs/2027/modules/Moldavite.mod bu agaci degil baska bir Moldavite'yi yukluyor: $loaded" >&2
  echo "      Bu agaci sinamak icin MAYA_APP_DIR'i bu agaca isaret eden bir ayar kopyasina verin." >&2
  exit 1
fi
# mayapy applies the module's variables only once maya.standalone starts: a test that looks for the
# Cycles build before that (verify_cycles_viewport_registration) would fall back to ~/silica-build/cycles.
# Take the module's build unless the caller named one.
if [[ -z "${SILICA_CYCLES_DIR:-}" ]]; then
  module_cycles="$(sed -n 's/^SILICA_CYCLES_DIR = //p' "$prefs/2027/modules/Moldavite.mod" 2>/dev/null | head -1 || true)"
  if [[ -n "$module_cycles" ]]; then
    export SILICA_CYCLES_DIR="$module_cycles"
  fi
fi

echo ""
echo "=== 2/2 Canli Maya 2027 + Cycles Testleri ==="
# Several mayapy tests run at once (SILICA_SUITE_JOBS, default 4; 1 runs them one by one in this
# order); six at once on a 36 GB M4 Max sometimes ran out of Metal memory in Cycles renders. Each
# writes its own log; a failure prints its log and the suite runs the remaining tests.
# SILICA_SUITE_FAIL_FAST=1 stops starting new tests after the first failure.
live_tests=(
  "$ROOT/tests/verify_paket7.py"
  "$ROOT/tests/verify_paket8.py"
  "$ROOT/tests/verify_paket9.py"
  "$ROOT/tests/verify_glow_postfx.py"
  "$ROOT/tests/verify_paket10.py"
  "$ROOT/tests/verify_paket11.py"
  "$ROOT/tests/verify_paket12.py"
  "$ROOT/tests/verify_output_compression.py"
  "$ROOT/tests/verify_point_instancer.py"
  "$ROOT/tests/verify_cryptomatte_instances_curves.py"
  "$ROOT/tests/verify_production_stress.py"
  "$ROOT/tests/verify_layered_and_checkpoint.py"
  "$ROOT/tests/verify_v12_v13.py"
  "$ROOT/tests/verify_native_motion_blur.py"
  "$ROOT/tests/verify_denoise_and_light_groups.py"
  "$ROOT/tests/verify_aces_ocio.py"
  "$ROOT/tests/verify_display_rendering_space.py"
  "$ROOT/tests/verify_light_units_migration.py"
  "$ROOT/tests/verify_library_presets.py"
  "$ROOT/tests/verify_cycles_curve_shape.py"
  "$ROOT/tests/verify_cycles_hair.py"
  "$ROOT/tests/verify_cycles_volume.py"
  "$ROOT/tests/verify_ai_mesh_light.py"
  "$ROOT/tests/verify_cycles_final_frame.py"
  "$ROOT/tests/verify_cycles_denoise_quality.py"
  "$ROOT/tests/verify_cycles_motion_blur.py"
  "$ROOT/tests/verify_cycles_motion_vectors.py"
  "$ROOT/tests/verify_cycles_film_fit.py"
  "$ROOT/tests/verify_cycles_camera_scale.py"
  "$ROOT/tests/verify_cycles_object_flags.py"
  "$ROOT/tests/verify_cycles_usd_implicit.py"
  "$ROOT/tests/verify_cycles_animated_proxy.py"
  "$ROOT/tests/verify_cycles_mesh_normals.py"
  "$ROOT/tests/verify_cycles_perface_materials.py"
  "$ROOT/tests/verify_cycles_displacement.py"
  "$ROOT/tests/verify_cycles_subsurface.py"
  "$ROOT/tests/verify_cycles_coat.py"
  "$ROOT/tests/verify_cycles_sheen.py"
  "$ROOT/tests/verify_cycles_textured_layers.py"
  "$ROOT/tests/verify_cycles_transmission.py"
  "$ROOT/tests/verify_cycles_bump.py"
  "$ROOT/tests/verify_cycles_material_warnings.py"
  "$ROOT/tests/verify_mayausd_material_names.py"
  "$ROOT/tests/verify_procedural_bake.py"
  "$ROOT/tests/verify_materials_convert.py"
  "$ROOT/tests/verify_legacy_shaders_arnold.py"
  "$ROOT/tests/verify_cycles_arnold_settings.py"
  "$ROOT/tests/verify_cycles_unlit.py"
  "$ROOT/tests/verify_cycles_creases.py"
  "$ROOT/tests/verify_cycles_smooth_preview.py"
  "$ROOT/tests/verify_cycles_subdivision_rules.py"
  "$ROOT/tests/verify_cycles_scene_warnings.py"
  "$ROOT/tests/verify_cycles_light_linking.py"
  "$ROOT/tests/verify_cycles_shadow_linking.py"
  "$ROOT/tests/verify_cycles_merge_paths.py"
  "$ROOT/tests/verify_cycles_texture_file.py"
  "$ROOT/tests/verify_file_alpha.py"
  "$ROOT/tests/verify_cycles_texture_edges.py"
  "$ROOT/tests/verify_cycles_texture_colorspaces.py"
  "$ROOT/tests/verify_cycles_lights_colorspace.py"
  "$ROOT/tests/verify_cycles_physical_sky.py"
  "$ROOT/tests/verify_physical_sky_rig.py"
  "$ROOT/tests/verify_cycles_texture_utility.py"
  "$ROOT/tests/verify_cycles_texture_procedural.py"
  "$ROOT/tests/verify_transparent_stills.py"
  "$ROOT/tests/verify_cycles_light_export.py"
  "$ROOT/tests/verify_light_filters.py"
  "$ROOT/tests/verify_cycles_diffuse_roughness.py"
  "$ROOT/tests/verify_cycles_silica_dome.py"
  "$ROOT/tests/verify_cycles_engine_choice.py"
  "$ROOT/tests/verify_cycles_ipr_session.py"
  "$ROOT/tests/verify_cycles_viewport_registration.py"
  "$ROOT/tests/verify_silica_mayahydra.py"
  "$ROOT/tests/verify_cycles_golden.py"
)
python3 "$ROOT/tests/live_suite.py" --mayapy "$MAYAPY" \
  --solo verify_cycles_ipr_session.py \
  "${live_tests[@]}"

echo ""
echo "TUM TESTLER BASARIYLA TAMAMLANDI!"
