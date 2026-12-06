"""Run Moldavite's batch final-frame, sequence and Auto-IPR paths on a disposable Maya scene copy.

mayapy tests/production_scene_check.py SCENE.ma|mb OUT_DIR [--camera CAM] [--frames A-B] [--maya-gui PATH]
    [--width W] [--spp N] [--device cpu|metal] [--arnold] [--stage-timeout SECONDS]

The stills use the scene's current time. Each stage has a fresh process and its own log.
Check the stage statuses and findings in the report. An unstaged scene is refused with exit status 1.
"""

from __future__ import annotations

import argparse
import fnmatch
import glob
import hashlib
import json
import math
import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections import Counter
from contextlib import ExitStack
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_WHITELIST = PROJECT / 'tests' / 'corpus' / 'known_differences.json'
CATEGORIES = ('crash', 'wrong image', 'missing feature', 'slow', 'warning')
AREAS = {
    'inventory': 'Maya scene loading / cycles_render.scene_warnings',
    'final': 'silica_maya.render_frame / cycles_render.render_cycles_exr',
    'structure': 'cycles_render.export_stage / MtoA structural parity',
    'aovs': 'cycles_render.supported_aovs / silica_maya.finish_single_frame',
    'sequence_shelf': 'silica_maya.render_sequence_from_settings / silica-render-queue.py',
    'sequence': 'silica_maya.render_sequence / silica_sequence.run_frame',
    'ipr': 'cycles_render.prepare_cycles_job / cycles_preview.CyclesPreviewSession',
    'arnold': 'MtoA export / arnold_reference.render_ass',
    'images': 'OpenImageIO diagnostics',
    'contact_sheet': 'oiiotool contact sheet',
}
WARNING_LINE = re.compile(r'\bwarn(?:ing)?s?\b|\[Moldavite\] Cycles:', re.IGNORECASE)
SEQUENCES = ('sequence_shelf', 'sequence')
MAGENTA_THRESHOLD = 0.001  # 0.1 % of pixels
LIGHT_POSITION_TOLERANCE_RATIO = 0.01  # 1 % of scene bounding-box diagonal
ASS_SHAPE_TYPES = frozenset((
    'polymesh', 'curves', 'points', 'volume', 'procedural', 'ginstance', 'instancer',
    'xgenProcedural', 'alembic', 'usd', 'bifrost_graph',
    'sphere', 'box', 'cylinder', 'cone', 'disk', 'plane', 'implicit',
))
ASS_LIGHT_TYPES = frozenset((
    'point_light', 'quad_light', 'spot_light', 'distant_light',
    'skydome_light', 'mesh_light', 'disk_light', 'cylinder_light',
    'photometric_light',
))
USD_GPRIM_TYPES = frozenset((
    'Mesh', 'BasisCurves', 'NurbsCurves', 'Curves', 'Points', 'Volume',
    'Sphere', 'Cube', 'Cone', 'Cylinder', 'Capsule', 'Plane',
))
USD_LIGHT_TYPES = frozenset((
    'DiskLight', 'DistantLight', 'DomeLight', 'RectLight', 'SphereLight', 'CylinderLight',
))
_INFINITE_LIGHT_TYPES = frozenset(('DomeLight', 'skydome_light'))
_UNSUPPORTED_SHADER_PREFIXES = (
    'mia_', 'mib_', 'misss_', 'mi_', 'mentalray', 'dgs_', 'dielectric_',
    'VRay', 'Redshift', 'Octane', 'Pxr', 'MaterialX',
)


def within(path, folder):
    """Check resolved paths, including case aliases on case-insensitive volumes."""
    return path.is_relative_to(folder) or (folder.exists() and any(
        parent.exists() and parent.samefile(folder) for parent in (path, *path.parents)))


def checked_paths(scene, out_dir):
    """Check both the supplied scene folder and the real one before creating anything."""
    supplied = Path(scene).expanduser().absolute()
    source = supplied.resolve(strict=True)
    if source.suffix.lower() not in ('.ma', '.mb') or not source.is_file():
        raise ValueError(f'Expected a Maya .ma or .mb file: {supplied}')
    out = Path(out_dir).expanduser().resolve()
    if any(out.is_relative_to(folder) for folder in (supplied.parent.resolve(), source.parent)):
        raise ValueError(f'OUT_DIR must be outside the scene folder: {out}')
    if within(out, (Path.home() / 'Documents').resolve()):
        raise ValueError(f'OUT_DIR must be outside Documents: {out}')
    for name in ('scene', 'work'):
        path = out / name
        if path.is_symlink() or (path.exists() and not path.is_dir()):
            raise ValueError(f'Expected a real directory for {path}')
    # Workspace rules and caches can direct native Maya writes. Only use an empty workspace.
    work = out / 'work'
    if work.exists() and any(work.iterdir()):
        raise ValueError(f'Expected an empty workspace directory: {work}')
    return source, out


def atomic_text(path, text):
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
        staged = Path(stream.name)
        try:
            stream.write(text)
            stream.close()
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


def write_json(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n')


def rank_findings(findings):
    return sorted(findings, key=lambda item: (CATEGORIES.index(item['category']), -item.get('impact', 1)))


def finding(category, title, evidence, area, impact=1, *, priority=None, kind=None, dag_path=None):
    item = dict(category=category, title=title, evidence=evidence, area=area, impact=impact)
    if priority is not None:
        item['priority'] = priority
    if kind is not None:
        item['kind'] = kind
    if dag_path is not None:
        item['dag_path'] = dag_path
    return item


def write_report(out, report):
    report = {**report, 'findings': rank_findings(report['findings'])}
    counts = Counter(item['category'] for item in report['findings'])
    lines = ['# Moldavite production scene check', '', f"Scene `{report['scene']}`", '']
    details = report['stages'].get('final', {}).get('render', {})
    if details:
        lines += [f"Cycles {details['device']} · `{details['camera']}` at frame {details['frame']} · "
                  f"{details['width']} × {details['height']} · {details['spp']} spp", '']
    lines += ['| Stage | Status | Wall time |', '| --- | --- | --- |']
    for name, stage in report['stages'].items():
        seconds = stage.get('render_wall_seconds', stage.get('wall_seconds'))
        duration = f'{seconds:.2f} s' if seconds is not None else '—'
        lines.append(f"| {name.replace('_', ' ')} | {stage['status']} | {duration} |")
    for name in SEQUENCES:
        stage = report['stages'].get(name, {})
        if 'frame_range' not in stage:
            continue
        start, end, step = stage['frame_range']
        motion = stage['settings']
        lines += ['', f"{name.replace('_', ' ').capitalize()} · {start}–{end} by {step} "
                  f"({stage['frame_range_source']}) · motion blur {'on' if motion['enable_motion_blur'] else 'off'} "
                  f"· saved shutter {motion['shutter']:g}, effective {motion['effective_shutter']:g} frames."]
        if 'queue_wall_seconds' in stage:
            lines.append(f"GUI export through queue launch {stage['export_seconds']:.2f} s · "
                         f"queue wall {stage['queue_wall_seconds']:.2f} s.")
        for key, label in (('export_peak_rss_bytes', stage['export_process']),
                           ('driver_peak_rss_bytes', 'Cycles driver'), ('queue_peak_rss_bytes', 'queue worker')):
            if (peak := stage.get(key)) is not None:
                lines.append(f'Peak {label} RSS {peak / 1024 ** 2:.1f} MiB.')
        if (blur := stage.get('deformation_blur')) and motion['effective_shutter'] > 0:
            lines.append(f"Deformation evidence across {len(blur['frames_probed'])} frames · "
                         f"{blur['meshes_probed']} mesh/frame probes · "
                         f"{blur['meshes_with_shutter_samples']} with all three shutter samples · "
                         f"{blur['meshes_with_point_motion']} with changing points.")
    ipr_stage = report['stages'].get('ipr', {})
    passes = ipr_stage.get('passes', [])
    if passes:
        lines += ['', 'Auto-IPR per-image timing']
        for item in passes:
            for phase in ('fast', 'refine'):
                timings = item.get(phase, {})
                if 'image_seconds' in timings:
                    lines.append(f"- {item['edit']}, {phase} · export {timings['export_seconds']:.2f} s · "
                                 f"render {timings['render_seconds']:.2f} s · image {timings['image_seconds']:.2f} s")
        if (peak := ipr_stage.get('preview_peak_rss_bytes')) is not None:
            lines.append(f'Sampled peak preview process RSS {peak / 1024 ** 2:.1f} MiB.')
    struct_stage = report['stages'].get('structure', {})
    if 'structure_summary' in struct_stage:
        summary = struct_stage['structure_summary']
        lines += ['', f"Structure parity · Moldavite {summary['silica_shapes']} shapes / {summary['silica_lights']} lights · "
                  f"MtoA {summary['mtoa_shapes']} shapes / {summary['mtoa_lights']} lights · "
                  f"P1 {summary['p1_count']} · P2 {summary['p2_count']} · known {summary['known_count']}."]
    arnold_stage_data = report['stages'].get('arnold', {})
    if 'render_seconds' in arnold_stage_data:
        lines += ['', f"Arnold AA {arnold_stage_data['arnold_aa']} ({arnold_stage_data['arnold_nominal_spp']} nominal spp) · "
                  f"export {arnold_stage_data['export_seconds']:.2f} s · render {arnold_stage_data['render_seconds']:.2f} s · "
                  'scene-linear EXR comparison.']
    elif arnold_stage_data.get('cached'):
        lines += ['', f"Arnold reference reused from cache ({arnold_stage_data.get('cache_key', '')[:12]})."]
    if (character := report.get('character_inventory')) is not None:
        frame_range = character.get('animation', {}).get('frame_range') or []
        types = Counter(item['shader_type'] for item in character.get('shading_groups', [])
                        if item.get('shader_type') and item.get('members'))
        textures = character.get('file_textures', [])
        lines += ['', '## Character inventory', '',
                  f"{len(character.get('joints', []))} joints · {len(character.get('skin_clusters', []))} skin clusters · "
                  f"{len(character.get('blend_shapes', []))} blend shapes · {len(character.get('meshes', []))} meshes · "
                  f"{sum(item.get('triangles', 0) for item in character.get('meshes', [])):,} triangles", '']
        if frame_range:
            lines.append(f'Animation frames {frame_range[0]:g}–{frame_range[-1]:g}.')
        if types:
            lines.append('Assigned shader types · ' + ' · '.join(f'{kind} ({count})' for kind, count in sorted(types.items())))
        lines.append(f'{len(textures)} file textures · {sum(not item.get("exists") for item in textures)} unresolved · '
                     f'{len(character.get("external_texture_paths", []))} outside scratch.')
        if key := character.get('render_scene', {}).get('lighting', {}).get('key'):
            lines.append(f"Key intensity {key['intensity']:.3g} · exposure {key['exposure_stops']:g} stops · "
                         f"area {key['area_cm2']:.3g} cm² · estimated share {key['estimated_key_share']:.0%}.")
    comparison = report['stages'].get('images', {}).get('arnold_comparison')
    if comparison:
        lines += ['', f"Arnold look check · Cycles/Arnold RGB {comparison['mean_rgb_ratio']} · "
                  f"luminance correlation {comparison['structure_correlation']}"]
    sheet = report['stages'].get('contact_sheet', {})
    if sheet.get('contact_sheet'):
        lines += ['', '[Contact sheet](contact_sheet.png)']
        if sheet.get('labels') and sheet.get('labels_burned') is False:
            lines += ['', 'Tiles, left to right and top to bottom: ' + ' · '.join(sheet['labels'])]
    known = struct_stage.get('known_differences') or []
    if known:
        lines += ['', '## Known differences', '']
        for item in known:
            lines.append(f"- **known** ({item['kind']}) `{item['dag_path'] or '*'}` — {item['reason']} ({item['title']})")
    lines += ['', '## Ranked findings', '']
    if counts:
        lines += [', '.join(f'{count} {category}' for category, count in counts.items()) + '.', '']
    for i, item in enumerate(report['findings'], 1):
        badge = f"[{item['priority']}] " if item.get('priority') else ''
        lines += [f"{i}. {badge}**{item['category']}** — {item['title']}",
                  f"   {item['evidence'].replace(chr(10), ' ')}  ", f"   Area `{item['area']}`"]
    if not counts:
        lines.append('No findings recorded.')
    lines += ['', 'See report.json for paths, image statistics, logs and tracebacks.', '']
    write_json(out / 'report.json', report)
    atomic_text(out / 'report.md', '\n'.join(lines))


def record(folder, **fields):
    # Closing each event preserves completed frames and partial evidence if the worker dies.
    with (folder / 'events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(fields, ensure_ascii=False, allow_nan=False) + '\n')


def collect_events(folder):
    result, frames, drivers, findings = {}, {}, {}, []
    events = folder / 'events.jsonl'
    if events.is_file():
        for line in events.read_text(encoding='utf-8', errors='replace').splitlines():
            try:
                entry = json.loads(line)
            except ValueError:  # the last event can be incomplete when a process is killed
                continue
            if 'frame_event' in entry:
                frame = entry['frame_event']
                frames.setdefault(frame['frame'], {}).update(frame)
            elif 'driver_event' in entry:
                driver = entry['driver_event']
                drivers.setdefault(driver['id'], {}).update(driver)
            elif 'finding' in entry:
                findings.append(entry['finding'])
            elif 'image_stat' in entry:
                result.setdefault('image_stats', {}).update(entry['image_stat'])
            else:
                result.update(entry)
    if frames:
        result['frames'] = list(frames.values())
    if drivers:
        result['drivers'] = list(drivers.values())
    return result, findings


def ascii_requirements(path):
    """Read Maya ASCII requires commands, which may include multiline node-type flags."""
    required, saved, pending = {}, None, ''
    with path.open(encoding='utf-8', errors='replace') as stream:
        for line in stream:
            line = line.strip()
            header = re.match(r'//Maya ASCII (\S+) scene', line)
            if header:
                saved = header[1]
            if not pending and line.startswith(('createNode ', 'select ', 'setAttr ')):
                break
            if pending or line.startswith('requires '):
                pending += ' ' + line
                if pending.endswith(';'):
                    tokens = re.findall(r'"((?:[^"\\]|\\.)*)"|([^\s;]+)', pending)
                    words = [quoted or bare for quoted, bare in tokens]
                    if len(words) >= 3:
                        name, version = words[-2:]
                        if name == 'maya':
                            saved = version
                        else:
                            required[name] = version
                    pending = ''
    return saved, required


def optional_query(query, fallback=None):
    try:
        return query()
    except (RuntimeError, TypeError, ValueError):
        return fallback


def scene_plugins(cmds, path):
    saved, required = ascii_requirements(path) if path.suffix.lower() == '.ma' else (None, {})
    used = optional_query(lambda: cmds.pluginInfo(q=True, pluginsInUse=True), ()) or ()
    # pluginInfo returns plugin/version pairs. unknownPlugin also sees unloaded requirements.
    for name, version in zip(used[::2], used[1::2]):
        required.setdefault(name, version)
    scene_requires = optional_query(lambda: cmds.file(q=True, requires=True))
    for name in scene_requires if isinstance(scene_requires, (tuple, list)) else ():
        if name != 'maya':
            required.setdefault(name, None)
    unknown = set(cmds.unknownPlugin(q=True, list=True) or [])
    for name in unknown:
        required[name] = required.get(name) or optional_query(lambda: cmds.unknownPlugin(name, q=True, version=True))
    plugins = []
    for name, version in sorted(required.items()):
        loaded = bool(optional_query(lambda: cmds.pluginInfo(name, q=True, loaded=True)))
        plugins.append({'name': name, 'required_version': version, 'loaded': loaded,
                        'missing': name in unknown or not loaded,
                        'loaded_version': optional_query(lambda: cmds.pluginInfo(name, q=True, version=True)) if loaded else None})
    product = cmds.fileInfo('product', q=True) or []
    version = cmds.fileInfo('version', q=True) or []
    return {'saved_maya_version': saved or next(iter(version), None), 'saved_maya_product': next(iter(product), None),
            'running_maya_version': cmds.about(version=True), 'required_plugins': plugins}


def texture_matches(path):
    if path.name.startswith('._'):
        return []
    if path.is_file():
        return [path]
    pattern = glob.escape(str(path))
    for token, wildcard in ((r'<udim>', '[0-9]' * 4), (r'<uvtile>', 'u[0-9]*_v[0-9]*'),
                            (r'<u>|<v>', '[0-9]*'), (r'<f>|#+', '[0-9]*')):
        pattern = re.sub(token, wildcard, pattern, flags=re.IGNORECASE)
    if pattern == glob.escape(str(path)):
        return []
    return sorted(Path(match) for match in glob.iglob(pattern) if Path(match).is_file() and not Path(match).name.startswith('._'))


class UnstagedTextures(ValueError):
    pass


class TexturePaths:
    def __init__(self, cmds, source):
        self.cmds = cmds
        self.source = source
        self.project = next((parent for parent in source.parents if (parent / 'workspace.mel').is_file()),
                            source.parent)
        workspace = self.project / 'workspace.mel'
        scene_root = next((parent.parent for parent in source.parents
                           if parent.name.lower() in ('scene', 'scenes')), self.project)
        self.scratch = (self.project if workspace.is_file() and self.project.is_relative_to(scene_root)
                        else scene_root).resolve()
        text = workspace.read_text(errors='replace') if workspace.is_file() else ''
        rule = re.search(r'workspace\s+-fr\s+"sourceImages"\s+"([^"]+)"', text)
        self.source_images = self.project / (rule[1] if rule else 'sourceimages')

    def resolve(self, raw, node=None):
        if not raw:
            return None, []
        path = Path(os.path.expanduser(os.path.expandvars(raw.replace('\\', '/'))))
        if path.is_absolute():
            candidates = [path]
        else:
            candidates = [Path(self.cmds.workspace(expandName=str(path))), self.project / path,
                          self.source.parent / path, self.source_images / path]
            if node and optional_query(lambda: self.cmds.referenceQuery(node, isNodeReferenced=True)):
                ref = optional_query(lambda: self.cmds.referenceQuery(node, filename=True, withoutCopyNumber=True))
                if ref:
                    candidates.insert(1, Path(ref).parent / path)
        for candidate in dict.fromkeys(candidates):
            matches = texture_matches(candidate)
            if matches:
                return candidate, matches
        return (path if path.is_absolute() else self.project / path), []

    def file_nodes(self):
        for node in self.cmds.ls(type='file', long=True) or []:
            raw = self.cmds.getAttr(f'{node}.fileTextureName') or ''
            pattern = optional_query(lambda: self.cmds.getAttr(f'{node}.computedFileTextureNamePattern')) or raw
            yield node, raw, pattern

    def require_staged(self):
        documents = (Path.home() / 'Documents').resolve()
        outside = []
        for node, raw, pattern in self.file_nodes():
            for value in dict.fromkeys((raw, pattern)):
                if not value:
                    continue
                resolved, matches = self.resolve(value, node)
                paths = [path.resolve() for path in (resolved, *matches)]
                unsafe = [str(path) for path in paths if within(path, documents) or not within(path, self.scratch)]
                if re.match(r'^(?:[A-Za-z]:|[\\/]{2})', value) or re.search(r'\$(?:\w+|\{[^}]+\})', str(resolved)):
                    unsafe.append(value)
                if unsafe:
                    outside.append(f"{node} ({value}) → {', '.join(dict.fromkeys(unsafe))}")
        if within(self.source, documents) or outside:
            details = '; '.join(outside) or str(self.source)
            raise UnstagedTextures(f'These tools only run on staged copies. File textures must resolve inside '
                                   f'{self.scratch} and outside ~/Documents. {details}')


def inventory(cmds, silica, cycles, source, copy, folder):
    import maya_usd_lights

    record(folder, maya=scene_plugins(cmds, copy))
    typed_nodes = cmds.ls(dependencyNodes=True, long=True, showType=True) or []
    counts = Counter(typed_nodes[1::2])
    lights = set(cmds.ls(lights=True, long=True) or [])
    light_types = set(counts) & set(maya_usd_lights.USD_LIGHT_TYPES)
    if light_types:
        lights.update(cmds.ls(type=sorted(light_types), long=True) or [])
    light_counts = Counter(cmds.nodeType(node) for node in lights)
    shader_counts = Counter(cmds.nodeType(node) for node in cmds.ls(materials=True) or [])
    cameras = {cam: (cmds.listRelatives(cam, parent=True, fullPath=True) or [cam])[0]
               for cam in cmds.ls(type='camera', long=True) or [] if cmds.getAttr(f'{cam}.renderable')}
    shading = cmds.ls(type='shadingEngine') or []
    assignments = {kind: {sg: plug for sg in shading
                          if (plug := cmds.connectionInfo(f'{sg}.{attr}', sourceFromDestination=True))}
                   for kind, attr in (('displacement', 'displacementShader'), ('volumes', 'volumeShader'))}
    cfg = silica.read_render_settings()
    arnold_aovs = []
    for aov in (cmds.ls(type='aiAOV') or []) if 'aiAOV' in counts else ():
        arnold_aovs.append({'node': aov, **{attr: optional_query(lambda: cmds.getAttr(f'{aov}.{attr}'))
                            for attr in ('name', 'enabled', 'lightPathExpression')}})
    groups = {shape: group for shape in sorted(lights)
              if (group := maya_usd_lights.light_group(cmds, shape,
                  (cmds.listRelatives(shape, parent=True, fullPath=True) or [''])[0]))}
    references = [{'path': ref, 'loaded': optional_query(lambda: cmds.referenceQuery(ref, isLoaded=True))}
                  for ref in cmds.file(q=True, reference=True) or []]
    record(folder, scene_settings=cfg, counts_by_node_type=dict(sorted(counts.items())), references=references,
           meshes=len(cmds.ls(type='mesh', noIntermediate=True) or []),
           curves_by_type={kind: counts[kind] for kind in ('nurbsCurve', 'bezierCurve', 'hairSystem', 'pfxHair')},
           instancers=counts['instancer'], lights_by_type=dict(sorted(light_counts.items())),
           shaders_by_type=dict(sorted(shader_counts.items())), renderable_cameras=cameras,
           displacement={'nodes': counts['displacementShader'], 'shading_groups': assignments['displacement']},
           volumes={'counts_by_type': {kind: counts[kind] for kind in ('aiVolume', 'fluidShape', 'volumeShape')},
                    'silica_vdb': cmds.ls('*.silicaVdbFile', objectsOnly=True, recursive=True, long=True) or [],
                    'shading_groups': assignments['volumes']},
           frames={'current': cmds.currentTime(q=True), 'render': [cfg['start_frame'], cfg['end_frame'], cfg['by_frame']],
                   'playback': [cmds.playbackOptions(q=True, minTime=True), cmds.playbackOptions(q=True, maxTime=True)]},
           render_layers={'nodes': cmds.ls(type='renderLayer') or [],
                          'active': cmds.editRenderLayerGlobals(q=True, currentRenderLayer=True)},
           aovs={'enabled': cfg['export_aovs'], 'selected': silica._selected_aovs(),
                 'multilayer': cfg['multilayer_exr'], 'arnold': arnold_aovs},
           light_groups={'enabled': cfg['export_light_groups'], 'names': silica._selected_light_groups(True),
                         'light_assignments': groups})
    paths = TexturePaths(cmds, source)
    textures = []
    for node, raw, pattern in paths.file_nodes():
        resolved, matches = paths.resolve(pattern, node)
        if not matches and pattern != raw:
            resolved, matches = paths.resolve(raw, node)
        textures.append({'node': node, 'path': raw, 'pattern': pattern, 'resolved': str(resolved) if resolved else None,
                         'files_found': len(matches), 'missing': not bool(matches)})
    record(folder, file_textures={'count': len(textures), 'missing': sum(t['missing'] for t in textures), 'nodes': textures})
    from maya.app.renderSetup.model import renderSetup

    setup = renderSetup.instance()
    record(folder, render_setup_layers=[layer.name() for layer in setup.getRenderLayers()])
    # Stage-dependent checks are repeated by export_stage with the real USD in the render stages.
    rendered_lights = [light['shape'] for light in cycles._rendered_lights(cmds) if light.get('visible')]
    warnings = cycles.scene_warnings(cmds, lights=rendered_lights, enable_shadows=cfg['enable_shadows'],
                                     frame=cmds.currentTime(q=True))
    record(folder, pre_export_scene_warnings=warnings)


class LocalTextures(TexturePaths):
    """Resolve staged texture copies for Cycles and retarget file nodes for Arnold."""

    def __init__(self, cmds, source, directory):
        super().__init__(cmds, source)
        self.directory = directory

    def copy(self, source, *, include_tx=False):
        source = Path(os.path.abspath(source))
        local = self.directory / hashlib.sha256(os.fsencode(source.parent)).hexdigest()[:24] / source.name
        if source.is_file() and not local.exists():
            local.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, local)
        if include_tx and local.is_file():
            tx = source.with_suffix('.tx')
            if (source.suffix.lower() not in ('.tx', '.exr') and tx.is_file() and not tx.is_symlink()
                    and tx.stat().st_size > 0
                    and tx.stat().st_mtime_ns >= source.stat().st_mtime_ns):
                cached = local.with_suffix('.tx')
                if not cached.exists():
                    shutil.copy2(tx, cached)
        return local

    def retarget_file_nodes(self):
        """Point Maya and MtoA at the same per-run copies the Cycles converter uses."""
        self.require_staged()
        for node, raw, pattern in self.file_nodes():
            if not raw:
                continue
            resolved, matches = self.resolve(pattern, node)
            if not matches and pattern != raw:
                resolved, matches = self.resolve(raw, node)
            for match in matches:
                self.copy(match, include_tx=True)
            path = self.copy(resolved.with_name(Path(raw.replace('\\', '/')).name), include_tx=True)
            plug, space, ignore = (f'{node}.{attr}' for attr in (
                'fileTextureName', 'colorSpace', 'ignoreColorSpaceFileRules'))
            color = self.cmds.getAttr(space)
            previous = self.cmds.getAttr(ignore)
            self.cmds.setAttr(ignore, True)
            try:
                self.cmds.setAttr(plug, str(path), type='string')
                if self.cmds.getAttr(space) != color:
                    self.cmds.setAttr(space, color, type='string')
            finally:
                self.cmds.setAttr(ignore, previous)

    def install(self, stack):
        import cycles_textures

        resolve_source = cycles_textures._resolve_source

        def local_source(node, raw):
            if not raw:
                return None
            mode = int(self.cmds.getAttr(f'{node}.uvTilingMode') or 0)
            pattern = cycles_textures.udim_template(raw, mode)
            resolved, matches = self.resolve(pattern, node)
            if not matches:
                return None
            for path in matches:
                self.copy(path)
            # Keep the concrete tile name when Maya specified one. The exporter expands it itself.
            path = resolved.with_name(Path(raw).name) if pattern != raw else resolved
            return resolve_source(node, str(self.copy(path)))

        stack.enter_context(patch.object(cycles_textures, '_resolve_source', local_source))


class DriverLog:
    """Observe the renderer subprocess without changing its command or output handling."""

    def __init__(self, folder):
        self.folder = folder
        self.count = 0
        self.frame = None

    def run(self, cmd, *, env, capture_output, text, pass_fds=()):
        self.count += 1
        stem = f'driver-{self.count:04d}'
        stdout, stderr = (self.folder / f'{stem}.{suffix}.log' for suffix in ('stdout', 'stderr'))
        record(self.folder, driver_event={'id': self.count, 'frame': self.frame, 'command': cmd,
                                         'stdout': str(stdout), 'stderr': str(stderr), 'exit_status': None,
                                         'peak_rss_bytes': None})
        start = time.monotonic()
        with stdout.open('wb') as out, stderr.open('wb') as err:
            # render_cycles_exr hands texture files to the driver as inherited descriptors (pass_fds).
            with subprocess.Popen(cmd, env=env, stdout=out, stderr=err, pass_fds=pass_fds) as proc:
                rss_bytes = wait_with_rss(proc)
        record(self.folder, driver_event={'id': self.count, 'exit_status': proc.returncode,
                                         'wall_seconds': round(time.monotonic() - start, 4), 'peak_rss_bytes': rss_bytes})
        return subprocess.CompletedProcess(cmd, proc.returncode, stdout.read_text(errors='replace'),
                                           stderr.read_text(errors='replace'))


def rss_bytes(usage):
    return usage.ru_maxrss * (1 if sys.platform == 'darwin' else 1024)


def wait_with_rss(proc):
    if hasattr(os, 'wait4'):
        _, status, usage = os.wait4(proc.pid, 0)
        proc.returncode = os.waitstatus_to_exitcode(status)
        return rss_bytes(usage)
    proc.wait()
    return None


def render_options(cmds, silica, args, plan=None):
    cfg = silica.read_render_settings()
    width = args.width or cfg['width']
    height = max(1, round(cfg['height'] * width / cfg['width']))
    camera = plan['camera'] if plan else silica.resolve_render_camera(args.camera)
    matches = cmds.ls(camera, long=True) or []
    if len(matches) != 1:
        raise ValueError(f'Expected one Maya camera for {camera!r}, found {len(matches)}')
    camera = matches[0]
    shapes = ([camera] if cmds.nodeType(camera) == 'camera'
              else cmds.listRelatives(camera, shapes=True, type='camera', fullPath=True) or [])
    if len(shapes) != 1:
        raise ValueError(f'Expected one camera shape for {camera}, found {len(shapes)}')
    mode = {None: cfg['exec_mode'], 'cpu': 'cpu', 'metal': 'metal'}[args.device]
    return cfg, dict(camera=camera, camera_shape=shapes[0],
                     frame=plan['frame'] if plan else cmds.currentTime(q=True),
                     width=plan['width'] if plan else width, height=plan['height'] if plan else height,
                     spp=args.spp or cfg['spp'], exec_mode=mode, device='CPU' if mode in ('cpu', 'vector') else 'METAL')


def expected_outputs(path, cfg, silica):
    aovs = silica._selected_aovs() if cfg['export_aovs'] else ()
    aov_paths = silica.pipeline.aov_paths(path.parent / 'aovs', path.stem, aovs)
    group_paths = silica.pipeline.light_group_aov_paths(path.parent / 'aovs', path.stem,
                                                       silica._selected_light_groups(cfg['export_light_groups']))
    others = {}
    if group_paths:
        others['light_group_rest'] = str(silica.pipeline.light_group_rest_path(path.parent / 'aovs', path.stem))
    return {'beauty': str(path), 'aovs': {name: str(file) for name, file in aov_paths.items()},
            'light_groups': {name: str(file) for name, file in group_paths.items()}, **others}


def still(cmds, silica, args, folder, mode):
    cfg, options = render_options(cmds, silica, args)
    if mode == 'aovs':
        globals_node = silica.ensure_globals_node()
        for attr in ('exportAovs', 'exportLightGroups'):
            cmds.setAttr(f'{globals_node}.{attr}', True)
        if not silica._selected_aovs():
            for attr in ('aovAlbedo', 'aovNormal', 'aovDepth'):
                cmds.setAttr(f'{globals_node}.{attr}', True)
            record(folder, aov_selection='No individual passes were selected. Enabled the default albedo, normal and depth passes.')
        cfg = silica.read_render_settings()
    out = folder / 'beauty.exr'
    record(folder, render=options, requested=expected_outputs(out, cfg, silica),
           settings={**cfg, 'engine': 'cycles'})
    start = time.monotonic()
    try:
        # This is render_current_frame_ui's batch branch; both final paths use prepare_cycles_job.
        silica.set_render_engine('cycles')
        silica.render_frame(output_exr=str(out), camera=options['camera'],
                            width=options['width'], height=options['height'], spp=options['spp'],
                            exec_mode=options['exec_mode'], image_format=cfg['image_format'], keep_exr=True)
    finally:
        record(folder, render_wall_seconds=round(time.monotonic() - start, 4),
               render_state=silica._LAST_RENDER_STATE)


def deformation_mesh(shape, usd_path, points, expected):
    times = points.GetTimeSamples() if points else []
    # Read only explicitly authored samples, not interpolations or the default value.
    authored = [next((time for time in times if abs(time - target) < 1e-6), None) for target in expected]
    values = [points.Get(time) for time in authored] if None not in authored else []
    complete = bool(values) and all(value is not None and len(value) for value in values)
    return {'shape': shape, 'prim': usd_path, 'point_sample_times': times, 'has_shutter_samples': complete,
            'points_change': any(value != values[0] for value in values[1:]) if complete else None}


def deformation_counts(meshes):
    return {'meshes_probed': len(meshes), 'meshes_with_shutter_samples': sum(m['has_shutter_samples'] for m in meshes),
            'meshes_with_point_motion': sum(m['points_change'] is True for m in meshes)}


def inspect_deformation(usd, prims, expected, shutter):
    """Verify that the actual sequence stage carries changing mesh points inside the shutter."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(usd)
    meshes = []
    for shape, usd_path in prims.items():
        prim = stage.GetPrimAtPath(usd_path) if stage else None
        points = UsdGeom.Mesh(prim).GetPointsAttr() if prim and prim.IsA(UsdGeom.Mesh) else None
        meshes.append(deformation_mesh(shape, usd_path, points, expected))
    return {'shutter': shutter, 'expected_times': expected, 'meshes': meshes, **deformation_counts(meshes)}


def sequence_range(cfg, frames):
    return (*frames, 1) if frames else (cfg['start_frame'], cfg['end_frame'], cfg['by_frame'])


def sequence(cmds, silica, cycles, args, folder, observer, stack, local, *, shelf=False):
    cfg, options = render_options(cmds, silica, args)
    start_frame, end_frame, by_frame = sequence_range(cfg, args.frames)
    shutter_offset, shutter = cycles.motion_window(cfg)
    stage = 'sequence_shelf' if shelf else 'sequence'
    requested = {frame: expected_outputs(folder / f'check.{frame:04d}.exr', cfg, silica)
                 for frame in range(start_frame, end_frame + 1, by_frame)}
    record(folder, render=options, frame_range=[start_frame, end_frame, by_frame], requested=requested,
           frame_range_source='--frames' if args.frames else 'scene render settings',
           settings={**cfg, 'engine': 'cycles', 'effective_shutter': shutter, 'effective_shutter_offset': shutter_offset},
           export_process='Maya GUI' if shelf else 'mayapy')

    export_frame = silica._export_sequence_frame
    run_frame = silica.sequence.run_frame
    starts = {}
    deformers = {}
    shapes = (cmds.ls(type='mesh', noIntermediate=True, long=True) or []) if shutter > 0 else ()
    for shape in shapes:
        history = cmds.listHistory(shape, pruneDagObjects=True) or []
        filters = cmds.ls(history, type='geometryFilter') if history else []
        if any(cmds.nodeType(node) not in ('tweak', 'polyTweak', 'polyTweakUV') for node in filters or []):
            deformers[shape] = cycles._usd_path_of(cmds, shape)
    record(folder, deformation_meshes=deformers, deformation_probe='every exported frame' if shutter > 0 else 'shutter closed')

    def timed_export(job, frame, panel, camera):
        if observer is not None:
            observer.frame = frame
        starts[frame] = time.monotonic()
        record(folder, frame_event=dict(frame=frame, status='exporting', started_monotonic=starts[frame]))
        try:
            if cmds.currentTime(q=True) != frame:
                cmds.currentTime(frame, edit=True)
            local.require_staged()
            item = export_frame(job, frame, panel, options['camera'])
        except Exception:
            record(folder, frame_event=dict(frame=frame, status='export failed',
                                            wall_seconds=round(time.monotonic() - starts[frame], 4)))
            raise
        record(folder, frame_event=dict(frame=frame, status='exported' if shelf else 'rendering',
                                        warnings=item.get('warnings', {}),
                                        export_seconds=round(time.monotonic() - starts[frame], 4)),
               export_peak_rss_bytes=rss_bytes(resource.getrusage(resource.RUSAGE_SELF)))
        if shutter > 0:
            check_start = time.monotonic()
            offset, length = cycles.motion_window(job)
            expected = [frame + sample for sample in cycles.shutter_sample_offsets(offset, length)]
            try:
                evidence = inspect_deformation(item['usd'], deformers, expected, length)
                record(folder, frame_event=dict(frame=frame, deformation_blur=evidence))
            except Exception as exc:
                meshes = [deformation_mesh(shape, usd_path, None, expected) for shape, usd_path in deformers.items()]
                record(folder, frame_event=dict(frame=frame, deformation_blur={
                    'shutter': length, 'expected_times': expected, 'meshes': meshes, 'read_error': str(exc),
                    **deformation_counts(meshes)}))
                record(folder, finding=finding('warning', 'Deformation blur evidence could not be read',
                                               f'Frame {frame} · {exc}', AREAS[stage]))
            finally:
                starts[frame] += time.monotonic() - check_start
        return item

    def timed_render(item, *args, **kwargs):
        frame, start = item['frame'], time.monotonic()
        status = 'render failed'
        try:
            result = run_frame(item, *args, **kwargs)
            status = 'rendered' if result[0] else 'reused'
            return result
        finally:
            end = time.monotonic()
            record(folder, frame_event=dict(frame=frame, status=status, wall_seconds=round(end - starts[frame], 4),
                                            render_and_publish_seconds=round(end - start, 4)))

    stack.enter_context(patch.object(silica, '_export_sequence_frame', timed_export))
    start = time.monotonic()
    try:
        silica.set_render_engine('cycles')
        if shelf:
            sequence_shelf(silica, folder, cfg, options, start_frame, end_frame, by_frame)
            return
        stack.enter_context(patch.object(silica.sequence, 'run_frame', timed_render))
        saved = {key: cfg[key] for key in ('fps', 'denoise', 'adaptive', 'adaptive_error', 'max_depth', 'light_samples',
                                          'bsdf_samples', 'image_format', 'video_codec', 'enable_motion_blur')}
        summary = silica.render_sequence(str(folder), name='check', start_frame=start_frame, end_frame=end_frame,
                                          by_frame=by_frame,
                                          camera=options['camera'], width=options['width'],
                                          height=options['height'], spp=options['spp'], exec_mode=options['exec_mode'],
                                          make_video=False, skip_existing=False, keep_exr=True, show_progress=False, **saved)
        record(folder, summary=summary)
    finally:
        record(folder, render_wall_seconds=round(time.monotonic() - start, 4))


def sequence_shelf(silica, folder, cfg, options, start_frame, end_frame, by_frame):
    """Call the shelf entry point in the GUI, then wait for its own queue worker."""
    settings = {**cfg, 'engine': 'cycles', 'output_dir': str(folder), 'output_name': 'check',
                'start_frame': start_frame, 'end_frame': end_frame, 'by_frame': by_frame,
                'make_video': False, 'skip_existing': False, 'keep_exr': True,
                **{key: options[key] for key in ('width', 'height', 'spp', 'exec_mode')}}
    queue = None
    queue_started = None

    def launch(command, **kwargs):
        nonlocal queue, queue_started
        # Keep the queue in the test process group so the stage timeout also stops the renderer.
        queue_started = time.monotonic()
        queue = subprocess.Popen(command, **{**kwargs, 'start_new_session': False})
        return queue

    start = time.monotonic()
    with patch.object(silica, 'read_render_settings', return_value=settings), \
            patch.object(silica, 'subprocess', SimpleNamespace(Popen=launch)):
        summary = silica.render_sequence_from_settings(background=True)
    if queue is None:
        raise RuntimeError('The shelf sequence did not launch a queue worker.')
    record(folder, summary=summary, export_seconds=round(queue_started - start, 4),
           export_peak_rss_bytes=rss_bytes(resource.getrusage(resource.RUSAGE_SELF)))
    peak = wait_with_rss(queue)
    status = json.loads(Path(summary['status_path']).read_text())
    record(folder, queue_status=status, queue_exit_status=queue.returncode, queue_peak_rss_bytes=peak,
           queue_wall_seconds=round(time.monotonic() - queue_started, 4))
    job = json.loads(Path(summary['job_path']).read_text())
    for item in job['frames'][:status.get('completed', 0)]:
        record(folder, frame_event=dict(frame=item['frame'], status='rendered'))
    if queue.returncode or status.get('state') != 'completed' or status.get('completed') != len(job['frames']):
        raise RuntimeError(f'Sequence queue did not complete: {status}. See {summary["log_path"]}')


def process_rss_bytes(pid):
    if not pid:
        return None
    try:
        result = subprocess.run(['ps', '-o', 'rss=', '-p', str(pid)], capture_output=True, text=True)
    except OSError:
        return None
    return int(result.stdout.strip()) * 1024 if result.returncode == 0 and result.stdout.strip().isdigit() else None


def ipr(cmds, silica, cycles, args, folder, local):
    """Run the Frame Buffer's fast and refine render workers without creating its widget."""
    from maya_usd_lights import light_group

    try:
        from cycles_preview import CyclesPreviewSession
        from silica_render_view import _RenderWorker

        session = CyclesPreviewSession()
    except (ImportError, NotImplementedError) as exc:
        record(folder, status='skipped', reason=f'Cycles preview session unavailable in mayapy: {exc}')
        return
    stop_sampling = threading.Event()
    rss_lock = threading.Lock()
    peak_rss, current_worker = None, None

    def sample_rss():
        nonlocal peak_rss
        process = session._process or getattr(current_worker, '_proc', None)
        if process is not None:
            rss = process_rss_bytes(process.pid)
            if rss is not None:
                with rss_lock:
                    peak_rss = max(peak_rss or 0, rss)

    def monitor():
        while not stop_sampling.wait(0.1):
            sample_rss()

    sampler = threading.Thread(target=monitor, daemon=True)
    sampler.start()
    try:
        _, options = render_options(cmds, silica, args)
        size = silica.pipeline.preview_resolution(options['width'], options['height'])
        camera = cmds.listRelatives(options['camera_shape'], parent=True, fullPath=True)[0]
        lights = []
        candidates = set(cmds.ls(lights=True, long=True) or [])
        candidates.update(light['shape'] for light in cycles._rendered_lights(cmds))
        for shape in sorted(candidates):
            parent = (cmds.listRelatives(shape, parent=True, fullPath=True) or [shape])[0]
            plug = f'{shape}.intensity'
            if cmds.objExists(plug) and cmds.getAttr(plug, settable=True):
                group = light_group(cmds, shape, parent)
                lights.append((group != 'key', cmds.nodeType(shape) != 'areaLight', plug))
        key = min(lights)[-1] if lights else None
        distance = cmds.getAttr(f"{options['camera_shape']}.centerOfInterest")
        frame = options['frame']
        first = cmds.playbackOptions(q=True, minTime=True)
        last = cmds.playbackOptions(q=True, maxTime=True)
        next_frame = frame - 1 if frame >= last and frame > first else frame + 1
        edits = (
            ('first image', None),
            ('key light intensity', lambda: cmds.setAttr(key, (cmds.getAttr(key) or 1.0) * 1.5)),
            ('camera move', lambda: cmds.move(max(distance * 0.03, 0.01), 0, 0, camera,
                                             relative=True, objectSpace=True)),
            ('frame change', lambda: cmds.currentTime(next_frame, edit=True)),
        )
        passes = []
        record(folder, render=options, preview_size=size, key_light=key, passes=passes)
        for index, (edit, action) in enumerate(edits):
            item = {'edit': edit, 'status': 'running'}
            passes.append(item)
            record(folder, passes=passes)
            if index == 1 and not key:
                reason = 'No light has an editable intensity plug.'
                item.update(status='skipped', reason=reason)
                record(folder, finding=finding('missing feature', 'Auto-IPR light edit unavailable', reason, AREAS['ipr']))
                record(folder, passes=passes, status='incomplete')
                continue
            if action:
                action()
            local.require_staged()
            item['frame'] = cmds.currentTime(q=True)
            for refine in (False, True):
                name, spp = ('refine', 4) if refine else ('fast', 1)
                phase = item[name] = {'spp': spp, 'status': 'exporting'}
                record(folder, passes=passes)
                started = time.monotonic()
                with ExitStack() as cleanup:
                    workspace = tempfile.TemporaryDirectory(prefix=f'ipr-{index}-{name}-', dir=folder)
                    cleanup.callback(workspace.cleanup)
                    _, env, meta = cycles.prepare_cycles_job(
                        output_exr=str(Path(workspace.name) / 'preview.exr'), camera=camera,
                        width=options['width'], height=options['height'], spp=spp,
                        exec_mode=options['exec_mode'], adaptive=False, denoise_png=False, export_aovs=False,
                        export_light_groups=False, warn_once=True, usd_path=session.stage_path(),
                        enable_motion_blur=False, preview_session=session)
                    export_time = time.monotonic() - started
                    phase.update(export_seconds=round(export_time, 4), status='rendering')
                    record(folder, passes=passes)
                    current_worker = _RenderWorker(env, meta, preview_workspace=workspace,
                                                   export_sec=export_time, metalfx_upscale=False,
                                                   preview_spp_sqrt=2 if refine else 1,
                                                   preview_denoise=refine, cycles_session=session)
                    states, errors = [], []
                    current_worker.finished_ok.connect(states.append)
                    current_worker.failed.connect(errors.append)
                    current_worker.run()
                    sample_rss()
                if not states or errors:
                    error = '; '.join(errors) or 'no preview image'
                    phase.update(status='failed', error=error)
                    record(folder, passes=passes, preview_peak_rss_bytes=peak_rss, driver_log_tail=session.log_tail())
                    raise RuntimeError(f'Auto-IPR {edit} {name} failed: {error}')
                state, = states
                oidn_ran = state['preview_denoiser'] in ('kept', 'helper')
                phase.update(status='ok', render_seconds=round(state['render_sec'], 4),
                             postprocess_seconds=round(state['image_sec'], 4), image_seconds=state['elapsed_sec'],
                             updated_in_place=state['preview_scene_reused'], driver_seconds=state['cycles_seconds'],
                             backend=state['preview_backend'], denoiser=state['preview_denoiser'], oidn_ran=oidn_ran,
                             image_delivery='pixels' if state['cycles_pixels'] else 'EXR',
                             preview_peak_rss_bytes=peak_rss)
                if state['preview_backend'] != 'session':
                    record(folder, status='incomplete',
                           finding=finding('missing feature', 'Auto-IPR used the per-image driver fallback',
                                           f'{edit} · {name}', AREAS['ipr']))
                if refine and not oidn_ran:
                    phase['status'] = 'missing OIDN'
                    record(folder, status='incomplete', finding=finding(
                        'missing feature', 'Auto-IPR refine did not run OIDN', edit, AREAS['ipr']))
                record(folder, passes=passes)
            item.update(status='ok' if item['refine']['oidn_ran'] else 'incomplete')
            record(folder, passes=passes)
    finally:
        stop_sampling.set()
        sampler.join()
        sample_rss()
        record(folder, preview_peak_rss_bytes=peak_rss, preview_rss_sample_interval_seconds=0.1)
        session.close()


def scene_content_hash(path):
    """SHA-256 hex digest of a scene file's raw bytes."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def kick_cache_key(scene_hash, mtoa_version, render_settings):
    """Deterministic cache key for a kick reference EXR from (scene hash, MtoA version, settings)."""
    payload = json.dumps(
        {
            'scene_hash': str(scene_hash),
            'mtoa_version': str(mtoa_version),
            'render_settings': render_settings,
        },
        sort_keys=True,
        separators=(',', ':'),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def scene_dependency_fingerprint(cmds):
    """SHA-256 over (path, size, mtime) of every file the scene reads: references, file textures (UDIM tiles
    expanded) and the OCIO config. Part of the kick cache key, so editing a texture or a referenced rig
    without resaving the scene renders a new reference. Call it before the scene is changed for MtoA."""
    paths = set()
    try:
        paths.update(cmds.file(query=True, list=True, withoutCopyNumber=True) or [])
    except (RuntimeError, TypeError):
        pass
    for node in cmds.ls(type='file') or []:
        name = cmds.getAttr(f'{node}.fileTextureName') or ''
        if name:
            paths.add(name)
    try:
        config = cmds.colorManagementPrefs(query=True, configFilePath=True) or ''
    except (RuntimeError, TypeError):
        config = ''
    if config:
        paths.add(config)
    # The open scene is a per-run copy; its bytes are already in the key (scene_content_hash).
    try:
        paths.discard(cmds.file(query=True, sceneName=True) or '')
    except (RuntimeError, TypeError):
        pass
    entries = []
    for raw in sorted(paths):
        pattern = re.sub(r'<udim>|<uvtile>|<u>|<v>', '*', raw, flags=re.IGNORECASE)
        matches = sorted(glob.glob(pattern)) if pattern != raw else [raw]
        for path in matches or [raw]:
            try:
                st = os.stat(path)
                entries.append([path, st.st_size, st.st_mtime_ns])
            except OSError:
                entries.append([path, None, None])
    return hashlib.sha256(json.dumps(entries, separators=(',', ':')).encode('utf-8')).hexdigest()


def arnold_cache_settings(cfg, options, depths, aa, dependencies=None, rendering_space=None):
    """Render settings dictionary hashed into the kick EXR cache key (rendering_space: see arnold_rendering_space)."""
    return {
        'cache_schema_version': 3,
        'rendering_space': rendering_space,
        'dependencies': dependencies,
        'camera_shape': options['camera_shape'],
        'frame': float(options['frame']),
        'width': int(options['width']),
        'height': int(options['height']),
        'spp': int(options['spp']),
        'arnold_aa': int(aa),
        'depths': {key: int(val) for key, val in sorted(depths.items())},
        'lights_visible_in_camera': bool(cfg.get('lights_visible_in_camera', True)),
        'transparent_background': bool(cfg.get('transparent_background', False)),
        'arnold_light_links': True,
        'arnold_shadow_links': False,
    }


def _store_kick_cache(cache_dir, cache_key, exr_path, metadata):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f'{cache_key}.exr'
    with tempfile.NamedTemporaryFile(dir=cache_dir, prefix=f'.{cache_key}-', suffix='.exr', delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        shutil.copy2(exr_path, staged)
        staged.replace(target)
    finally:
        staged.unlink(missing_ok=True)
    write_json(cache_dir / f'{cache_key}.json', metadata)
    return target


def _strip_ass_comment(line):
    if '#' not in line:
        return line
    if '"' not in line:
        return line.split('#', 1)[0]
    in_quote = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == '\\' and in_quote:
            escaped = True
        elif ch == '"':
            in_quote = not in_quote
        elif ch == '#' and not in_quote:
            return line[:idx]
    return line


def _unquote_ass(token):
    token = token.strip()
    if len(token) >= 2 and token[0] == '"' and token[-1] == '"':
        return token[1:-1].replace('\\"', '"').replace('\\\\', '\\')
    return token


def _parse_ass_value(rest):
    rest = rest.strip()
    if not rest:
        return ''
    if rest[0] == '"':
        out = []
        escaped = False
        for ch in rest[1:]:
            if escaped:
                out.append(ch)
                escaped = False
            elif ch == '\\':
                escaped = True
            elif ch == '"':
                break
            else:
                out.append(ch)
        return ''.join(out)
    return rest.split(None, 1)[0]


def normalize_ass_dag_path(name, maya_full_name=None, short_name_map=None):
    """Map an Arnold node's maya_full_name / name to a Maya DAG shape path."""
    full = (maya_full_name or '').strip()
    if full:
        return full if full.startswith('|') else f'|{full}'
    raw = _unquote_ass(name or '')
    if not raw:
        return ''
    if raw.startswith('|'):
        return raw
    if raw.startswith('/'):
        return '|' + raw.lstrip('/').replace('/', '|')
    if short_name_map and raw in short_name_map:
        return short_name_map[raw]
    return raw


def normalize_texture_name(path):
    """Normalize a texture path to a comparable filename (basename with canonical <UDIM>)."""
    if not path:
        return ''
    name = PurePosixPath(str(path).replace('\\', '/')).name.strip()
    if not name:
        return ''
    name = re.sub(r'<udim>', '<UDIM>', name, flags=re.IGNORECASE)
    name = re.sub(r'<uvtile>', '<UVTILE>', name, flags=re.IGNORECASE)
    return name


def _texture_name_matches(name, candidates):
    """True if normalized filename matches any candidate, allowing <UDIM> <-> 4-digit tile match."""
    if name in candidates:
        return True
    if '<UDIM>' in name:
        pattern = re.compile('^' + re.escape(name).replace(re.escape('<UDIM>'), r'\d{4}') + '$')
        return any(pattern.match(other) for other in candidates)
    for other in candidates:
        if '<UDIM>' in other:
            pattern = re.compile('^' + re.escape(other).replace(re.escape('<UDIM>'), r'\d{4}') + '$')
            if pattern.match(name):
                return True
    return False


def _ass_matrix_translation(floats):
    if len(floats) < 16:
        return None
    num_keys = len(floats) // 16
    # Moldavite's structure export is static (the frame). MtoA centres the shutter on the frame by default:
    # the middle key for an odd count, the mean of the two middle keys for an even count.
    keys = [num_keys // 2] if num_keys % 2 else [num_keys // 2 - 1, num_keys // 2]
    return [sum(floats[k * 16 + axis] for k in keys) / len(keys) for axis in (12, 13, 14)]


def _parse_ass_inline_fields(block, text):
    """Parse key/value pairs inside a single-line ASS block snippet."""
    tokens = re.findall(r'"(?:[^"\\]|\\.)*"|\S+', text)
    i = 0
    while i < len(tokens):
        key = tokens[i]
        if key == 'declare':
            i += 4
            continue
        if key in ('name', 'maya_full_name', 'dcc_name', 'node', 'mesh', 'filename', 'slidemap') and i + 1 < len(tokens):
            block[key] = _unquote_ass(tokens[i + 1])
            i += 2
            continue
        if key == 'visibility' and i + 1 < len(tokens):
            try:
                block['visibility'] = int(tokens[i + 1])
            except ValueError:
                pass
            i += 2
            continue
        if key == 'meters_per_unit' and i + 1 < len(tokens):
            try:
                block['meters_per_unit'] = float(tokens[i + 1])
            except ValueError:
                pass
            i += 2
            continue
        if key == 'matrix':
            i += 1
            if i + 2 < len(tokens) and tokens[i + 2].upper() == 'MATRIX':
                try:
                    needed = int(tokens[i]) * int(tokens[i + 1]) * 16
                except ValueError:
                    needed = 16
                i += 3
            else:
                needed = 16
            floats = []
            while i < len(tokens) and len(floats) < needed:
                try:
                    floats.append(float(tokens[i]))
                    i += 1
                except ValueError:
                    break
            pos = _ass_matrix_translation(floats)
            if pos is not None:
                block['position'] = pos
            continue
        i += 1


def parse_ass_lines(lines, *, short_name_map=None, dome_remap=None):
    """Stream-parse an Arnold ASS file into shapes, lights, textures and meters_per_unit."""
    interesting = ASS_SHAPE_TYPES | ASS_LIGHT_TYPES | frozenset(('options', 'image', 'gobo'))
    blocks = []
    meters_per_unit = 0.01

    pending_type = None
    current = None
    track = False
    matrix_needed = 0
    matrix_floats = []

    def finish_block():
        nonlocal current, track, matrix_needed, matrix_floats
        if current is not None and track:
            if matrix_floats and 'position' not in current:
                pos = _ass_matrix_translation(matrix_floats)
                if pos is not None:
                    current['position'] = pos
            blocks.append(current)
        current = None
        track = False
        matrix_needed = 0
        matrix_floats = []

    for raw_line in lines:
        line = _strip_ass_comment(raw_line).strip()
        if not line:
            continue
        if current is None:
            if line == '{':
                if pending_type is not None:
                    track = pending_type in interesting
                    current = {'type': pending_type} if track else {'type': pending_type}
                    pending_type = None
                continue
            if '{' in line:
                head, _, body = line.partition('{')
                node_type = head.strip() or pending_type
                pending_type = None
                if not node_type:
                    continue
                track = node_type in interesting
                current = {'type': node_type}
                closed = '}' in body
                if closed:
                    body = body.rsplit('}', 1)[0]
                if track and body.strip():
                    _parse_ass_inline_fields(current, body)
                if closed:
                    finish_block()
                continue
            pending_type = line.split(None, 1)[0]
            continue

        if line == '}':
            finish_block()
            continue

        if not track:
            continue

        if matrix_needed > 0:
            first_ch = line[0]
            if first_ch in '0123456789-+.':
                for tok in line.split():
                    try:
                        matrix_floats.append(float(tok))
                        matrix_needed -= 1
                    except ValueError:
                        matrix_needed = 0
                        break
                if matrix_needed <= 0:
                    pos = _ass_matrix_translation(matrix_floats)
                    if pos is not None:
                        current['position'] = pos
                    matrix_floats = []
                continue
            else:
                pos = _ass_matrix_translation(matrix_floats)
                if pos is not None:
                    current['position'] = pos
                matrix_needed = 0
                matrix_floats = []

        # Fast-skip numeric array payloads (vlist, nsides, vidxs, uvlist, etc.).
        if line[0] in '0123456789-+.':
            continue

        key, _, rest = line.partition(' ')
        if key == 'matrix':
            tokens = rest.split()
            matrix_floats = []
            if len(tokens) >= 3 and tokens[2].upper() == 'MATRIX':
                try:
                    matrix_needed = int(tokens[0]) * int(tokens[1]) * 16
                except ValueError:
                    matrix_needed = 16
                tail = tokens[3:]
            else:
                matrix_needed = 16
                tail = tokens
            for tok in tail:
                try:
                    matrix_floats.append(float(tok))
                    matrix_needed -= 1
                except ValueError:
                    break
            if matrix_needed <= 0 and matrix_floats:
                pos = _ass_matrix_translation(matrix_floats)
                if pos is not None:
                    current['position'] = pos
                matrix_floats = []
        elif key in ('name', 'maya_full_name', 'dcc_name', 'node', 'mesh', 'filename', 'slidemap'):
            current[key] = _parse_ass_value(rest)
        elif key == 'visibility':
            try:
                current['visibility'] = int(rest.split(None, 1)[0])
            except (ValueError, IndexError):
                pass
        elif key == 'meters_per_unit':
            try:
                meters_per_unit = float(rest.split(None, 1)[0])
            except (ValueError, IndexError):
                pass

    finish_block()
    scale_to_cm = 1.0 if (not meters_per_unit or abs(meters_per_unit - 0.01) < 1e-6) else (meters_per_unit / 0.01)
    dome_remap = dome_remap or {}

    shapes_by_name = {}
    for block in blocks:
        if block['type'] in ASS_SHAPE_TYPES and block.get('name'):
            shapes_by_name[block['name']] = block

    # MtoA writes an aiMeshLight's geometry as its own polymesh ("<light>/mesh", visibility 64: specular
    # reflections only), referenced by the mesh_light's "mesh". It is part of the light, not a scene shape.
    mesh_light_meshes = {b.get('mesh') for b in blocks if b['type'] == 'mesh_light' and b.get('mesh')}

    shapes = []
    lights = []
    images = []
    texture_names = set()

    for block in blocks:
        kind = block['type']
        if kind == 'options':
            if 'meters_per_unit' in block:
                meters_per_unit = block['meters_per_unit']
                scale_to_cm = (1.0 if (not meters_per_unit or abs(meters_per_unit - 0.01) < 1e-6)
                               else (meters_per_unit / 0.01))
        elif kind in ASS_SHAPE_TYPES:
            if block.get('name') in mesh_light_meshes:
                continue
            vis = block.get('visibility', 255)
            visible = vis != 0
            dag_path = normalize_ass_dag_path(block.get('name', ''), block.get('maya_full_name'), short_name_map)
            resolved_type = kind
            if kind == 'ginstance':
                target = shapes_by_name.get(block.get('node', ''))
                if target:
                    resolved_type = target['type']
            shapes.append({
                'dag_path': dag_path,
                'name': block.get('name', ''),
                'type': resolved_type,
                'ass_type': kind,
                'visible': visible,
                'visibility': vis,
                **({'target': block['node']} if kind == 'ginstance' and 'node' in block else {}),
            })
        elif kind in ASS_LIGHT_TYPES:
            raw_full = block.get('maya_full_name', '')
            dag_path = normalize_ass_dag_path(block.get('name', ''), raw_full, short_name_map)
            if dag_path in dome_remap:
                dag_path = dome_remap[dag_path]
            elif raw_full in dome_remap:
                dag_path = dome_remap[raw_full]
            pos = block.get('position')
            if pos is None and kind == 'mesh_light' and block.get('mesh') in shapes_by_name:
                pos = shapes_by_name[block['mesh']].get('position')
            pos_cm = [round(c * scale_to_cm, 6) for c in (pos or (0.0, 0.0, 0.0))]
            lights.append({
                'dag_path': dag_path,
                'name': block.get('name', ''),
                'type': kind,
                'position_cm': pos_cm,
            })
        elif kind == 'image':
            fn = block.get('filename', '')
            if fn:
                norm = normalize_texture_name(fn)
                images.append({'name': block.get('name', ''), 'filename': fn, 'normalized_name': norm})
                if norm:
                    texture_names.add(norm)
        elif kind == 'gobo':
            slidemap = block.get('slidemap', '')
            if slidemap and ('.' in slidemap or '/' in slidemap or '\\' in slidemap):
                norm = normalize_texture_name(slidemap)
                if norm:
                    texture_names.add(norm)

    return {
        'meters_per_unit': meters_per_unit,
        'shapes': shapes,
        'lights': lights,
        'images': images,
        'textures': sorted(texture_names),
    }


def parse_ass_file(path, *, short_name_map=None, dome_remap=None):
    with Path(path).open('r', encoding='utf-8', errors='replace') as stream:
        return parse_ass_lines(stream, short_name_map=short_name_map, dome_remap=dome_remap)


def parse_ass_text(text, *, short_name_map=None, dome_remap=None):
    return parse_ass_lines(text.splitlines(), short_name_map=short_name_map, dome_remap=dome_remap)


def is_unsupported_shader_type(shader_type, shader_name=None):
    """True when a Maya shader is documented unsupported or intentionally left on UsdPreviewSurface.

    Matches cycles_materials._SKIPPED_SHADERS ('usdPreviewSurface'), volume shaders, missing surface
    connections (e.g. mental ray miMaterialShader-only shading groups), unknown unloaded plug-in
    nodes, and third-party/mental-ray node prefixes.
    """
    if shader_name is None and not shader_type:
        return True
    if not shader_type:
        return True
    if shader_type in ('usdPreviewSurface', 'aiStandardVolume', 'unknown', 'unknownDag', 'unknownTransform'):
        return True
    return shader_type.startswith(_UNSUPPORTED_SHADER_PREFIXES)


def load_whitelist(path):
    """Load structural parity whitelist entries from JSON (list or {'entries': [...]})."""
    if not path:
        return []
    path = Path(path)
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding='utf-8'))
    raw_entries = data.get('entries', []) if isinstance(data, dict) else data
    if not isinstance(raw_entries, list):
        raise ValueError(f'Whitelist must be a JSON list or object with "entries": {path}')
    entries = []
    for item in raw_entries:
        if not isinstance(item, dict):
            continue
        if item.get('comment_only') or not all(k in item for k in ('scene', 'kind', 'dag_path')):
            continue
        entries.append({
            'scene': str(item['scene']),
            'kind': str(item['kind']),
            'dag_path': str(item['dag_path']),
            'reason': str(item.get('reason', '')),
        })
    return entries


def match_whitelist(entries, scene_name, kind, dag_path):
    """Return the first matching whitelist entry for (scene_name, kind, dag_path), or None."""
    scene_candidates = {str(scene_name or '')}
    if scene_name:
        p = Path(str(scene_name))
        scene_candidates.update((p.name, p.stem))
    dag_str = str(dag_path or '')
    for entry in entries or ():
        if not any(fnmatch.fnmatchcase(cand, entry['scene']) for cand in scene_candidates):
            continue
        if not fnmatch.fnmatchcase(kind, entry['kind']):
            continue
        if not fnmatch.fnmatchcase(dag_str, entry['dag_path']):
            continue
        return entry
    return None


def _resolve_short_dag_matches(silica_keys, mtoa_keys):
    """Map unambiguous bare short names (without '|') to full DAG paths on the opposite side."""
    s_by_leaf = {}
    for k in silica_keys:
        s_by_leaf.setdefault(k.rsplit('|', 1)[-1], []).append(k)
    m_by_leaf = {}
    for k in mtoa_keys:
        m_by_leaf.setdefault(k.rsplit('|', 1)[-1], []).append(k)
    mtoa_remap = {}
    for k in list(mtoa_keys):
        if '|' not in k and k not in silica_keys:
            matches = s_by_leaf.get(k, [])
            if len(matches) == 1:
                mtoa_remap[k] = matches[0]
    silica_remap = {}
    for k in list(silica_keys):
        if '|' not in k and k not in mtoa_keys:
            matches = m_by_leaf.get(k, [])
            if len(matches) == 1:
                silica_remap[k] = matches[0]
    return silica_remap, mtoa_remap


def _pair_lights(silica_lights, mtoa_lights):
    """Pair Moldavite and MtoA lights by DAG path (with short-name and Arnold-dome suffix fallback)."""
    s_by_path = {item['dag_path']: item for item in silica_lights if item.get('dag_path')}
    m_by_path = {item['dag_path']: item for item in mtoa_lights if item.get('dag_path')}
    s_remap, m_remap = _resolve_short_dag_matches(set(s_by_path), set(m_by_path))
    s_norm = {s_remap.get(k, k): v for k, v in s_by_path.items()}
    m_norm = {m_remap.get(k, k): v for k, v in m_by_path.items()}

    # Match Silica_HDRI_SkyDomeShape <-> Silica_HDRI_SkyDomeShapeArnold when remap wasn't provided.
    for m_key in list(m_norm):
        if m_key not in s_norm and m_key.endswith('Arnold'):
            base = m_key[:-len('Arnold')]
            if base in s_norm and base not in m_norm:
                m_norm[base] = m_norm.pop(m_key)

    matched = []
    for key in sorted(set(s_norm) & set(m_norm)):
        matched.append((key, s_norm[key], m_norm[key]))
    only_silica = [s_norm[k] for k in sorted(set(s_norm) - set(m_norm))]
    only_mtoa = [m_norm[k] for k in sorted(set(m_norm) - set(s_norm))]
    return matched, only_silica, only_mtoa


# MtoA 5.6 exports Maya's blinn and phong without their normalCamera input (bump and tangent-space normal
# maps alike; lambert, standardSurface and aiStandardSurface keep it). Measured with arnoldExportAss on
# 1 Dec 2026 (a city scene: 40 normal maps). Moldavite keeps the normal map, as Maya's viewport does: a known
# Arnold difference, not a Moldavite bug.
ARNOLD_DROPS_NORMAL_CAMERA = ('blinn', 'phong')
ARNOLD_DROPPED_NORMAL_REASON = ('MtoA 5.6 does not export normalCamera on blinn/phong shaders; Moldavite applies '
                                'the normal map as Maya does (known Arnold difference)')


def arnold_dropped_normal_textures(cmds, max_depth=8):
    """Texture names that reach a blinn/phong normalCamera, which MtoA drops (see ARNOLD_DROPS_NORMAL_CAMERA)."""
    names = set()
    for shader in cmds.ls(type=list(ARNOLD_DROPS_NORMAL_CAMERA)) or []:
        frontier = cmds.listConnections(f'{shader}.normalCamera', source=True, destination=False) or []
        seen = set()
        for _ in range(max_depth):
            upstream = []
            for node in frontier:
                if node in seen:
                    continue
                seen.add(node)
                if cmds.nodeType(node) == 'file':
                    norm = normalize_texture_name(cmds.getAttr(f'{node}.fileTextureName') or '')
                    if norm:
                        names.add(norm)
                upstream.extend(cmds.listConnections(node, source=True, destination=False) or [])
            frontier = upstream
            if not frontier:
                break
    return names


def compare_structure(silica_inv, mtoa_inv, *, scene_name='', whitelist=(), arnold_dropped_textures=()):
    """Compare Moldavite USD and MtoA ASS inventories and return findings, known differences and summary."""
    findings = []
    known = []

    def emit(category, priority, kind, dag_path, title, evidence, impact=1):
        match = match_whitelist(whitelist, scene_name, kind, dag_path)
        if match is not None:
            known.append({
                'kind': kind,
                'dag_path': dag_path,
                'priority': priority,
                'title': title,
                'evidence': evidence,
                'reason': match['reason'],
                'rule': {k: match[k] for k in ('scene', 'kind', 'dag_path')},
            })
            return
        findings.append(finding(category, title, evidence, AREAS['structure'], impact,
                                priority=priority, kind=kind, dag_path=dag_path))

    # 1. Rendered shape sets (P1) — Bugs 1 & 6.
    s_shapes = {
        item['dag_path']: item
        for item in silica_inv.get('shapes', [])
        if item.get('effective_visible', True) and item.get('dag_path')
    }
    m_shapes = {
        item['dag_path']: item
        for item in mtoa_inv.get('shapes', [])
        if item.get('visible', True) and item.get('dag_path')
    }
    s_remap, m_remap = _resolve_short_dag_matches(set(s_shapes), set(m_shapes))
    s_shapes = {s_remap.get(k, k): v for k, v in s_shapes.items()}
    m_shapes = {m_remap.get(k, k): v for k, v in m_shapes.items()}

    for dag in sorted(set(s_shapes) - set(m_shapes)):
        item = s_shapes[dag]
        emit('wrong image', 'P1', 'shape_only_in_silica', dag,
             f'Shape rendered by Moldavite only: {dag}',
             f"{dag} (USD {item.get('type', '?')}, prim {item.get('usd_path', '?')}) is visible in Moldavite "
             'but absent or invisible in MtoA ASS')
    for dag in sorted(set(m_shapes) - set(s_shapes)):
        item = m_shapes[dag]
        emit('wrong image', 'P1', 'shape_only_in_mtoa', dag,
             f'Shape rendered by MtoA only: {dag}',
             f"{dag} (ASS {item.get('type', '?')}) is visible in MtoA ASS but absent or invisible in Moldavite USD")

    # 2. Bound materials missing Cycles surface output (P1) — Bug 3.
    for dag, item in sorted(s_shapes.items()):
        if item.get('type') not in ('Mesh', 'PointInstancer'):
            continue
        bound_mats = item.get('bound_materials')
        if bound_mats is None:
            if item.get('bound_material'):
                bound_mats = [{
                    'prim': item['bound_material'],
                    'has_cycles_surface': item.get('has_cycles_surface', True),
                    'shader_type': item.get('shader_type'),
                    'shader_unsupported': item.get('shader_unsupported', False),
                }]
            else:
                bound_mats = []
        for mat in bound_mats:
            if mat.get('has_cycles_surface', True):
                continue
            if mat.get('shader_unsupported'):
                continue
            shader_type = mat.get('shader_type')
            if shader_type is not None and is_unsupported_shader_type(shader_type, mat.get('shader_name')):
                continue
            mat_prim = mat.get('prim', '<unknown>')
            emit('wrong image', 'P1', 'material_fallback', dag,
                 f'Mesh material fell back to UsdPreviewSurface: {dag}',
                 f"{dag} is bound to {mat_prim} (shader type {shader_type or 'unknown'}) without outputs:cycles:surface")

    # 3. Lights: count difference & world position delta > 1% of scene bbox diagonal (P1) — Bug 4.
    s_lights = list(silica_inv.get('lights', []))
    m_lights = list(mtoa_inv.get('lights', []))
    matched_lights, only_s_lights, only_m_lights = _pair_lights(s_lights, m_lights)
    if len(s_lights) != len(m_lights) or only_s_lights or only_m_lights:
        extra_s = [item['dag_path'] for item in only_s_lights]
        extra_m = [item['dag_path'] for item in only_m_lights]
        detail = f'Moldavite {len(s_lights)} vs MtoA {len(m_lights)}'
        if extra_s:
            detail += f' · Moldavite only: {", ".join(extra_s)}'
        if extra_m:
            detail += f' · MtoA only: {", ".join(extra_m)}'
        emit('wrong image', 'P1', 'light_count', '',
             'Light count differs between Moldavite and MtoA', detail,
             impact=max(1, abs(len(s_lights) - len(m_lights))))

    bbox_diag_cm = float(silica_inv.get('bbox_diag_cm') or 0.0)
    tol_cm = LIGHT_POSITION_TOLERANCE_RATIO * (bbox_diag_cm if bbox_diag_cm > 1e-6 else 1.0)
    for dag, s_light, m_light in matched_lights:
        if s_light.get('type') in _INFINITE_LIGHT_TYPES or m_light.get('type') in _INFINITE_LIGHT_TYPES:
            continue
        s_pos = s_light.get('position_cm') or [0.0, 0.0, 0.0]
        m_pos = m_light.get('position_cm') or [0.0, 0.0, 0.0]
        dist_cm = math.dist(s_pos, m_pos)
        if dist_cm > tol_cm:
            pct = (dist_cm / bbox_diag_cm * 100.0) if bbox_diag_cm > 1e-6 else float('inf')
            emit('wrong image', 'P1', 'light_position', dag,
                 f'Light world position differs by > 1% of scene diagonal: {dag}',
                 f"{dag} · Moldavite {s_pos} cm vs MtoA {m_pos} cm · delta {dist_cm:.4g} cm "
                 f"({pct:.2f}% of {bbox_diag_cm:.4g} cm bbox diag; "
                 f"USD metersPerUnit={silica_inv.get('meters_per_unit')}, ASS meters_per_unit={mtoa_inv.get('meters_per_unit')})")

    # 4. Textures read by MtoA vs Moldavite (P2), by normalized filename.
    s_tex_raw = set()
    for item in s_shapes.values():
        for path in item.get('textures', ()):
            norm = normalize_texture_name(path)
            if norm:
                s_tex_raw.add(norm)
    for item in s_lights:
        for path in item.get('textures', ()):
            norm = normalize_texture_name(path)
            if norm:
                s_tex_raw.add(norm)
    for path in silica_inv.get('textures', ()):
        norm = normalize_texture_name(path)
        if norm:
            s_tex_raw.add(norm)

    m_tex_raw = set()
    for path in mtoa_inv.get('textures', ()):
        norm = normalize_texture_name(path)
        if norm:
            m_tex_raw.add(norm)
    for img in mtoa_inv.get('images', ()):
        norm = normalize_texture_name(img.get('filename') or img.get('normalized_name', ''))
        if norm:
            m_tex_raw.add(norm)

    for tex in sorted(m_tex_raw):
        if not _texture_name_matches(tex, s_tex_raw):
            emit('warning', 'P2', 'texture_only_in_mtoa', tex,
                 f'Texture read by MtoA but not Moldavite: {tex}',
                 f'{tex} is referenced by an Arnold image node in ASS but not by any bound Moldavite Cycles network or light')
    dropped = set(arnold_dropped_textures or ())
    for tex in sorted(s_tex_raw):
        if not _texture_name_matches(tex, m_tex_raw):
            if _texture_name_matches(tex, dropped):
                known.append({
                    'kind': 'texture_only_in_silica', 'dag_path': tex, 'priority': 'P2',
                    'title': f'Texture read by Moldavite but not MtoA: {tex}',
                    'evidence': f'{tex} feeds a blinn/phong normalCamera',
                    'reason': ARNOLD_DROPPED_NORMAL_REASON,
                    'rule': {'scene': '*', 'kind': 'texture_only_in_silica', 'dag_path': 'blinn/phong normalCamera'},
                })
                continue
            emit('warning', 'P2', 'texture_only_in_silica', tex,
                 f'Texture read by Moldavite but not MtoA: {tex}',
                 f'{tex} is referenced by Moldavite USD material/light networks but not by any Arnold image node in ASS')

    p1_count = sum(1 for f in findings if f.get('priority') == 'P1')
    p2_count = sum(1 for f in findings if f.get('priority') == 'P2')
    summary = {
        'silica_shapes': len(s_shapes),
        'mtoa_shapes': len(m_shapes),
        'silica_lights': len(s_lights),
        'mtoa_lights': len(m_lights),
        'silica_textures': len(s_tex_raw),
        'mtoa_textures': len(m_tex_raw),
        'bbox_diag_cm': round(bbox_diag_cm, 6),
        'usd_meters_per_unit': silica_inv.get('meters_per_unit'),
        'ass_meters_per_unit': mtoa_inv.get('meters_per_unit'),
        'p1_count': p1_count,
        'p2_count': p2_count,
        'known_count': len(known),
    }
    return {'findings': findings, 'known_differences': known, 'summary': summary}


def _resolve_usd_asset(asset_val, usd_path=None):
    if getattr(asset_val, 'resolvedPath', ''):
        return str(asset_val.resolvedPath)
    raw = str(getattr(asset_val, 'path', '') or '')
    if usd_path is not None and raw.startswith(('./', '../')):
        return os.path.abspath(Path(usd_path).parent / raw)
    return raw


SILICA_BAKE_NAME = re.compile(r'^bake_[0-9a-f]{64}_\d+\.png$')


def _is_silica_bake(path):
    """Moldavite bakes procedural networks (ramps, noise) into cache images (cycles_textures, bake_<sha256>_<res>.png).
    MtoA renders those nodes directly, so these images are not part of the texture-set comparison."""
    return bool(path) and bool(SILICA_BAKE_NAME.match(PurePosixPath(str(path).replace('\\', '/')).name))


def _add_texture(textures, path, cache_to_source=None):
    mapped = _remap_cached_texture(path, cache_to_source)
    if mapped and not _is_silica_bake(mapped):
        textures.add(mapped)


def _remap_cached_texture(path, cache_to_source=None):
    if not path or not cache_to_source:
        return path
    name = PurePosixPath(str(path).replace('\\', '/')).name
    return cache_to_source.get(path) or cache_to_source.get(name) or path


def _material_network_info(material_prim, usd_path=None, cache_to_source=None):
    from pxr import Sdf, UsdShade

    mat = UsdShade.Material(material_prim)
    cycles_surface = mat.GetSurfaceOutput('cycles')
    cycles_volume = mat.GetVolumeOutput('cycles')
    cycles_disp = mat.GetDisplacementOutput('cycles')
    has_cycles_surface = bool(cycles_surface and cycles_surface.HasConnectedSource())
    has_cycles_volume = bool(cycles_volume and cycles_volume.HasConnectedSource())
    has_cycles_disp = bool(cycles_disp and cycles_disp.HasConnectedSource())

    roots = []
    if has_cycles_surface or has_cycles_volume or has_cycles_disp:
        for out in (cycles_surface, cycles_volume, cycles_disp):
            if out and out.HasConnectedSource():
                roots.append(out)
    else:
        default_surface = mat.GetSurfaceOutput()
        if default_surface and default_surface.HasConnectedSource():
            roots.append(default_surface)

    textures = set()
    visited = set()
    stack = []
    for out in roots:
        src_info = out.GetConnectedSource()
        if src_info and src_info[0]:
            stack.append(src_info[0].GetPrim())

    while stack:
        prim = stack.pop()
        path_str = str(prim.GetPath())
        if path_str in visited:
            continue
        visited.add(path_str)
        shader = UsdShade.Shader(prim)
        if not shader:
            continue
        for inp in shader.GetInputs():
            if inp.HasConnectedSource():
                src_info = inp.GetConnectedSource()
                if src_info and src_info[0]:
                    src_prim = src_info[0].GetPrim()
                    if src_prim == material_prim:
                        mat_inp = mat.GetInput(src_info[1])
                        if mat_inp and mat_inp.GetAttr() and mat_inp.GetAttr().GetTypeName() == Sdf.ValueTypeNames.Asset:
                            val = mat_inp.Get()
                            if val is not None and val.path:
                                _add_texture(textures, _resolve_usd_asset(val, usd_path), cache_to_source)
                    else:
                        stack.append(src_prim)
            else:
                attr = inp.GetAttr()
                if attr and attr.GetTypeName() == Sdf.ValueTypeNames.Asset:
                    val = inp.Get()
                    if val is not None and val.path:
                        _add_texture(textures, _resolve_usd_asset(val, usd_path), cache_to_source)

    return {
        'prim': str(material_prim.GetPath()),
        'name': material_prim.GetName(),
        'has_cycles_surface': has_cycles_surface,
        'has_cycles_volume': has_cycles_volume,
        'textures': sorted(textures),
    }


def _build_maya_usd_map(cmds, cycles):
    """Map exported USD prim paths to full Maya DAG shape paths, plus short-name lookup."""
    registered = set(cmds.allNodeTypes() or [])
    shape_types = [kind for kind in (
        'mesh', 'nurbsCurve', 'bezierCurve', 'nurbsSurface', 'subdiv',
        'xgmSplineDescription', 'pfxHair', 'aiVolume', 'fluidShape',
        'volumeShape', 'nParticle', 'particle', 'instancer',
        'bifrostGraphShape', 'bifrostShape', 'bifShape',
        'aiStandIn', 'aiProcedural', 'gpuCache', 'mayaUsdProxyShape',
        'VRayProxy', 'VRayScene', 'RedshiftProxyMesh', 'RenderManArchive',
        'PxrArchive', 'pgYetiMaya',
    ) if kind in registered]
    usd_to_dag = {}
    short_counts = Counter()
    short_paths = {}
    dags = (cmds.ls(type=shape_types, long=True, allPaths=True, noIntermediate=True) or []) if shape_types else []
    for path in cmds.ls('*.silicaVdbFile', objectsOnly=True, recursive=True, long=True) or []:
        if path.startswith('|') and path not in dags:
            dags.append(path)
    for dag in dags:
        usd_to_dag[cycles._usd_path_of(cmds, dag)] = dag
        leaf = dag.rsplit('|', 1)[-1]
        short_counts[leaf] += 1
        short_paths[leaf] = dag
    # Also include lights in short_name_map so ASS short light names resolve cleanly.
    light_dags = set(cmds.ls(lights=True, long=True) or [])
    for light_kind in ('aiAreaLight', 'aiSkyDomeLight', 'aiMeshLight', 'aiPhotometricLight'):
        if light_kind in registered:
            light_dags.update(cmds.ls(type=light_kind, long=True) or [])
    for dag in light_dags:
        leaf = dag.rsplit('|', 1)[-1]
        short_counts[leaf] += 1
        short_paths[leaf] = dag
    short_name_map = {leaf: dag for leaf, dag in short_paths.items() if short_counts[leaf] == 1}
    return usd_to_dag, short_name_map


def _maya_material_support(cmds):
    """Map USD material prim names and Maya mesh DAG shapes to shader type & support metadata."""
    import cycles_materials

    mat_info = {}
    shape_info = {}
    for sg in cmds.ls(type='shadingEngine') or []:
        srcs = cmds.listConnections(f'{sg}.surfaceShader', source=True, destination=False) or []
        shader = srcs[0] if srcs else None
        shader_type = optional_query(lambda s=shader: cmds.nodeType(s)) if shader else None
        unsupported = is_unsupported_shader_type(shader_type, shader)
        entry = {'sg': sg, 'shader_name': shader, 'shader_type': shader_type, 'shader_unsupported': unsupported}
        # material_name (MayaUSD's renaming of default shading groups) exists from b22beec on; older
        # trees are checked too (pre-fix proofs), where only usd_name exists.
        name_fn = getattr(cycles_materials, 'material_name', None)
        if name_fn is not None:
            mat_info[name_fn(cmds, sg)] = entry
        mat_info.setdefault(cycles_materials.usd_name(sg), entry)
        for member in cmds.sets(sg, query=True) or []:
            node = str(member).partition('.')[0]
            if not node:
                continue
            for path in cmds.ls(node, long=True) or []:
                if optional_query(lambda p=path: cmds.objectType(p, isAType='transform')):
                    shapes = cmds.listRelatives(path, shapes=True, fullPath=True, noIntermediate=True) or []
                    for shape in shapes:
                        shape_info.setdefault(shape, []).append(entry)
                else:
                    shape_info.setdefault(path, []).append(entry)
    return mat_info, shape_info


def extract_usd_inventory(usd_path, *, usd_to_dag=None, light_prim_to_dag=None, mesh_light_prim_to_dag=None,
                          material_support=None, shape_material_support=None, cache_to_source=None, time_code=None):
    """Extract renderable gprims, lights, materials, textures, bbox diagonal and metersPerUnit from USD."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    stage = Usd.Stage.Open(str(usd_path))
    if not stage:
        raise RuntimeError(f'Could not open USD stage: {usd_path}')
    meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage) or 0.01)
    scale_to_cm = 1.0 if abs(meters_per_unit - 0.01) < 1e-6 else (meters_per_unit / 0.01)
    tc = Usd.TimeCode(time_code) if time_code is not None else Usd.TimeCode.Default()
    xform_cache = UsdGeom.XformCache(tc)
    bbox_cache = UsdGeom.BBoxCache(tc, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render], useExtentsHint=True)

    usd_to_dag = usd_to_dag or {}
    light_prim_to_dag = light_prim_to_dag or {}
    mesh_light_prim_to_dag = mesh_light_prim_to_dag or {}
    material_support = material_support or {}
    shape_material_support = shape_material_support or {}
    mat_cache = {}

    def get_mat_info(mat_prim, shape_dag=''):
        key = str(mat_prim.GetPath())
        if key not in mat_cache:
            mat_cache[key] = _material_network_info(mat_prim, usd_path=usd_path, cache_to_source=cache_to_source)
        base = dict(mat_cache[key])
        meta = material_support.get(base['name'])
        if meta is None and shape_dag in shape_material_support:
            entries = shape_material_support[shape_dag]
            if len(entries) == 1:
                meta = entries[0]
            elif entries and all(e['shader_unsupported'] for e in entries):
                meta = entries[0]
        if meta is not None:
            base['shader_name'] = meta.get('shader_name')
            base['shader_type'] = meta.get('shader_type')
            base['shader_unsupported'] = bool(meta.get('shader_unsupported'))
        else:
            base['shader_unsupported'] = False
        return base

    shapes = []
    lights = []
    visible_gprim_prims = []
    point_instancer_paths = set()
    mesh_light_root_re = re.compile(r'^/SilicaMeshLights(?:_\d+)?(?:/|$)')

    def _collect_bound_prims(target_prim):
        binding = UsdShade.MaterialBindingAPI(target_prim)
        found = []
        seen = set()
        whole_mat, _ = binding.ComputeBoundMaterial()
        if whole_mat and whole_mat.GetPrim():
            mp = whole_mat.GetPrim()
            seen.add(str(mp.GetPath()))
            found.append(mp)
        for subset in binding.GetMaterialBindSubsets():
            indices = subset.GetIndicesAttr().Get()
            if indices is not None and len(indices) == 0:
                continue
            sub_mat, _ = UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()
            if sub_mat and sub_mat.GetPrim():
                mp = sub_mat.GetPrim()
                mp_str = str(mp.GetPath())
                if mp_str not in seen:
                    seen.add(mp_str)
                    found.append(mp)
        return found

    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        prim_path = str(prim.GetPath())
        type_name = prim.GetTypeName()
        in_mesh_lights = bool(mesh_light_root_re.match(prim_path))

        if in_mesh_lights:
            if prim.GetName() == 'NoFallbackSky':
                continue
            if type_name == 'Mesh':
                imageable = UsdGeom.Imageable(prim)
                vis = str(imageable.ComputeVisibility(tc))
                purpose = str(imageable.ComputePurpose())
                if vis != 'invisible' and purpose in ('default', 'render'):
                    tr = xform_cache.GetLocalToWorldTransform(prim).ExtractTranslation()
                    pos_cm = [round(float(tr[i]) * scale_to_cm, 6) for i in range(3)]
                    dag_path = mesh_light_prim_to_dag.get(prim_path, '|' + prim_path.lstrip('/').replace('/', '|'))
                    lights.append({
                        'dag_path': dag_path,
                        'usd_path': prim_path,
                        'type': 'mesh_light',
                        'position_cm': pos_cm,
                        'textures': [],
                    })
            continue

        if type_name in USD_LIGHT_TYPES:
            imageable = UsdGeom.Imageable(prim)
            vis = str(imageable.ComputeVisibility(tc))
            purpose = str(imageable.ComputePurpose())
            if vis == 'invisible' or purpose not in ('default', 'render'):
                continue
            tr = xform_cache.GetLocalToWorldTransform(prim).ExtractTranslation()
            pos_cm = [round(float(tr[i]) * scale_to_cm, 6) for i in range(3)]
            light_tex = set()
            tex_attr = prim.GetAttribute('inputs:texture:file')
            if tex_attr and tex_attr.GetTypeName() == Sdf.ValueTypeNames.Asset:
                val = tex_attr.Get(tc)
                if val is not None and val.path:
                    _add_texture(light_tex, _resolve_usd_asset(val, usd_path), cache_to_source)
            for attr in prim.GetAttributes():
                if attr.GetName().endswith(':gobo:slidemap') and attr.GetTypeName() == Sdf.ValueTypeNames.Asset:
                    val = attr.Get(tc)
                    if val is not None and val.path:
                        _add_texture(light_tex, _resolve_usd_asset(val, usd_path), cache_to_source)
            dag_path = light_prim_to_dag.get(prim_path, '|' + prim_path.lstrip('/').replace('/', '|'))
            lights.append({
                'dag_path': dag_path,
                'usd_path': prim_path,
                'type': type_name,
                'position_cm': pos_cm,
                'textures': sorted(light_tex),
            })
            continue

        if type_name == 'PointInstancer':
            point_instancer_paths.add(prim.GetPath())
            imageable = UsdGeom.Imageable(prim)
            vis = str(imageable.ComputeVisibility(tc))
            purpose = str(imageable.ComputePurpose())
            effective_visible = vis != 'invisible' and purpose in ('default', 'render')
            parent_path = str(prim.GetParent().GetPath()) if prim.GetParent() else ''
            dag_path = (usd_to_dag.get(prim_path)
                        or (usd_to_dag.get(parent_path) if parent_path in usd_to_dag else None)
                        or ('|' + prim_path.lstrip('/').replace('/', '|')))
            bound_prims = []
            seen_mat_paths = set()
            for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
                if child == prim or child.GetTypeName() not in USD_GPRIM_TYPES:
                    continue
                for mp in _collect_bound_prims(child):
                    mp_str = str(mp.GetPath())
                    if mp_str not in seen_mat_paths:
                        seen_mat_paths.add(mp_str)
                        bound_prims.append(mp)
            bound_infos = [get_mat_info(mp, dag_path) for mp in bound_prims]
            textures = sorted({t for info in bound_infos for t in info['textures']})
            primary = bound_infos[0] if bound_infos else None
            shapes.append({
                'dag_path': dag_path,
                'usd_path': prim_path,
                'type': type_name,
                'visibility': vis,
                'purpose': purpose,
                'effective_visible': effective_visible,
                'bound_material': primary['prim'] if primary else None,
                'has_cycles_surface': all(info['has_cycles_surface'] for info in bound_infos) if bound_infos else True,
                'bound_materials': bound_infos,
                'textures': textures,
            })
            if effective_visible:
                visible_gprim_prims.append(prim)
            continue

        if type_name in USD_GPRIM_TYPES:
            if point_instancer_paths and any(p in point_instancer_paths for p in prim.GetPath().GetPrefixes()[:-1]):
                continue
            imageable = UsdGeom.Imageable(prim)
            vis = str(imageable.ComputeVisibility(tc))
            purpose = str(imageable.ComputePurpose())
            effective_visible = vis != 'invisible' and purpose in ('default', 'render')
            parent_path = str(prim.GetParent().GetPath()) if prim.GetParent() else ''
            dag_path = (usd_to_dag.get(prim_path)
                        or (usd_to_dag.get(parent_path) if parent_path in usd_to_dag else None)
                        or ('|' + prim_path.lstrip('/').replace('/', '|')))
            bound_prims = _collect_bound_prims(prim)
            bound_infos = [get_mat_info(mp, dag_path) for mp in bound_prims]
            textures = sorted({t for info in bound_infos for t in info['textures']})
            primary = bound_infos[0] if bound_infos else None
            shapes.append({
                'dag_path': dag_path,
                'usd_path': prim_path,
                'type': type_name,
                'visibility': vis,
                'purpose': purpose,
                'effective_visible': effective_visible,
                'bound_material': primary['prim'] if primary else None,
                'has_cycles_surface': all(info['has_cycles_surface'] for info in bound_infos) if bound_infos else False,
                'bound_materials': bound_infos,
                'textures': textures,
            })
            if effective_visible:
                visible_gprim_prims.append(prim)

    scene_range = Gf.Range3d()
    for prim in visible_gprim_prims:
        try:
            aligned = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if not aligned.IsEmpty():
                scene_range.UnionWith(aligned)
        except Exception:
            continue
    if not scene_range.IsEmpty():
        mn, mx = scene_range.GetMin(), scene_range.GetMax()
        size = (float(mx[0] - mn[0]), float(mx[1] - mn[1]), float(mx[2] - mn[2]))
        bbox_diag_cm = math.sqrt(size[0] ** 2 + size[1] ** 2 + size[2] ** 2) * scale_to_cm
    else:
        bbox_diag_cm = 0.0

    all_textures = sorted({
        normalize_texture_name(path)
        for item in (*[s for s in shapes if s['effective_visible']], *lights)
        for path in item.get('textures', ())
        if normalize_texture_name(path)
    })
    return {
        'meters_per_unit': meters_per_unit,
        'bbox_diag_cm': round(bbox_diag_cm, 6),
        'shapes': shapes,
        'lights': lights,
        'textures': all_textures,
    }


REC709_RENDERING_SPACES = ('scene-linear Rec.709-sRGB', 'Linear Rec.709 (sRGB)', 'scene-linear Rec 709/sRGB')


def arnold_rendering_space(cmds):
    """Maya rendering space for the kick reference: the one Moldavite renders in, or None for linear Rec.709.

    Moldavite renders in Maya's rendering space when its OCIO path is on (cycles_render.resolve_maya_ocio_config
    gives a config: colour management enabled, a space other than linear Rec.709, SILICA_OCIO not 0), else in
    linear Rec.709. Until 6 Dec 2026 the reference was always linear Rec.709, so an ACEScg scene compared
    Cycles' ACEScg numbers with Arnold's Rec.709 ones: equal for constant colours, but sRGB textures and
    sRGB-tagged normal maps decoded into other values (a character's skin 1.5x too blue, a teal jacket 2x too red)."""
    import cycles_render

    config, _warning = cycles_render.resolve_maya_ocio_config(cmds)
    if not config:
        return None
    return cmds.colorManagementPrefs(q=True, renderingSpaceName=True)


def export_arnold_ass(cmds, cfg, options, ass, local, folder, *, aa):
    """Export the scene to an Arnold ASS file with the exact MtoA settings used for reference renders."""
    import arnold_reference
    import cycles_render
    import mtoa.core
    from maya_usd_lights import is_silica_dome, read_maya_light

    mtoa.core.createOptions()
    arnold_reference.disable_autotx(cmds)
    cmds.currentTime(options['frame'], edit=True)
    scene_space = cmds.colorManagementPrefs(q=True, renderingSpaceName=True)
    space = arnold_rendering_space(cmds)
    if space is None:
        # Older OCIO configs (Maya 2022) name linear Rec.709 differently.
        for space in REC709_RENDERING_SPACES:
            try:
                cmds.colorManagementPrefs(edit=True, renderingSpaceName=space)
                break
            except RuntimeError:
                continue
    cmds.colorManagementPrefs(edit=True, outputTarget='renderer', outputTransformEnabled=False)
    if cmds.colorManagementPrefs(q=True, renderingSpaceName=True) != space:
        raise RuntimeError(f'Arnold reference requires a Maya rendering space of {space}')
    for attr, value in (('width', options['width']), ('height', options['height']),
                        ('deviceAspectRatio', options['width'] / options['height'] *
                         cmds.getAttr('defaultResolution.pixelAspect'))):
        cmds.setAttr(f'defaultResolution.{attr}', value)
    # One unnumbered image: a scene saved with animation on and name.ext.# made MtoA's driver write
    # reference.0001 instead of the requested EXR (a production character scene, 30 Nov 2026).
    cmds.setAttr('defaultRenderGlobals.animation', 0)
    cmds.setAttr('defaultRenderGlobals.outFormatControl', 0)
    cmds.setAttr('defaultArnoldDriver.aiTranslator', 'exr', type='string')
    cmds.setAttr('defaultArnoldDriver.colorManagement', 2)  # MtoA's scene-linear EXR mode
    cmds.setAttr('defaultArnoldRenderOptions.AASamples', aa)
    cmds.setAttr('defaultArnoldRenderOptions.enable_adaptive_sampling', False)
    cmds.setAttr('defaultArnoldRenderOptions.ignore_imagers', True)
    # Moldavite renders with its own bounce limits; the scene's Arnold depths (often MtoA's diffuse 1)
    # would make the look check measure settings, not the renderer (bright cycloramas, 30 Nov 2026).
    bounces = cycles_render.integrator_settings(cfg)
    depths = {'GITotalDepth': bounces['max_bounce'], 'GIDiffuseDepth': bounces['max_diffuse_bounce'],
              'GISpecularDepth': bounces['max_glossy_bounce'],
              'GITransmissionDepth': bounces['max_transmission_bounce']}
    for attr, value in depths.items():
        cmds.setAttr(f'defaultArnoldRenderOptions.{attr}', value)
    record(folder, arnold_depths=depths)
    record(folder, arnold_device=cmds.getAttr('defaultArnoldRenderOptions.renderDevice', asString=True))
    local.retarget_file_nodes()
    domes = []
    dome_remap = {}
    for shape in cmds.ls(type='ambientLight', long=True) or []:
        attrs = read_maya_light(cmds, shape, 'ambientLight')
        if attrs.get('texture_node') and is_silica_dome('ambientLight', attrs):
            replaced = arnold_reference.replace_with_arnold_dome(
                cmds, shape, camera_enabled=cfg['lights_visible_in_camera'] and not cfg['transparent_background'])
            domes.append(replaced)
            dome_remap[replaced['shape']] = shape
    record(folder, domes=domes, color_handling={
        'scene_rendering_space': scene_space, 'arnold_rendering_space': space,
        'arnold_driver_color_management': cmds.getAttr('defaultArnoldDriver.colorManagement', asString=True),
        'arnold_imagers': False, 'arnold_output_transform': False, 'arnold_autotx': False,
        'comparison': f'Raw scene-linear RGB beauty EXRs in the {space} rendering space',
        'cycles_display_only': {key: cfg[key] for key in ('exposure', 'tonemap', 'gamma', 'ocio_config',
                                                          'ocio_display', 'ocio_view', 'postfx')},
        'texture_color': 'MtoA retains Maya file-node input spaces. Cycles uses its USD texture translation.',
    })
    # Cycles honours Maya light links (phase 1, illumination only); shadow links are not applied yet.
    record(folder, arnold_light_links=True, arnold_shadow_links=False)
    cmds.arnoldExportAss(f=str(ass), cam=options['camera_shape'], mask=arnold_reference.EXPORT_MASK, asciiAss=True,
                         lightLinks=True, shadowLinks=False)
    isolate_arnold_outputs(ass)
    arnold_reference.check_ass_color_manager(Path(ass).read_text(), space)
    return depths, dome_remap


def structure_stage(cmds, silica, cycles, args, folder, plan, local, source):
    """Export Moldavite USD (4 spp) and MtoA ASS (no kick), then compare inventories structurally."""
    import arnold_reference
    import cycles_textures

    try:
        cmds.loadPlugin('mtoa', quiet=True)
    except RuntimeError as exc:
        record(folder, status='skipped', reason=f'MtoA could not load: {exc}', traceback=traceback.format_exc())
        return

    cfg, options = render_options(cmds, silica, args, plan)
    mtoa_version = cmds.pluginInfo('mtoa', q=True, version=True)
    aa = arnold_reference.aa_samples(options['spp'])
    bounces = cycles.integrator_settings(cfg)
    depths = {'GITotalDepth': bounces['max_bounce'], 'GIDiffuseDepth': bounces['max_diffuse_bounce'],
              'GISpecularDepth': bounces['max_glossy_bounce'],
              'GITransmissionDepth': bounces['max_transmission_bounce']}
    cache_settings = arnold_cache_settings(cfg, options, depths, aa,
                                           dependencies=scene_dependency_fingerprint(cmds),
                                           rendering_space=arnold_rendering_space(cmds))
    usd_path = folder / 'structure.usd'
    ass_path = folder / 'structure.ass'
    record(folder, render={**options, 'structure_spp': 4}, mtoa_version=mtoa_version,
           arnold_settings=cache_settings, usd=str(usd_path), ass=str(ass_path))

    arnold_dropped = arnold_dropped_normal_textures(cmds)
    # 1. Export Moldavite USD BEFORE any MtoA scene mutations (dome replacement, colour space, retargeting).
    cmds.currentTime(options['frame'], edit=True)
    cache_to_source = {}
    orig_filtered = cycles_textures._prepare_filtered_image
    orig_normal = cycles_textures._height_to_normal

    def track_filtered(path, *fargs, **fkwargs):
        result = orig_filtered(path, *fargs, **fkwargs)
        if result:
            cache_to_source[str(result)] = str(path)
            cache_to_source[PurePosixPath(str(result).replace('\\', '/')).name] = str(path)
        return result

    def track_normal(height_path, *nargs, **nkwargs):
        result = orig_normal(height_path, *nargs, **nkwargs)
        if result:
            cache_to_source[str(result)] = str(height_path)
            cache_to_source[PurePosixPath(str(result).replace('\\', '/')).name] = str(height_path)
        return result

    # aiMeshLight emitter prims as Moldavite authors them (shape -> prim), instead of guessing from traverse order.
    mesh_light_emitters = {}
    orig_mesh_lights = cycles._author_mesh_lights

    def track_mesh_lights(*margs, **mkwargs):
        result = orig_mesh_lights(*margs, **mkwargs)
        mesh_light_emitters.update({shape: str(prim) for shape, prim in (mkwargs.get('emitter_paths') or {}).items()})
        return result

    usd_start = time.monotonic()
    with ExitStack() as stack:
        local.install(stack)
        stack.enter_context(patch.object(cycles_textures, '_prepare_filtered_image', track_filtered))
        stack.enter_context(patch.object(cycles_textures, '_height_to_normal', track_normal))
        stack.enter_context(patch.object(cycles, '_author_mesh_lights', track_mesh_lights))
        export_report = cycles.export_stage(
            cmds, usd_path,
            camera=options['camera'],
            width=options['width'],
            height=options['height'],
            spp=4,
            enable_dof=cfg.get('enable_dof', True),
            shading_mode=cfg.get('shading_mode', 'full_pathtracing'),
            enable_shadows=cfg.get('enable_shadows', True),
        )
    record(folder, silica_export_seconds=round(time.monotonic() - usd_start, 4))

    usd_to_dag, short_name_map = _build_maya_usd_map(cmds, cycles)
    light_prim_to_dag = {entry['prim']: entry['shape'] for entry in export_report.get('lights', [])}
    # Map aiMeshLight emitter prims under /SilicaMeshLights back to their Maya aiMeshLight shapes.
    mesh_light_prim_to_dag = {prim: shape for shape, prim in mesh_light_emitters.items()}
    if not mesh_light_prim_to_dag:
        # Fallback for trees whose exporter does not pass emitter_paths: pair by creation order.
        try:
            specs, _, _ = cycles.mesh_light_specs(cmds, False)
            emitter_specs = [spec for spec in specs if spec.get('kind') == 'emitter']
            if emitter_specs:
                from pxr import Usd as _Usd

                _stage = _Usd.Stage.Open(str(usd_path))
                emitter_prims = [
                    str(p.GetPath()) for p in _stage.Traverse()
                    if p.GetTypeName() == 'Mesh' and re.match(r'^/SilicaMeshLights(?:_\d+)?/', str(p.GetPath()))
                ]
                for spec, prim_path in zip(emitter_specs, emitter_prims):
                    mesh_light_prim_to_dag[prim_path] = spec['shape']
        except Exception:
            pass
    material_support, shape_material_support = _maya_material_support(cmds)
    silica_inv = extract_usd_inventory(
        usd_path,
        usd_to_dag=usd_to_dag,
        light_prim_to_dag=light_prim_to_dag,
        mesh_light_prim_to_dag=mesh_light_prim_to_dag,
        material_support=material_support,
        shape_material_support=shape_material_support,
        cache_to_source=cache_to_source,
        time_code=export_report.get('time'),
    )

    # 2. Export MtoA ASS (exact arnold_stage settings, without running kick).
    ass_start = time.monotonic()
    _, dome_remap = export_arnold_ass(cmds, cfg, options, ass_path, local, folder, aa=aa)
    record(folder, mtoa_export_seconds=round(time.monotonic() - ass_start, 4))

    # 3. Parse ASS and compare.
    mtoa_inv = parse_ass_file(ass_path, short_name_map=short_name_map, dome_remap=dome_remap)
    whitelist_path = getattr(args, 'whitelist', None) or DEFAULT_WHITELIST
    whitelist = load_whitelist(whitelist_path)
    comparison = compare_structure(silica_inv, mtoa_inv, scene_name=str(source), whitelist=whitelist,
                                   arnold_dropped_textures=arnold_dropped)
    record(folder, silica_inventory=silica_inv, mtoa_inventory=mtoa_inv,
           structure_summary=comparison['summary'], known_differences=comparison['known_differences'])
    for item in comparison['findings']:
        record(folder, finding=item)


# Not "arnold": the worker runs as __main__, and MtoA's start-up (a scene that requires mtoa loads it at open)
# imports the arnold module there, which replaced the function (24 Nov 2026).
def arnold_stage(cmds, silica, args, folder, plan, local, source=None):
    import arnold_reference
    import cycles_render

    try:
        cmds.loadPlugin('mtoa', quiet=True)
    except RuntimeError as exc:
        record(folder, status='skipped', reason=f'MtoA could not load: {exc}', traceback=traceback.format_exc())
        return
    plugin_path = Path(cmds.pluginInfo('mtoa', q=True, path=True))
    kick = silica._find_tool('kick', [str(parent / 'bin' / 'kick') for parent in plugin_path.parents[:3]])
    if not kick:
        record(folder, status='skipped', reason=f'kick unavailable for {plugin_path}')
        return

    cfg, options = render_options(cmds, silica, args, plan)
    options = {key: value for key, value in options.items() if key not in ('device', 'exec_mode')}
    aa = arnold_reference.aa_samples(options['spp'])
    mtoa_version = cmds.pluginInfo('mtoa', q=True, version=True)
    ass, exr = folder / 'reference.ass', folder / 'reference.exr'
    record(folder, render=options, arnold_aa=aa, arnold_nominal_spp=aa ** 2, arnold_adaptive=False,
           cycles_adaptive=cfg['adaptive'], requested={'beauty': str(exr)}, mtoa_version=mtoa_version,
           kick=kick, kick_log=str(exr.with_suffix('.kick.log')))

    cache_dir = getattr(args, 'arnold_cache', None) if args is not None else None
    cache_key = None
    cache_settings = None
    if cache_dir and source is not None:
        bounces = cycles_render.integrator_settings(cfg)
        depths = {'GITotalDepth': bounces['max_bounce'], 'GIDiffuseDepth': bounces['max_diffuse_bounce'],
                  'GISpecularDepth': bounces['max_glossy_bounce'],
                  'GITransmissionDepth': bounces['max_transmission_bounce']}
        cache_settings = arnold_cache_settings(cfg, options, depths, aa,
                                               dependencies=scene_dependency_fingerprint(cmds),
                                               rendering_space=arnold_rendering_space(cmds))
        cache_key = kick_cache_key(scene_content_hash(source), mtoa_version, cache_settings)
        cached_exr = Path(cache_dir) / f'{cache_key}.exr'
        if cached_exr.is_file() and cached_exr.stat().st_size > 0:
            shutil.copy2(cached_exr, exr)
            record(folder, cached=True, cache_key=cache_key, cache_path=str(cached_exr),
                   arnold_depths=depths, render_wall_seconds=0.0)
            return

    start = time.monotonic()
    try:
        try:
            export_arnold_ass(cmds, cfg, options, ass, local, folder, aa=aa)
        finally:
            record(folder, export_seconds=round(time.monotonic() - start, 4))
        render_start = time.monotonic()
        try:
            bifrost_plugins = sorted(path for path in Path('/Applications/Autodesk/bifrost/maya2027').glob(
                '*/bifrost/arnold-*') if path.is_dir())
            arnold_reference.render_ass(
                kick, ass, exr, options['width'], options['height'], aa, clear_ocio=True,
                plugin_path=bifrost_plugins[-1] if bifrost_plugins else None)
        finally:
            record(folder, render_seconds=round(time.monotonic() - render_start, 4))
    finally:
        record(folder, render_wall_seconds=round(time.monotonic() - start, 4))
    if not exr.is_file() or not exr.stat().st_size:
        raise RuntimeError(f'kick did not produce {exr}')
    if cache_dir and cache_key:
        stored = _store_kick_cache(cache_dir, cache_key, exr, {
            'scene': str(source),
            'mtoa_version': mtoa_version,
            'render_settings': cache_settings,
            'cache_key': cache_key,
        })
        record(folder, cached=False, cache_key=cache_key, cache_path=str(stored))


def isolate_arnold_outputs(ass):
    """Route additional Arnold drivers into kick's working directory."""
    drivers = re.compile(r'^driver_\w+\s*\{.*?^\}', re.MULTILINE | re.DOTALL)
    filename = re.compile(r'^([ \t]*filename[ \t]+)(.+)$', re.MULTILINE)
    count = 0

    def relocate(match):
        nonlocal count
        count += 1

        def target(field):
            ext = re.search(r'\.[A-Za-z0-9]+$', field[2].strip().strip('"'))
            return f'{field[1]}"reference.driver-{count:03d}{ext[0] if ext else ".exr"}"'

        return filename.sub(target, match[0])

    text = ass.read_text(encoding='utf-8', errors='surrogateescape')
    text = re.sub(r'(?m)^[ \t]*input "defaultArnoldDenoiser"\n', '', text)
    ass.write_text(drivers.sub(relocate, text), encoding='utf-8', errors='surrogateescape')


def parse_stats(text):
    """Parse oiiotool's per-subimage counts and normalized channel values."""
    images, image = [], {}
    names = re.findall(r'^\s*channel list:\s*(.+)$', text, re.MULTILINE | re.IGNORECASE)
    for match in re.finditer(r'^\s*Stats\s+(\w+):\s*([^\n]+)', text, re.MULTILINE | re.IGNORECASE):
        key, data = match[1].lower(), match[2]
        if key == 'min':
            image = {}
            images.append(image)
        if not images:
            continue
        values, _, units = data.partition('(')
        if key in ('nancount', 'infcount', 'finitecount'):
            image[key] = [int(value) for value in values.split()]
        if key in ('min', 'max', 'avg'):
            integer_scale = re.search(r'\bof\s+(\d+)', units)
            scale = int(integer_scale[1]) if integer_scale else 1
            numbers = [float(value) / scale for value in values.split()]
            image[key] = [value if abs(value) < float('inf') else None for value in numbers]
    if not images or any('avg' not in image or 'finitecount' not in image for image in images):
        raise ValueError('Could not read channel statistics from oiiotool')
    for i, image in enumerate(images):
        channels = [name.strip() for name in names[i].split(',')] if i < len(names) else []
        rgb = [j for j, name in enumerate(channels) if name.upper() in ('R', 'G', 'B')]
        color = rgb or [j for j, name in enumerate(channels) if name.upper() not in ('A', 'ALPHA')]
        if not channels:
            color = list(range(min(3, len(image['avg']))))
        image['channels'] = channels
        image['nan_count'] = sum(image.get('nancount', ()))
        image['inf_count'] = sum(image.get('infcount', ()))
        image['mean'] = {name: avg for name, avg in zip(channels, image['avg'])} if channels else image['avg']
        for flag, value in (('fully_black', 0.0), ('fully_white', 1.0)):
            image[flag] = bool(color) and all(image['min'][j] == image['max'][j] == value
                                             and image['finitecount'][j] > 0 for j in color) and not (
                                                 image['nan_count'] or image['inf_count'])
    return images


def read_rgb(oiiotool, image, directory):
    from silica_pipeline import read_exr_pixels

    return read_exr_pixels(image, oiiotool, directory=directory).astype("float64")


def compare_rgb(cycles, arnold):
    import numpy as np

    if cycles.shape != arnold.shape:
        raise ValueError(f'Image sizes differ: Cycles {cycles.shape}, Arnold {arnold.shape}')

    def ratio(a, b):
        return round(float(a / b), 6) if abs(b) > 1e-12 else None

    valid = np.isfinite(cycles).all(axis=2) & np.isfinite(arnold).all(axis=2)
    weights = (0.2126, 0.7152, 0.0722)
    cy, ar = cycles @ weights, arnold @ weights
    h, w = cy.shape
    grid = []
    for row in range(4):
        cells = []
        for col in range(4):
            region = np.s_[row * h // 4:(row + 1) * h // 4, col * w // 4:(col + 1) * w // 4]
            mask = valid[region]
            cells.append(ratio(cy[region][mask].mean(), ar[region][mask].mean()) if mask.any() else None)
        grid.append(cells)
    if not valid.any():
        return dict(mean_rgb_ratio=[None] * 3, luminance_grid_ratios=grid, structure_correlation=None, valid_pixels=0)
    cy_log, ar_log = (np.log1p(50 * luma[valid].clip(0)) for luma in (cy, ar))
    correlation = (round(float(np.corrcoef(cy_log, ar_log)[0, 1]), 6)
                   if cy_log.std() > 0 and ar_log.std() > 0 else None)
    return dict(mean_rgb_ratio=[ratio(a, b) for a, b in zip(cycles[valid].mean(0), arnold[valid].mean(0))],
                luminance_grid_ratios=grid, structure_correlation=correlation, valid_pixels=int(valid.sum()))


def magenta_pixel_fraction(rgb):
    """Fraction, count and total of finite linear RGB pixels with R > 0.8, B > 0.8 and G < 0.1."""
    import numpy as np

    arr = np.asarray(rgb, dtype='float64')
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return 0.0, 0, 0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    finite = np.isfinite(r) & np.isfinite(g) & np.isfinite(b)
    total = int(arr.shape[0] * arr.shape[1])
    magenta = finite & (r > 0.8) & (b > 0.8) & (g < 0.1)
    count = int(magenta.sum())
    return (count / total if total else 0.0), count, total


def diagnostics(folder, inputs, sheet):
    import silica_pipeline as pipeline

    tool = pipeline.find_tool('oiiotool')
    if not tool:
        raise RuntimeError('oiiotool not found in the Cycles install or fallback locations')
    if sheet:
        if not inputs['tiles']:
            record(folder, status='skipped', reason='No rendered images available')
            return
        tiles, labels = [], []
        burn_labels = True
        for item in inputs['tiles']:
            img = Path(item['path'])
            tile = folder / f'tile-{len(tiles):03d}.png'
            channels = ['--ch', '1,1,1'] if 'cryptomatte' in item['label'] else ['--ch', 'R,G,B']
            if item['label'] == 'depth' and img.suffix != '.png':
                channels = ['--ch', '0,0,0']
            elif item['label'] == 'position' and img.suffix != '.png':
                channels = ['--ch', '0,1,2']
            # The named AOV previews already use Moldavite's display mapping.
            display = [] if img.suffix == '.png' else ['--clamp:min=0:max=1', '--powc', '0.4545']
            head = [tool, str(img), *channels, *display, '--fit:pad=1', '320x180']
            text = ['--text:x=8:y=22:size=16:color=1,1,1', item['label']]
            tail = ['-d', 'uint8', '-o', str(tile)]
            try:
                if burn_labels:
                    run = subprocess.run([*head, *text, *tail], capture_output=True, text=True)
                    if run.returncode and 'FreeType' in (run.stderr or '') + (run.stdout or ''):
                        # Moldavite's OpenImageIO is built without FreeType: no burned-in labels, the report lists them.
                        burn_labels = False
                    else:
                        sys.stderr.write(run.stderr or '')
                        run.check_returncode()
                if not burn_labels:
                    subprocess.run([*head, *tail], check=True)
            except subprocess.CalledProcessError as exc:
                item_finding = finding('warning', 'Contact-sheet tile failed', f'{img} · status {exc.returncode}',
                                       AREAS['contact_sheet'])
                record(folder, finding={**item_finding, 'traceback': traceback.format_exc()})
                continue
            tiles.append(str(tile))
            labels.append(item['label'])
        if not tiles:
            raise RuntimeError('No contact-sheet tiles could be generated')
        columns = min(4, len(tiles))
        grid = f'{columns}x{(len(tiles) + columns - 1) // columns}'
        output = folder / 'contact_sheet.png'
        subprocess.run([tool, *tiles, '--mosaic', grid, '-d', 'uint8', '-o', str(output)], check=True)
        record(folder, contact_sheet=str(output), labels=labels, labels_burned=burn_labels)
        return
    for item in inputs['images']:
        path = Path(item['path'])
        try:
            output = subprocess.run([tool, '-a', '-v', '--info', '--stats', str(path)], capture_output=True,
                                    text=True, check=True)
            if output.stderr:
                print(output.stderr, end='', file=sys.stderr)
            stats = parse_stats(output.stdout)
            first = stats[0]
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            record(folder, image_stat={str(path): {'error': str(exc), 'traceback': traceback.format_exc(),
                                                   'exit_status': getattr(exc, 'returncode', None),
                                                   'stderr': getattr(exc, 'stderr', None)}})
        else:
            is_cycles_beauty_exr = (
                item['layer'] == 'beauty'
                and item.get('stage') != 'arnold'
                and path.suffix.lower() == '.exr'
            )
            need_flat = item['layer'] == 'beauty' and (first['fully_black'] or first['fully_white'])
            if is_cycles_beauty_exr or need_flat:
                try:
                    rgb = read_rgb(tool, path, folder)
                except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                    if need_flat:
                        first.update(fully_black=None, fully_white=None, flat_check_error=str(exc))
                    if is_cycles_beauty_exr:
                        first['magenta_check_error'] = str(exc)
                else:
                    if need_flat:
                        first.update(fully_black=bool((rgb == 0).all()), fully_white=bool((rgb == 1).all()))
                    if is_cycles_beauty_exr:
                        frac, count, total = magenta_pixel_fraction(rgb)
                        first.update(magenta_fraction=round(frac, 6), magenta_pixels=count, total_pixels=total)
            record(folder, image_stat={str(path): {'subimages': stats}})
    if inputs.get('compare'):
        cy, ar = (read_rgb(tool, path, folder) for path in inputs['compare'].values())
        record(folder, arnold_comparison=compare_rgb(cy, ar))


def open_scene(cmds, folder, work, copy):
    cmds.file(prompt=False)
    cmds.workspace(str(work), openWorkspace=True)
    try:
        cmds.file(str(copy), open=True, executeScriptNodes=False)
    except RuntimeError as exc:
        # Maya can open a usable scene while reporting missing references or plug-ins.
        if Path(cmds.file(q=True, sceneName=True)).resolve() != copy:
            raise
        record(folder, open_error=str(exc), open_traceback=traceback.format_exc())
    cmds.workspace(str(work), openWorkspace=True)


def scene_worker(config, folder, args):
    from maya import cmds

    import cycles_render as cycles
    import silica_maya as silica

    stage = config['stage']
    source, copy, work = (Path(config[key]) for key in ('source', 'copy', 'work'))
    open_scene(cmds, folder, work, copy)
    local = LocalTextures(cmds, source, folder / 'textures')
    local.require_staged()
    record(folder, scratch_tree=str(local.scratch))
    if stage == 'inventory':
        inventory(cmds, silica, cycles, source, copy, folder)
    elif stage == 'structure':
        structure_stage(cmds, silica, cycles, args, folder, config.get('plan'), local, source)
    elif stage == 'arnold':
        arnold_stage(cmds, silica, args, folder, config.get('plan'), local, source)
    else:
        with ExitStack() as stack:
            local.install(stack)
            if stage == 'ipr':
                ipr(cmds, silica, cycles, args, folder, local)
            elif stage == 'sequence_shelf':
                sequence(cmds, silica, cycles, args, folder, None, stack, local, shelf=True)
            else:
                observer = DriverLog(folder)
                proxy = SimpleNamespace(run=observer.run)
                stack.enter_context(patch.object(cycles, 'subprocess', proxy))
                stack.enter_context(patch.object(silica.sequence, 'subprocess', proxy))
                if stage == 'sequence':
                    sequence(cmds, silica, cycles, args, folder, observer, stack, local)
                else:
                    still(cmds, silica, args, folder, stage)


def worker(config_file, *, gui=False):
    import faulthandler

    config = json.loads(config_file.read_text())
    stage = config['stage']
    folder = config_file.parent
    args = SimpleNamespace(**config['options'])
    if hasattr(signal, 'SIGUSR1'):
        faulthandler.register(signal.SIGUSR1, all_threads=True)
        record(folder, can_dump_stack=True)
    sys.path.insert(0, str(PROJECT / 'maya_scripts'))
    status = 0
    try:
        if stage in ('images', 'contact_sheet'):
            diagnostics(folder, config['inputs'], stage == 'contact_sheet')
            return 0
        if gui:
            scene_worker(config, folder, args)
            return 0
        import maya.standalone

        maya.standalone.initialize(name='python')
        try:
            scene_worker(config, folder, args)
        finally:
            maya.standalone.uninitialize()
    except UnstagedTextures as exc:
        record(folder, status='refused', error=str(exc))
        print(exc, file=sys.stderr, flush=True)
        status = 1
    except Exception as exc:
        record(folder, error=str(exc), traceback=traceback.format_exc())
        traceback.print_exc()
        status = 1
    return status


def gui_worker(config_file):
    from PySide6 import QtCore

    def run():
        status = 1
        try:
            status = worker(Path(config_file), gui=True)
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            os._exit(status)

    QtCore.QTimer.singleShot(4000, run)


def stage_command(stage, settings, options):
    script = Path(__file__).resolve()
    if stage != 'sequence_shelf':
        return [sys.executable, str(script), '--_worker', str(settings)]
    interpreter = Path(sys.executable).resolve()
    configured = options.get('maya_gui')
    if configured:
        candidates = [Path(configured).expanduser().resolve()]
    else:
        candidates = [interpreter.parent / 'Maya', interpreter.parent / 'maya',
                      interpreter.parent.parent / 'MacOS' / 'Maya']
    executable = next((path for path in candidates if path.is_file() and os.access(path, os.X_OK)), None)
    if executable is None:
        raise OSError('Maya GUI executable unavailable for the shelf stage. Set --maya-gui PATH.')
    code = (f'import sys; sys.path.insert(0, {str(script.parent)!r}); '
            f'import production_scene_check as check; check.gui_worker({str(settings)!r})')
    return [str(executable), '-command', f'python({json.dumps(code, ensure_ascii=False)})']


def stop_process(proc, folder):
    if proc.poll() is None and hasattr(signal, 'SIGUSR1'):
        state, _ = collect_events(folder)
        if state.get('can_dump_stack'):
            try:
                proc.send_signal(signal.SIGUSR1)
                time.sleep(0.15)
            except ProcessLookupError:
                pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def log_lines(paths, pattern):
    matches = []
    for path in paths:
        if path.is_file():
            with path.open(errors='replace') as stream:
                matches.extend({'log': str(path), 'line': i, 'text': line.strip()}
                               for i, line in enumerate(stream, 1) if pattern.search(line))
    return matches


def sequence_driver_evidence(result, findings, stage='sequence'):
    drivers_by_frame = {}
    for driver in result.get('drivers', []):
        drivers_by_frame.setdefault(driver.get('frame'), []).append(driver)

    def flag(command, name):
        try:
            return float(command[command.index(name) + 1])
        except (ValueError, IndexError):
            return None

    bad_shutter, missing_samples, probes, probed_frames = [], [], [], []
    for frame in result.get('frames', []):
        drivers = drivers_by_frame.get(frame['frame'], [])
        frame['driver_peak_rss_bytes'] = max((d['peak_rss_bytes'] for d in drivers if d['peak_rss_bytes'] is not None),
                                             default=None)
        frame['driver_wall_seconds'] = round(sum(d.get('wall_seconds', 0) for d in drivers), 4) if drivers else None
        expected = result['settings'].get('effective_shutter', result['settings']['shutter'])
        expected_offset = result['settings'].get('effective_shutter_offset', 0.0)
        frame['driver_motion'] = [{'driver_id': d['id'], 'time': flag(d['command'], '--time'),
                                   'shutter': flag(d['command'], '--shutter'),
                                   'shutter_offset': flag(d['command'], '--shutter-offset')} for d in drivers]
        if any((expected > 0 and (entry['time'] != frame['frame'] or entry['shutter'] is None))
               or abs((entry['shutter'] or 0) - expected) > 1e-6
               or abs((entry['shutter_offset'] or 0) - expected_offset) > 1e-6 for entry in frame['driver_motion']):
            bad_shutter.append(frame['frame'])
        evidence = frame.get('deformation_blur')
        if evidence is None:
            continue
        probed_frames.append(frame['frame'])
        for mesh in evidence['meshes']:
            probes.append(mesh)
            if not mesh['has_shutter_samples']:
                missing_samples.append(f"{mesh['shape']} at {frame['frame']}")
    counts = deformation_counts(probes)
    result['deformation_blur'] = {'frames_probed': probed_frames, **counts}
    if bad_shutter:
        findings.append(finding('missing feature', 'Sequence driver did not receive the expected shutter',
                                f'Frames {bad_shutter}', AREAS[stage], len(bad_shutter)))
    if missing_samples:
        findings.append(finding('warning', 'Deformed mesh shutter samples missing in the sequence USD',
                                ', '.join(missing_samples), AREAS[stage], len(missing_samples)))
    if probes and counts['meshes_with_shutter_samples'] == len(probes) and not counts['meshes_with_point_motion']:
        findings.append(finding('warning', 'Sequence probes found no point motion inside the shutter',
                                f'{len(probes)} mesh/frame probes had three equal samples.', AREAS[stage]))


def run_stage(stage, run, config, findings, **extra):
    folder = run / stage
    folder.mkdir()
    for name in ('tmp', 'prefs', 'cache'):
        (folder / name).mkdir()
    settings = folder / 'config.json'
    write_json(settings, {**config, **extra, 'stage': stage})
    env = dict(os.environ, MAYA_APP_DIR=str(folder / 'prefs'), MAYA_PROJECT=config['work'],
               MAYA_SKIP_USERSETUP_PY='1', MAYA_DISABLE_CIP='1', MAYA_DISABLE_CER='1',
               TMPDIR=str(folder / 'tmp'), TMP=str(folder / 'tmp'), TEMP=str(folder / 'tmp'),
               XDG_CACHE_HOME=str(folder / 'cache'), PYTHONDONTWRITEBYTECODE='1',
               ARNOLD_ADP_DISABLE=os.environ.get('ARNOLD_ADP_DISABLE', '1'),
               PYTHONUNBUFFERED='1', PYTHONFAULTHANDLER='1')
    log = folder / 'stage.log'
    timeout = config['options']['stage_timeout']
    start = time.monotonic()
    exit_status, timed_out, launch_traceback = None, False, None
    print(f'[scene check] {stage}', flush=True)
    try:
        with log.open('wb') as stream:
            proc = subprocess.Popen(stage_command(stage, settings, config['options']),
                                    env=env, cwd=config['work'], stdin=subprocess.DEVNULL, stdout=stream,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            try:
                exit_status = proc.wait(timeout=timeout)
                if exit_status:
                    stop_process(proc, folder)
            except subprocess.TimeoutExpired:
                timed_out = True
                stop_process(proc, folder)
                exit_status = proc.returncode
            except BaseException:
                stop_process(proc, folder)
                raise
    except OSError as exc:
        launch_error = str(exc)
        launch_traceback = traceback.format_exc()
    result, stage_findings = collect_events(folder)
    findings.extend(stage_findings)
    duration = round(time.monotonic() - start, 4)
    result.update(log=str(log), wall_seconds=duration, exit_status=exit_status, stage_timeout_seconds=timeout)
    result.pop('can_dump_stack', None)
    frame_attempts = result.get('frames', []) if stage in SEQUENCES else ()
    for frame in frame_attempts:
        frame_start = frame.pop('started_monotonic', None)
        if frame_start is not None and 'wall_seconds' not in frame and frame['status'] in ('exporting', 'rendering'):
            frame['wall_seconds'] = round(time.monotonic() - frame_start, 4)
    if timed_out:
        result['status'] = 'timed out'
        result['traceback_log'] = str(log)
        for frame in frame_attempts:
            if frame['status'] in ('exporting', 'rendering'):
                frame['status'] = f"timed out while {frame['status']}"
        findings.append(finding('slow', f'{stage} timed out', f'{duration:.2f} s with a {timeout} s limit. {log}',
                                AREAS[stage], duration))
    elif result.get('status') == 'refused':
        findings.append(finding('warning', f'{stage} refused an unstaged scene', result['error'], AREAS[stage]))
    elif exit_status != 0:
        result['status'] = 'failed' if exit_status is None or exit_status > 0 else 'crashed'
        if launch_traceback:
            result.update(error=launch_error, traceback=launch_traceback)
        category = 'warning' if stage in ('arnold', 'images', 'contact_sheet') else 'crash'
        if 'traceback' not in result:
            result['traceback_log'] = str(log)
        findings.append(finding(category, f'{stage} {result["status"]}',
                                f"Status {exit_status} after {duration:.2f} s. {result.get('error', '')} {log}", AREAS[stage]))
    else:
        result.setdefault('status', 'ok')
    if result.get('open_error'):
        findings.append(finding('warning', f'{stage} opened with Maya errors',
                                f"{result['open_error']} · {log}", 'Maya references and scene plug-ins'))
    if stage == 'arnold' and result['status'] == 'skipped' and result.get('reason'):
        findings.append(finding('warning', 'Arnold reference unavailable', result['reason'], AREAS[stage]))
    if stage == 'structure' and result['status'] == 'skipped' and result.get('reason'):
        findings.append(finding('warning', 'Structural parity check unavailable', result['reason'], AREAS[stage]))
    if stage == 'ipr' and result['status'] == 'skipped':
        findings.append(finding('missing feature', 'Auto-IPR unavailable in mayapy', result['reason'], AREAS[stage]))
    logs = [log]
    for driver in result.get('drivers', []):
        logs.extend((Path(driver['stdout']), Path(driver['stderr'])))
    if result.get('kick_log'):
        logs.append(Path(result['kick_log']))
    if stage == 'sequence_shelf' and result.get('summary'):
        logs.append(Path(result['summary']['log_path']))
    if result.get('drivers'):
        rss = [driver['peak_rss_bytes'] for driver in result['drivers'] if driver['peak_rss_bytes'] is not None]
        result['driver_peak_rss_bytes'] = max(rss, default=None)
    if stage in SEQUENCES:
        sequence_driver_evidence(result, findings, stage)
    result['warnings_printed'] = log_lines(logs, WARNING_LINE)
    return result


def catalog_outputs(stage, result, folder, findings):
    requested = result.get('requested', {})
    frames = requested.items() if stage in SEQUENCES else [(None, requested)]
    descriptors = {}
    for frame, paths in frames:
        flat = {key: path for key, path in paths.items() if isinstance(path, str)}
        for kind in ('aovs', 'light_groups'):
            flat.update({f'{kind}/{name}': path for name, path in paths.get(kind, {}).items()})
        for layer, path in flat.items():
            descriptors[path] = {'layer': layer, 'frame': int(frame) if frame is not None else None}
    if stage in SEQUENCES:
        by_stem = {Path(paths['beauty']).stem: int(frame) for frame, paths in requested.items()}
    for directory in (folder, folder / 'aovs'):
        if directory.is_dir():
            for path in sorted(directory.iterdir()):
                # '._name' files are macOS AppleDouble metadata on exFAT / FAT volumes, not images.
                if (path.is_file() and not path.name.startswith('._')
                        and path.suffix.lower() in ('.exr', '.png', '.jpg', '.jpeg', '.tif', '.tiff', '.webp')):
                    frame = by_stem.get('.'.join(path.name.split('.')[:2])) if stage in SEQUENCES else None
                    descriptors.setdefault(str(path), dict(layer=path.stem, frame=frame))
    files = []
    for name, info in descriptors.items():
        path = Path(name)
        size = path.stat().st_size if path.is_file() else 0
        files.append(dict(path=name, bytes=size, exists=size > 0, **info))
    result['outputs'] = files
    if stage in SEQUENCES:
        outputs_by_frame = {}
        for item in files:
            outputs_by_frame.setdefault(item['frame'], []).append(item)
        for frame in result.get('frames', []):
            frame['outputs'] = outputs_by_frame.get(frame['frame'], [])
    missing = [item for item in files if not item['exists'] and '/' in item['layer']]
    if missing and (result.get('drivers') or result['status'] == 'ok'):
        names = ', '.join(str(Path(item['path']).relative_to(folder)) for item in missing)
        findings.append(finding('missing feature', f'{stage} is missing requested render passes',
                                f'{len(missing)} missing. {names}', AREAS[stage], len(missing)))


def warning_area(label):
    if label.startswith('material '):
        return 'cycles_materials.scene_materials'
    if label.startswith('light ') or label == 'mesh lights':
        return 'maya_usd_lights.author_lights / cycles_render._author_mesh_lights'
    return {'aovs': 'cycles_render.supported_aovs', 'scene': 'cycles_render.scene_warnings',
            'curves': 'cycles_render._author_curve_shapes',
            'objects': 'cycles_render._author_object_flags', 'meshes': 'cycles_render._author_subdivision',
            'light groups': 'cycles_render.prepare_cycles_job / silica_maya._cycles_frame_warnings'}.get(
                label, 'Cycles final-frame and sequence export')


def add_scene_findings(stages, findings):
    inventory_result = stages['inventory']
    plugins = [plug['name'] for plug in inventory_result.get('maya', {}).get('required_plugins', []) if plug['missing']]
    if plugins:
        findings.append(finding('missing feature', 'Required Maya plug-ins did not load',
                                f'{len(plugins)} missing. {", ".join(plugins)}', AREAS['inventory'], len(plugins)))
    textures = inventory_result.get('file_textures', {})
    if textures.get('missing'):
        paths = ', '.join(f"{item['node']} ({item['path'] or 'empty path'})"
                          for item in textures['nodes'] if item['missing'])
        findings.append(finding('missing feature', 'File textures missing on disk',
                                f"{textures['missing']}/{textures['count']} file nodes. {paths}",
                                'cycles_textures._resolve_source / cycles_materials._texture_input', textures['missing']))

    warnings, locations = {}, {}
    for name, stage in stages.items():
        for warning in stage.get('warnings_printed', []):
            text = warning['text']
            match = re.search(r'\[Moldavite\] Cycles: (.+?): (.+)$', text)
            if match:
                label, message = match.groups()
            else:
                label, message = '', text
            warnings.setdefault((label, message), set()).add(name)
            locations.setdefault((label, message), f"{warning['log']} line {warning['line']}")
    for message in inventory_result.get('pre_export_scene_warnings', []):
        warnings.setdefault(('scene', message), set()).add('pre-export inventory')
        locations.setdefault(('scene', message), str(Path(inventory_result['log']).with_name('events.jsonl')))
    for (label, message), sources in warnings.items():
        missing_feature = label in ('aovs', 'light groups') or re.search(
            r'\b(?:omit\w*|unsupported|does not support|is ignored|not translated|not exported|'
            r'cannot render|not carried|renders full lighting)\b', message, re.IGNORECASE)
        category = 'missing feature' if label and missing_feature else 'warning'
        origin = ', '.join(sorted(sources))
        area = warning_area(label) if label else ' / '.join(AREAS[name] for name in sorted(sources))
        context = f'{label} · {origin}' if label else origin
        findings.append(finding(category, message, f'{context} · {locations[label, message]}', area))


def image_inputs(stages):
    images, tiles, compare = [], [], {}
    passes_with_outputs = {item['layer'] for item in stages.get('aovs', {}).get('outputs', []) if item['exists']}
    for stage in ('final', 'aovs', *SEQUENCES, 'arnold'):
        result = stages.get(stage, {})
        files = [item for item in result.get('outputs', []) if item['exists']]
        images.extend({**item, 'stage': stage} for item in files)
        actual_paths = {item['path'] for item in files}
        for item in files:
            path, layer = Path(item['path']), item['layer']
            if stage in SEQUENCES:
                continue
            if layer == 'beauty':
                preview = result.get('render_state', {}).get('png')
                labels = {'final': 'Cycles beauty', 'aovs': 'Cycles with passes', 'arnold': 'Arnold beauty'}
                tiles.append({'path': preview if preview in actual_paths else str(path), 'label': labels[stage]})
                # The scene-linear EXR only: final also lists its display PNG under 'beauty', and a
                # PNG against Arnold's EXR read as Cycles about 2x Arnold (24 Nov 2026).
                if stage in ('final', 'arnold') and path.suffix.lower() == '.exr' and stage not in compare:
                    compare[stage] = str(path)
            elif layer.startswith(('aovs/', 'light_groups/')) and (stage == 'aovs' or layer not in passes_with_outputs):
                preview = str(path.with_suffix('.png'))
                tiles.append({'path': preview if preview in actual_paths else str(path), 'label': layer.split('/', 1)[1]})
    return {'images': images, 'tiles': tiles, 'compare': compare if len(compare) == 2 else {}}


def attach_image_stats(stages, findings):
    stats = stages['images'].get('image_stats', {})
    for stage in ('final', 'aovs', *SEQUENCES, 'arnold'):
        for item in stages.get(stage, {}).get('outputs', []):
            path = item['path']
            if path not in stats:
                continue
            item['image_stats'] = stats[path]
            if 'error' in stats[path]:
                category = 'wrong image' if stage != 'arnold' and stats[path].get('exit_status') else 'warning'
                findings.append(finding(category, 'Image statistics could not be read',
                                        f"{path} · {item['bytes']} bytes · {stats[path]['error']}", AREAS[stage]))
                continue
            layers = stats[path]['subimages']
            nonfinite = sum(layer['nan_count'] + layer['inf_count'] for layer in layers)
            if nonfinite:
                findings.append(finding(
                    'warning' if stage == 'arnold' else 'wrong image',
                    'Nonfinite image samples',
                    f'{path} · {nonfinite} NaN/Inf values across {len(layers)} subimages',
                    AREAS[stage], nonfinite,
                    priority=None if stage == 'arnold' else 'P1',
                    kind=None if stage == 'arnold' else 'nonfinite_pixels',
                ))
            if item['layer'] == 'beauty' and stage != 'arnold':
                magenta_frac = layers[0].get('magenta_fraction')
                if magenta_frac is not None and magenta_frac > MAGENTA_THRESHOLD:
                    findings.append(finding(
                        'wrong image',
                        'Magenta pixels in Cycles beauty',
                        f"{path} · {layers[0].get('magenta_pixels', 0)}/{layers[0].get('total_pixels', 0)} pixels "
                        f"({magenta_frac:.3%} > {MAGENTA_THRESHOLD:.1%})",
                        AREAS[stage], max(1, int(layers[0].get('magenta_pixels', 1))),
                        priority='P1', kind='magenta_pixels',
                    ))
            for color in ('black', 'white'):
                if item['layer'] == 'beauty' and stage != 'arnold' and layers[0][f'fully_{color}']:
                    findings.append(finding('wrong image', f'Beauty is fully {color}',
                                            f"{path} · {layers[0]['finitecount'][0]} pixels · mean {layers[0]['mean']}",
                                            AREAS[stage]))


def frame_range(value):
    match = re.fullmatch(r'(-?\d+)-(-?\d+)', value)
    if not match or int(match[1]) > int(match[2]):
        raise argparse.ArgumentTypeError('expected an inclusive frame range A-B with A <= B')
    return int(match[1]), int(match[2])


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return number


def load_character_inventory(scene, findings):
    path = scene.parent.parent / 'character.json'
    if not path.is_file():
        return None
    try:
        character = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(character, dict):
            raise ValueError('expected a JSON object')
    except (OSError, ValueError) as exc:
        findings.append(finding('warning', 'Character inventory could not be loaded', f'{path} · {exc}', AREAS['inventory']))
        return None
    if (paths := character.get('external_texture_paths')):
        findings.append(finding('wrong image', 'Character textures point outside scratch',
                                f'{path} · {", ".join(paths)}', AREAS['inventory'], len(paths)))
    matches = [item for item in character.get('file_textures', []) if item.get('retargeted_by_name_only')]
    if matches:
        evidence = '; '.join(f"{item['node']} ({item['imported_path']} → {item['path']})" for item in matches)
        findings.append(finding('warning', 'Character textures retargeted by basename only', evidence,
                                'prodtest_character.StagedTextures.resolve', len(matches)))
    return character


OPTIONAL_STAGES = ('final', 'structure', 'aovs', *SEQUENCES, 'ipr', 'arnold')


def stage_list(value):
    stages = tuple(name.strip() for name in value.split(',') if name.strip())
    unknown = sorted(set(stages) - set(OPTIONAL_STAGES))
    if unknown or not stages:
        raise argparse.ArgumentTypeError(f"unknown stage(s) {', '.join(unknown) or value!r}; "
                                         f"choose from {', '.join(OPTIONAL_STAGES)}")
    return stages


def _checked_cache_dir(cache_dir, scene_supplied, scene_source):
    resolved = Path(cache_dir).expanduser().resolve()
    if any(resolved.is_relative_to(folder) for folder in (scene_supplied.parent.resolve(), scene_source.parent)):
        raise ValueError(f'--arnold-cache must be outside the scene folder: {resolved}')
    if within(resolved, (Path.home() / 'Documents').resolve()):
        raise ValueError(f'--arnold-cache must be outside Documents: {resolved}')
    return resolved


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('scene')
    parser.add_argument('out_dir')
    parser.add_argument('--camera')
    parser.add_argument('--frames', type=frame_range, metavar='A-B',
                        help='inclusive sequence range, e.g. 1-48 (use --frames=-2-0 for negatives)')
    parser.add_argument('--width', type=positive_int, help='preserve the scene resolution aspect')
    parser.add_argument('--spp', type=positive_int)
    parser.add_argument('--device', choices=('cpu', 'metal'))
    parser.add_argument('--maya-gui', metavar='PATH', help='Maya executable for the shelf sequence stage')
    parser.add_argument('--arnold', action='store_true')
    parser.add_argument('--arnold-cache', metavar='DIR',
                        help='cache folder for kick reference EXRs keyed by scene hash, MtoA version and settings')
    parser.add_argument('--whitelist', metavar='PATH',
                        help=f'structural parity whitelist JSON (default: {DEFAULT_WHITELIST})')
    parser.add_argument('--stage-timeout', type=positive_int, default=900, metavar='SECONDS')
    parser.add_argument('--only', type=stage_list, metavar='A,B',
                        help=f"run only these stages after the inventory: {','.join(OPTIONAL_STAGES)}")
    args = parser.parse_args(argv)
    try:
        source, out = checked_paths(args.scene, args.out_dir)
        if args.arnold_cache:
            args.arnold_cache = str(_checked_cache_dir(args.arnold_cache, Path(args.scene).expanduser().absolute(), source))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    out.mkdir(parents=True, exist_ok=True)
    scene_dir = out / 'scene'
    scene_dir.mkdir(exist_ok=True)
    work = out / 'work'
    work.mkdir(exist_ok=True)
    # Exclusive creation avoids following an existing link or overwriting another scene copy.
    copy = scene_dir / source.name
    try:
        stream = copy.open('xb')
    except FileExistsError:
        stream = tempfile.NamedTemporaryFile(dir=scene_dir, prefix=f'{source.stem}-', suffix=source.suffix, delete=False)
        copy = Path(stream.name)
    with stream, source.open('rb') as original:
        shutil.copyfileobj(original, stream)
    with (work / 'workspace.mel').open('x', encoding='utf-8') as stream:
        stream.write('workspace -fr "scene" "scenes";\nworkspace -fr "sourceImages" "sourceimages";\n'
                     'workspace -fr "images" "images";\n')
    run = Path(tempfile.mkdtemp(prefix='check-', dir=out))
    config = dict(source=str(source), copy=str(copy), work=str(work), options=vars(args))
    stages, findings = {}, []
    character = load_character_inventory(source, findings)
    refused = False
    scene_hash = None
    for stage in ('inventory', 'final', 'structure', 'aovs', *SEQUENCES, 'ipr', 'arnold'):
        if refused:
            stages[stage] = {'status': 'skipped', 'reason': 'Scene refused by the staging check'}
            continue
        if stage == 'arnold' and not args.arnold:
            stages[stage] = {'status': 'skipped', 'reason': '--arnold omitted'}
            continue
        if args.only is not None and stage != 'inventory' and stage not in args.only:
            stages[stage] = {'status': 'skipped', 'reason': '--only omitted it'}
            continue
        if stage == 'arnold' and args.arnold_cache:
            struct = stages.get('structure', {})
            mtoa_ver = struct.get('mtoa_version')
            arnold_settings = struct.get('arnold_settings')
            if mtoa_ver and arnold_settings:
                if scene_hash is None:
                    scene_hash = scene_content_hash(source)
                key = kick_cache_key(scene_hash, mtoa_ver, arnold_settings)
                cached_exr = Path(args.arnold_cache) / f'{key}.exr'
                if cached_exr.is_file() and cached_exr.stat().st_size > 0:
                    folder = run / 'arnold'
                    folder.mkdir(exist_ok=True)
                    target_exr = folder / 'reference.exr'
                    shutil.copy2(cached_exr, target_exr)
                    result = stages['arnold'] = {
                        'status': 'ok',
                        'cached': True,
                        'cache_key': key,
                        'cache_path': str(cached_exr),
                        'mtoa_version': mtoa_ver,
                        'arnold_aa': arnold_settings['arnold_aa'],
                        'arnold_nominal_spp': arnold_settings['arnold_aa'] ** 2,
                        'arnold_depths': arnold_settings['depths'],
                        'requested': {'beauty': str(target_exr)},
                        'wall_seconds': 0.0,
                    }
                    catalog_outputs('arnold', result, folder, findings)
                    continue
        result = stages[stage] = run_stage(stage, run, config, findings, plan=stages.get('final', {}).get('render'))
        refused = result['status'] == 'refused'
        if stage not in ('inventory', 'ipr', 'structure'):
            catalog_outputs(stage, result, run / stage, findings)
    inputs = image_inputs(stages)
    for stage in ('images', 'contact_sheet'):
        stages[stage] = ({'status': 'skipped', 'reason': 'Scene refused by the staging check'} if refused
                         else run_stage(stage, run, config, findings, inputs=inputs))
    sheet = stages['contact_sheet'].get('contact_sheet')
    if sheet:
        Path(sheet).replace(out / 'contact_sheet.png')
        stages['contact_sheet']['contact_sheet'] = str(out / 'contact_sheet.png')
    add_scene_findings(stages, findings)
    attach_image_stats(stages, findings)
    report = dict(scene=str(source), scene_copy=str(copy), workspace=str(work), options=vars(args),
                  stages=stages, findings=findings)
    if character is not None:
        report['character_inventory'] = character
    write_report(out, report)
    print(out / 'report.md')
    return int(refused)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--_worker':
        sys.exit(worker(Path(sys.argv[2])))
    sys.exit(main())
