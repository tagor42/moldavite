"""Pure-Python tests for production scene check reports and output safety."""

import json
import subprocess
import sys
import unittest
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import production_scene_check as check
import analyze_cycles_viewport as viewport
from maya_scripts import cycles_render


class ProductionSceneCheckTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / 'project' / 'scenes' / 'shot.ma'
        self.source.parent.mkdir(parents=True)
        self.source.write_text('//Maya ASCII 2027ff03 scene\n')
        self.out = self.root / 'results'

    def test_refuses_output_in_scene_folder_before_creating_it(self):
        inside = self.source.parent / 'not-created'
        for path in (self.source.parent, inside, self.source.parent / 'x' / '..' / 'inside'):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, 'outside the scene folder'):
                check.checked_paths(self.source, path)
        self.assertFalse(inside.exists())
        self.assertEqual(check.checked_paths(self.source, self.out), (self.source.resolve(), self.out.resolve()))

    def test_refuses_links_into_scene_and_redirected_workspace(self):
        link = self.root / 'linked-output'
        link.symlink_to(self.source.parent, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'outside the scene folder'):
            check.checked_paths(self.source, link / 'new')
        self.out.mkdir()
        for name in ('scene', 'work'):
            with self.subTest(name=name):
                path = self.out / name
                path.symlink_to(self.source.parent, target_is_directory=True)
                with self.assertRaisesRegex(ValueError, 'real directory'):
                    check.checked_paths(self.source, self.out)
                path.unlink()

    def texture_cmds(self, **attributes):
        cmds = Mock()
        cmds.ls.return_value = ['file1']
        cmds.getAttr.side_effect = lambda plug, **kwargs: attributes.get(plug.split('.', 1)[1])
        cmds.setAttr.side_effect = lambda plug, value, **kwargs: attributes.update({plug.split('.', 1)[1]: value})
        cmds.workspace.side_effect = lambda expandName: str(self.out / expandName)
        cmds.referenceQuery.return_value = False
        return cmds

    def test_file_paths_guard_rejects_documents_and_external_udim_tiles(self):
        docs = self.root / 'home' / 'Documents'
        docs.mkdir(parents=True)
        original = docs / 'original.exr'
        original.touch()
        textures = self.source.parent.parent / 'textures'
        textures.mkdir()
        (textures / 'skin.1001.exr').touch()
        (textures / 'skin.1002.exr').symlink_to(original)
        values = [
            (str(original), None), (str(self.root / 'unrelated.exr'), None),
            (str(textures / 'skin.1001.exr'), str(textures / 'skin.<UDIM>.exr')),
            ('Z:/outside/external.exr', None), ('../../../outside.tif', None),
        ]
        with patch.object(Path, 'home', return_value=docs.parent):
            for raw, pattern in values:
                with self.subTest(raw=raw), self.assertRaisesRegex(check.UnstagedTextures, 'only run on staged copies'):
                    cmds = self.texture_cmds(fileTextureName=raw, computedFileTextureNamePattern=pattern)
                    check.TexturePaths(cmds, self.source.resolve()).require_staged()

    def test_retarget_copies_real_udim_tiles_into_stage_and_preserves_color(self):
        project = self.source.parent.parent.resolve()
        (project / 'workspace.mel').touch()
        textures = project / 'sourceimages'
        textures.mkdir()
        for name in ('skin.1001.tif', 'skin.1002.tif', '._skin.1002.tif'):
            (textures / name).write_bytes(name.encode())
        cmds = self.texture_cmds(fileTextureName='skin.1001.tif', computedFileTextureNamePattern='skin.<UDIM>.tif',
                                 colorSpace='Raw', ignoreColorSpaceFileRules=False)
        local = check.LocalTextures(cmds, self.source.resolve(), self.out / 'textures')
        local.retarget_file_nodes()
        target = Path(cmds.getAttr('file1.fileTextureName'))
        self.assertTrue(target.is_relative_to(self.out / 'textures'))
        self.assertEqual(target.name, 'skin.1001.tif')
        self.assertEqual(sorted(path.name for path in target.parent.iterdir()), ['skin.1001.tif', 'skin.1002.tif'])
        self.assertEqual(cmds.getAttr('file1.colorSpace'), 'Raw')
        self.assertFalse(cmds.getAttr('file1.ignoreColorSpaceFileRules'))
        self.assertEqual(check.texture_matches(textures / '._skin.1002.tif'), [])

    def test_unsafe_inventory_prevents_render_workers_and_exits_nonzero(self):
        def refuse(stage, run, config, findings, **extra):
            return {'status': 'refused', 'error': 'These tools only run on staged copies.'}

        with patch.object(check, 'run_stage', side_effect=refuse) as run, redirect_stdout(StringIO()):
            self.assertEqual(check.main([str(self.source), str(self.out), '--arnold']), 1)
        self.assertEqual([call.args[0] for call in run.call_args_list], ['inventory'])
        report = json.loads((self.out / 'report.json').read_text())
        self.assertEqual(report['stages']['sequence_shelf']['status'], 'skipped')

    def test_report_ranks_findings_and_replaces_a_link_safely(self):
        self.out.mkdir()
        unrelated = self.root / 'unrelated.json'
        unrelated.write_text('keep this')
        (self.out / 'report.json').symlink_to(unrelated)
        findings = [check.finding(category, title, 'beauty.exr · 9 pixels', 'Cycles', impact)
                    for category, title, impact in [('slow', 'Timed out', 900), ('wrong image', 'Black', 1),
                                                     ('warning', 'Output warning', 1), ('crash', 'Driver exited', 1),
                                                     ('wrong image', 'NaNs', 9), ('missing feature', 'Pass missing', 2)]]
        original = [item['title'] for item in findings]
        report = {'scene': str(self.source), 'stages': {'final': {'status': 'ok', 'wall_seconds': 1.125}},
                  'findings': findings}
        check.write_report(self.out, report)
        self.assertEqual(unrelated.read_text(), 'keep this')
        expected = ['Driver exited', 'NaNs', 'Black', 'Pass missing', 'Timed out', 'Output warning']
        data = json.loads((self.out / 'report.json').read_text())
        self.assertEqual([item['title'] for item in data['findings']], expected)
        self.assertEqual([item['title'] for item in findings], original)
        markdown = (self.out / 'report.md').read_text()
        self.assertIn('| final | ok | 1.12 s |', markdown)
        self.assertIn('beauty.exr · 9 pixels', markdown)
        self.assertEqual(sorted(expected, key=markdown.index), expected)

    def test_character_inventory_next_to_scene_folder(self):
        inventory = {'joints': ['root'], 'meshes': [{'triangles': 6}], 'animation': {'frame_range': [1, 48]}}
        check.write_json(self.source.parent.parent / 'character.json', inventory)
        self.out.mkdir()
        findings = []
        character = check.load_character_inventory(self.source, findings)
        check.write_report(self.out, dict(scene=str(self.source), stages={}, findings=findings,
                                         character_inventory=character))
        self.assertEqual(json.loads((self.out / 'report.json').read_text())['character_inventory'], inventory)
        self.assertIn('Animation frames 1–48', (self.out / 'report.md').read_text())
        self.assertEqual(findings, [])

    def test_basename_retarget_is_a_report_finding(self):
        inventory = {'file_textures': [{'node': 'skin', 'imported_path': 'old/skin.tif', 'path': 'staged/skin.tif',
                                        'retargeted_by_name_only': True}]}
        check.write_json(self.source.parent.parent / 'character.json', inventory)
        findings = []
        self.assertEqual(check.load_character_inventory(self.source, findings), inventory)
        item, = findings
        self.assertIn('basename only', item['title'])
        self.assertIn('old/skin.tif → staged/skin.tif', item['evidence'])

    def test_arnold_comparison_uses_the_scene_linear_exr(self):
        def out(path):
            return {'layer': 'beauty', 'path': path, 'exists': True}
        stages = {'final': {'outputs': [out('/r/final/beauty.exr'), out('/r/final/beauty.png')]},
                  'arnold': {'outputs': [out('/r/arnold/reference.exr')]}}
        self.assertEqual(check.image_inputs(stages)['compare'],
                         {'final': '/r/final/beauty.exr', 'arnold': '/r/arnold/reference.exr'})

    def test_only_accepts_known_stages(self):
        self.assertEqual(check.stage_list("final, arnold"), ("final", "arnold"))
        for bad in ("final,render", "", "inventory"):
            with self.assertRaises(check.argparse.ArgumentTypeError):
                check.stage_list(bad)

    def test_sequence_range_and_a_closed_shutter(self):
        self.assertEqual(check.sequence_range(dict(start_frame=3, end_frame=21, by_frame=4), None), (3, 21, 4))
        self.assertEqual(check.sequence_range({}, (-4, 4)), (-4, 4, 1))
        result = {'settings': {'shutter': 0.5, 'effective_shutter': 0}, 'frames': [{'frame': 1}], 'drivers': [
            {'id': 1, 'frame': 1, 'peak_rss_bytes': 2048, 'wall_seconds': 0.5, 'command': ['driver']},
        ]}
        findings = []
        check.sequence_driver_evidence(result, findings)
        self.assertEqual(findings, [])
        self.assertEqual(result['deformation_blur']['frames_probed'], [])

    def test_deformation_distinguishes_equal_moving_and_missing_samples(self):
        samples = [3, 3.25, 3.5]
        points = Mock()
        points.GetTimeSamples.return_value = samples
        points.Get.side_effect = [[(1, 2, 3)]] * 3
        still = check.deformation_mesh('still', '/still', points, samples)
        points.Get.side_effect = [[(1, 2, 3)], [(0, 0, 0)], [(1, 2, 3)]]
        moving = check.deformation_mesh('moving', '/moving', points, samples)
        points.Get.side_effect = [[(1, 2, 3)], None, [(1, 2, 3)]]
        unreadable = check.deformation_mesh('unreadable', '/unreadable', points, samples)
        points.GetTimeSamples.return_value = [3, 3.5]
        missing = check.deformation_mesh('missing', '/missing', points, samples)
        self.assertIs(still['points_change'], False)
        self.assertIs(moving['points_change'], True)
        self.assertIsNone(unreadable['points_change'])
        self.assertIsNone(missing['points_change'])
        cfg = {'shutter': 0.5}
        result = {'settings': cfg, 'frames': [
            {'frame': 3, 'deformation_blur': {'meshes': [still, missing, unreadable]}},
        ]}
        findings = []
        check.sequence_driver_evidence(result, findings)
        self.assertEqual(result['deformation_blur'], dict(frames_probed=[3], meshes_probed=3,
                         meshes_with_shutter_samples=1, meshes_with_point_motion=0))
        self.assertEqual(len(findings), 1)
        self.assertIn('samples missing', findings[0]['title'])
        result['frames'][0]['deformation_blur']['meshes'] = [still]
        findings.clear()
        check.sequence_driver_evidence(result, findings)
        self.assertIn('no point motion', findings[0]['title'])
        self.assertEqual(check.deformation_counts([moving])['meshes_with_point_motion'], 1)

    def test_shelf_calls_settings_entry_point_and_records_queue_rss(self):
        self.out.mkdir()
        silica = Mock()
        frames = [{'frame': 3}, {'frame': 7}]
        job, status = (self.out / name for name in ('job.json', 'status.json'))
        check.write_json(job, {'frames': frames})
        check.write_json(status, {'state': 'completed', 'completed': len(frames)})
        options = {'width': 42, 'height': 32, 'spp': 9, 'exec_mode': 'vector'}
        cfg = {'enable_motion_blur': True, 'shutter': 0.3}

        def submit(*, background):
            self.assertTrue(background)
            settings = silica.read_render_settings()
            self.assertEqual([settings[key] for key in ('start_frame', 'end_frame', 'by_frame')], [3, 7, 4])
            self.assertEqual([settings[key] for key in cfg], list(cfg.values()))
            self.assertEqual(settings['output_dir'], str(self.out))
            silica.subprocess.Popen(['python', 'silica-render-queue.py', str(job)], start_new_session=True)
            return dict(job_path=str(job), status_path=str(status), log_path='queue.log')

        silica.render_sequence_from_settings.side_effect = submit
        proc = Mock(returncode=0)
        with patch.object(check.subprocess, 'Popen', return_value=proc) as launch, \
                patch.object(check, 'wait_with_rss', return_value=8192) as wait:
            check.sequence_shelf(silica, self.out, cfg, options, 3, 7, 4)
        launch.assert_called_once_with(['python', 'silica-render-queue.py', str(job)], start_new_session=False)
        wait.assert_called_once_with(proc)
        result, _ = check.collect_events(self.out)
        self.assertEqual(result['queue_peak_rss_bytes'], 8192)
        self.assertGreater(result['export_peak_rss_bytes'], 0)
        self.assertEqual([row['status'] for row in result['frames']], ['rendered', 'rendered'])

    def test_in_process_sequence_probes_every_frame_with_the_saved_shutter(self):
        self.out.mkdir()
        cmds, silica, cycles, observer, local = (Mock() for _ in range(5))
        cmds.ls.return_value = []
        cfg = dict(start_frame=2, end_frame=10, by_frame=2, enable_motion_blur=True, shutter=0.3, fps=24,
                   denoise=False, adaptive=False, adaptive_error=0.03, max_depth=4, light_samples=1,
                   bsdf_samples=1, image_format='exr', video_codec='h264')
        options = dict(camera='cam', width=320, height=180, spp=9, exec_mode='vector')
        cycles.motion_window.side_effect = cycles_render.motion_window
        cycles.shutter_sample_offsets.side_effect = cycles_render.shutter_sample_offsets
        silica._export_sequence_frame.side_effect = lambda job, frame, *args: dict(frame=frame, usd='scene.usd')
        silica.sequence.run_frame.return_value = (True, False)

        def render(folder, *, start_frame, end_frame, by_frame, **settings):
            self.assertTrue(settings['enable_motion_blur'])
            for frame in range(start_frame, end_frame + 1, by_frame):
                item = silica._export_sequence_frame(cfg, frame, None, 'cam')
                silica.sequence.run_frame(item, cfg)
            return {'frames_total': 5}

        silica.render_sequence.side_effect = render
        with ExitStack() as stack, patch.object(check, 'render_options', return_value=(cfg, options)), \
                patch.object(check, 'expected_outputs', return_value={}), \
                patch.object(check, 'inspect_deformation', return_value={'meshes': []}) as inspect:
            check.sequence(cmds, silica, cycles, SimpleNamespace(frames=None), self.out, observer, stack, local)
        self.assertEqual(inspect.call_args_list, [unittest.mock.call('scene.usd', {}, [frame - 0.15, frame, frame + 0.15], 0.3)
                                                  for frame in (2, 4, 6, 8, 10)])
        result, findings = check.collect_events(self.out)
        check.sequence_driver_evidence(result, findings)
        self.assertEqual(result['deformation_blur']['frames_probed'], [2, 4, 6, 8, 10])
        self.assertEqual(result['frame_range_source'], 'scene render settings')
        self.assertEqual(result['settings']['effective_shutter'], 0.3)
        self.assertEqual(result['settings']['effective_shutter_offset'], -0.15)
        self.assertEqual(findings, [])

    def test_arnold_stage_refuses_to_export_when_autotx_is_missing(self):
        self.out.mkdir()
        cmds, silica, local = (Mock() for _ in range(3))
        cmds.pluginInfo.return_value = '/plugin/mtoa.bundle'
        cmds.objExists.return_value = False
        silica._find_tool.return_value = 'kick'
        cfg = dict(adaptive=False)
        options = dict(camera='cam', width=320, height=180, spp=9)
        core = SimpleNamespace(createOptions=Mock())
        modules = {'mtoa': SimpleNamespace(core=core), 'mtoa.core': core,
                   'maya_usd_lights': SimpleNamespace(is_silica_dome=Mock(), read_maya_light=Mock())}
        with patch.dict(sys.modules, modules), patch.object(check, 'render_options', return_value=(cfg, options)), \
                self.assertRaisesRegex(RuntimeError, 'missing defaultArnoldRenderOptions.autotx'):
            check.arnold_stage(cmds, silica, None, self.out, None, local)
        core.createOptions.assert_called_once_with()
        cmds.arnoldExportAss.assert_not_called()
        local.retarget_file_nodes.assert_not_called()
        result, _ = check.collect_events(self.out)
        self.assertEqual(result['arnold_aa'], 3)
        self.assertIn('export_seconds', result)
        self.assertIn('render_wall_seconds', result)

    def test_sequence_records_driver_memory_and_checks_the_actual_shutter(self):
        self.assertEqual(check.frame_range('1-24'), (1, 24))
        self.assertEqual(check.frame_range('-12-35'), (-12, 35))
        result = {'settings': {'shutter': 0.5, 'effective_shutter_offset': -0.25},
                  'frames': [{'frame': 1}, {'frame': 2}], 'drivers': [
            {'id': 1, 'frame': 1, 'peak_rss_bytes': 2048, 'wall_seconds': 0.5,
             'command': ['driver', '--time', '1', '--shutter', '0.5', '--shutter-offset', '-0.25']},
            {'id': 2, 'frame': 2, 'peak_rss_bytes': 4096, 'wall_seconds': 0.75,
             'command': ['driver', '--time', '2', '--shutter', '0.5']},
        ]}
        findings = []
        check.sequence_driver_evidence(result, findings)
        self.assertEqual([frame['driver_peak_rss_bytes'] for frame in result['frames']], [2048, 4096])
        self.assertEqual([frame['driver_wall_seconds'] for frame in result['frames']], [0.5, 0.75])
        self.assertEqual([frame['driver_motion'][0]['shutter_offset'] for frame in result['frames']], [-0.25, None])
        finding, = findings
        self.assertEqual(finding['category'], 'missing feature')
        self.assertIn('Frames [2]', finding['evidence'])

    def test_ipr_reuses_one_session_for_three_maya_edits(self):
        self.out.mkdir()
        cmds, silica, cycles, session = (Mock() for _ in range(4))
        frame = 5

        def current_time(value=None, **kwargs):
            nonlocal frame
            if value is not None:
                frame = value
            return frame

        cmds.currentTime.side_effect = current_time
        cmds.playbackOptions.side_effect = lambda **kwargs: 20 if kwargs.get('maxTime') else 1
        cmds.getAttr.return_value = 4
        cmds.ls.return_value = ['|key|shape']
        cmds.listRelatives.side_effect = lambda shape, **kwargs: [shape.rsplit('|', 1)[0]]
        cmds.nodeType.return_value = 'areaLight'
        cycles._rendered_lights.return_value = []
        cycles.prepare_cycles_job.return_value = (['driver'], {}, {'cycles': {'assets': ['skin.tga']}})
        cycles.command_for.return_value = ['driver']
        silica.pipeline.preview_resolution.return_value = (100, 50)
        session._process = SimpleNamespace(pid=123)
        worker_configs = []

        def preview_worker(*args, **kwargs):
            worker_configs.append(kwargs)
            worker = Mock()
            states = dict(render_sec=0.4, image_sec=0.1, elapsed_sec=0.6, preview_scene_reused=True,
                          cycles_seconds={}, preview_backend='session', cycles_pixels=True,
                          preview_denoiser='kept' if kwargs['preview_denoise'] else None)
            worker.run.side_effect = lambda: worker.finished_ok.connect.call_args.args[0](states)
            return worker
        options = dict(camera='|cam', camera_shape='|cam|shape', frame=frame, width=100, height=50, exec_mode='vector')
        modules = {'cycles_preview': SimpleNamespace(CyclesPreviewSession=lambda: session),
                   'silica_render_view': SimpleNamespace(_RenderWorker=preview_worker),
                   'maya_usd_lights': SimpleNamespace(light_group=lambda *_: 'key')}
        with patch.dict(sys.modules, modules), patch.object(check, 'render_options', return_value=({}, options)), \
                patch.object(check, 'process_rss_bytes', return_value=4096):
            check.ipr(cmds, silica, cycles, None, self.out, Mock())
        result, findings = check.collect_events(self.out)
        self.assertEqual(findings, [])
        self.assertEqual([item['frame'] for item in result['passes']], [5, 5, 5, 6])
        self.assertEqual(result['preview_peak_rss_bytes'], 4096)
        self.assertTrue(all(item['fast']['render_seconds'] == 0.4 and item['refine']['oidn_ran']
                            for item in result['passes']))
        cmds.setAttr.assert_called_once_with('|key|shape.intensity', 6)
        cmds.move.assert_called_once()
        self.assertTrue(all(call.kwargs['preview_session'] is session for call in cycles.prepare_cycles_job.call_args_list))
        self.assertEqual([call.kwargs['spp'] for call in cycles.prepare_cycles_job.call_args_list], [1, 4] * 4)
        self.assertEqual([cfg['preview_denoise'] for cfg in worker_configs], [False, True] * 4)
        self.assertTrue(all(cfg['cycles_session'] is session for cfg in worker_configs))
        session.close.assert_called_once()

    def test_viewport_scene_judges_idle_restarts_and_exact_convergence(self):
        rows = [dict(wall=wall, kind=kind, sample=sample) for wall, kind, sample in
                [(10, 'final', 64), (11, 'update', 3), (12, 'update', 0), (14, 'final', 64), (21, 'final', 64)]]
        self.assertEqual(viewport.idle_restart_evidence(rows, 10, 20),
                         dict(idle_restarts=1, idle_zero_sample_updates=1, idle_extra_finals=1))
        timing = dict(samples=64, status='ok', converged_s=1.5, first_image_s=0.2)
        step = dict(frame=2, rig_evaluation_s=0.02, **timing)
        scene = dict(frame=1, spp=64, adaptive=False, opened_frame=timing, view_vs_final={'mean_ratio': 1},
                     idle_restarts=0, idle_seconds=10, frames=[step.copy() for _ in range(10)],
                     scrub=dict(edits=[step] * 10, **timing))
        self.out.mkdir()
        results = self.out / 'results.json'
        check.write_json(results, {'ran': ['scene'], 'scene': scene})
        with redirect_stdout(StringIO()):
            self.assertEqual(viewport.main([str(self.out)]), 0)
            scene['idle_restarts'] = 1
            scene['frames'][0]['samples'] = 63
            check.write_json(results, {'ran': ['scene'], 'scene': scene})
            self.assertEqual(viewport.main([str(self.out)]), 1)
        checks = json.loads((self.out / 'summary.json').read_text())['scene']['checks']
        self.assertFalse(checks['idle_stable'])
        self.assertFalse(checks['ten_frame_steps_converged'])

    def test_driver_log_keeps_exit_status_rss_and_warnings(self):
        self.out.mkdir()
        proc = Mock(returncode=0)
        proc.wait.return_value = 0

        def fake_worker(args, **kwargs):
            folder = Path(args[-1]).parent
            out, err = folder / 'driver.stdout', folder / 'driver.stderr'
            out.write_text('WARNING: missing texture\n')
            check.record(folder, driver_event={'id': 1, 'stdout': str(out), 'stderr': str(err), 'exit_status': None})
            check.record(folder, driver_event={'id': 1, 'exit_status': 0, 'wall_seconds': 2.5, 'peak_rss_bytes': 4096})
            return proc

        config = dict(work=str(self.out), options={'stage_timeout': 900})
        findings = []
        with patch.object(check.subprocess, 'Popen', side_effect=fake_worker):
            result = check.run_stage('final', self.out, config, findings)
        proc.wait.assert_called_once_with(timeout=900)
        self.assertEqual(result['status'], 'ok')
        self.assertEqual(result['drivers'][0]['exit_status'], 0)
        self.assertEqual(result['driver_peak_rss_bytes'], 4096)
        self.assertEqual(result['warnings_printed'][0]['text'], 'WARNING: missing texture')
        self.assertEqual(findings, [])

    def test_inventory_timeout_preserves_partial_results(self):
        self.out.mkdir()
        proc = Mock(returncode=-9)
        proc.wait.side_effect = subprocess.TimeoutExpired('fake mayapy', 1)

        def fake_worker(args, **kwargs):
            check.record(Path(args[-1]).parent, frames={'current': 1, 'render': [1, 10, 1]})
            return proc

        config = dict(work=str(self.out), options={'stage_timeout': 1})
        findings = []
        with patch.object(check.subprocess, 'Popen', side_effect=fake_worker), patch.object(check, 'stop_process'):
            result = check.run_stage('inventory', self.out, config, findings)
        self.assertEqual(result['status'], 'timed out')
        self.assertEqual(result['frames']['current'], 1)
        self.assertEqual(findings[0]['category'], 'slow')

    def test_ascii_requires_with_flags_and_missing_plugin(self):
        self.source.write_text('//Maya ASCII 2027ff03 scene\nrequires "maya" "2027ff03";\n'
                               'requires -nodeType "aiVolume"\n    "mtoa" "5.6.0";\ncreateNode transform;\n')
        cmds = Mock()
        cmds.pluginInfo.side_effect = [[], False]
        cmds.file.return_value = ['mtoa']
        cmds.unknownPlugin.return_value = ['mtoa']
        cmds.fileInfo.return_value = []
        cmds.about.return_value = '2027'
        data = check.scene_plugins(cmds, self.source)
        self.assertEqual(data['saved_maya_version'], '2027ff03')
        self.assertEqual(data['required_plugins'], [{'name': 'mtoa', 'required_version': '5.6.0',
                                                     'loaded': False, 'missing': True, 'loaded_version': None}])

    def test_contact_sheet_drops_labels_when_oiiotool_has_no_freetype(self):
        folder = self.root / 'sheet'
        folder.mkdir()
        inputs = {'tiles': [{'path': str(self.root / 'beauty.png'), 'label': 'Cycles beauty'},
                            {'path': str(self.root / 'depth.exr'), 'label': 'depth'}]}
        calls = []

        def run(cmd, **kwargs):
            calls.append(cmd)
            if any(str(arg).startswith('--text') for arg in cmd):
                return subprocess.CompletedProcess(cmd, 1, '', 'oiiotool ERROR: -text : OpenImageIO was not '
                                                              'compiled with FreeType for font rendering')
            return subprocess.CompletedProcess(cmd, 0, '', '')

        pipeline = SimpleNamespace(find_tool=lambda name: '/fake/oiiotool')
        with patch.dict(sys.modules, {'silica_pipeline': pipeline}), patch.object(check.subprocess, 'run', run):
            check.diagnostics(folder, inputs, True)
        # One labelled attempt, then every tile without --text, then the mosaic.
        self.assertEqual(sum(any(str(a).startswith('--text') for a in cmd) for cmd in calls), 1)
        self.assertEqual(len(calls), 4)
        self.assertIn('--mosaic', calls[-1])
        events = [json.loads(line) for line in (folder / 'events.jsonl').read_text().splitlines()]
        self.assertEqual(events[-1]['labels'], ['Cycles beauty', 'depth'])
        self.assertIs(events[-1]['labels_burned'], False)
        self.assertFalse([e for e in events if 'finding' in e])

    def test_stats_ignore_alpha_for_black_and_count_nonfinite_values(self):
        out = '''channel list: R, G, B, A
    Stats Min: 0 0 0 1 (float)
    Stats Max: 0 0 0 1 (float)
    Stats Avg: 0 0 0 1 (float)
    Stats NanCount: 0 0 0 0
    Stats InfCount: 0 0 0 0
    Stats FiniteCount: 9 9 9 9
'''
        stats, = check.parse_stats(out)
        self.assertTrue(stats['fully_black'])
        self.assertFalse(stats['fully_white'])
        self.assertEqual(stats['mean'], dict(R=0, G=0, B=0, A=1))
        stats, = check.parse_stats(out.replace('NanCount: 0 0 0 0', 'NanCount: 2 0 0 0')
                                    .replace('InfCount: 0 0 0 0', 'InfCount: 0 3 0 0'))
        self.assertEqual((stats['nan_count'], stats['inf_count']), (2, 3))
        self.assertFalse(stats['fully_black'])

    def test_parse_ass_and_compare_structure_matches_mash_instancer(self):
        ass_text = '''
options
{
 meters_per_unit 0.01
}
instancer
{
 name MASH_Inst_Instancer
 nodes "srcCubeShape"
 node_idxs 0
 instance_visibility 2 1 BYTE
 255 255
 declare dcc_name constant STRING
 dcc_name "MASH_Inst_Instancer"
}
polymesh
{
 name srcCubeShape
 visibility 0
}
'''
        mtoa_inv = check.parse_ass_text(ass_text, short_name_map={'MASH_Inst_Instancer': '|MASH_Inst_Instancer'})
        visible_mtoa = [s for s in mtoa_inv['shapes'] if s['visible']]
        self.assertEqual(len(visible_mtoa), 1)
        self.assertEqual(visible_mtoa[0]['dag_path'], '|MASH_Inst_Instancer')
        self.assertEqual(visible_mtoa[0]['type'], 'instancer')

        silica_inv = {
            'meters_per_unit': 0.01,
            'bbox_diag_cm': 10.0,
            'shapes': [{
                'dag_path': '|MASH_Inst_Instancer',
                'usd_path': '/MASH_Inst_Instancer',
                'type': 'PointInstancer',
                'effective_visible': True,
                'bound_materials': [{'prim': '/Materials/redMatSG', 'has_cycles_surface': True}],
                'textures': [],
            }],
            'lights': [],
            'textures': [],
        }
        comp = check.compare_structure(silica_inv, mtoa_inv, scene_name='mash_instancer.ma')
        self.assertEqual(comp['summary']['p1_count'], 0)
        self.assertEqual(comp['summary']['silica_shapes'], 1)
        self.assertEqual(comp['summary']['mtoa_shapes'], 1)


if __name__ == '__main__':
    unittest.main()
