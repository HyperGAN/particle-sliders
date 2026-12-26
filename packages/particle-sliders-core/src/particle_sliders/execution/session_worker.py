"""Standalone worker: import the selected environment's installed core, never replace it.

Only this process imports Torch/native backends. The update remains session.train.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
import inspect
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory


EXPORT_POLICIES = ('paired-up-v2', 'raw')


def write(path, value):
    with NamedTemporaryFile('w', dir=path.parent, prefix='.' + path.name, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(json.dumps(value, indent=2, allow_nan=False) + '\n')
            stream.flush()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def _sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def policy_path(checkpoint):
    """Product CLIs may keep several differently named FULLs in one directory."""
    return Path(str(checkpoint) + '.export-policy.json')


def receipt_path(adapter):
    return Path(str(adapter) + '.export-v2.json')


def export_policy(requested, resume):
    """Follow the FULL's recorded delivery policy, preserving unmarked archives."""
    if requested is not None and requested not in EXPORT_POLICIES:
        raise ValueError('invalid export policy')
    if resume is not None:
        resume = Path(resume)
        policy = 'raw'
        marker = policy_path(resume)
        if not marker.exists() and resume.name == 'training.pt':
            marker = resume.with_name('checkpoint.json')
        if marker.exists():
            record = json.loads(marker.read_text())
            if not isinstance(record, dict) or (marker == policy_path(resume) and 'export_policy' not in record):
                raise ValueError('invalid checkpoint policy record')
            if 'export_policy' in record:
                policy = record['export_policy']
                if policy not in EXPORT_POLICIES or record.get('sha256') != _sha256(resume):
                    raise ValueError('invalid export policy or checkpoint SHA256')
        if requested is None:
            requested = policy
    if requested == 'raw':
        return requested
    # The standalone script belongs to the controller. Only the worker's
    # installed core may supply the solver. Never swallow a dependency error.
    try:
        from particle_sliders.export_v2 import EXPORT_V2
    except ModuleNotFoundError as exc:
        if exc.name != 'particle_sliders.export_v2':
            raise
        if requested is not None:
            raise RuntimeError('paired-up-v2 requires support in the installed product core') from exc
        print('Pinned product core predates paired-up-v2. Exporting raw weights.', file=sys.stderr)
        return 'raw'
    return EXPORT_V2


def save_checkpoint(session, path, policy, *, marker=None):
    """Keep policy outside the resumable training packet and bind it to its bytes."""
    if policy not in EXPORT_POLICIES:
        raise ValueError('invalid export policy')
    path = Path(path)
    session.checkpoint(path)
    record = dict(completed_steps=session.game.completed_steps, sha256=_sha256(path),
                  export_policy=policy)
    write(marker or policy_path(path), record)
    return record


def _serialize(session, writers, *, policy, selection, training_sha256):
    """Serialize all formats under one temporary fit, publish after restoration."""
    if policy == 'raw':
        weights = nullcontext(dict(policy=policy, status='raw', reason=None, report=None))
    else:
        from particle_sliders.export_v2 import export_weights, write_receipt
        binding = getattr(session, 'binding', None)
        weights = export_weights(session.game, policy=policy,
            observation=getattr(binding, 'observation', None),
            groups=getattr(binding, 'export_groups', None))
    with TemporaryDirectory(dir=writers[0][0].parent, prefix='.delivery-') as stage:
        stage = Path(stage)
        with weights as receipt:
            for path, writer in writers:
                writer(stage / path.name, selection=selection)
        export = dict(receipt, training_sha256=training_sha256)
        files = {}
        for path, _ in writers:
            source = stage / path.name
            if policy == 'raw':
                files[path.name] = _sha256(source)
            else:
                files[path.name] = write_receipt(source, export)['sha256']
                files[receipt_path(path).name] = _sha256(receipt_path(source))
        for path, _ in writers:
            if policy == 'raw':
                receipt_path(path).unlink(missing_ok=True)
            else:
                os.replace(receipt_path(stage / path.name), receipt_path(path))
            os.replace(stage / path.name, path)
    return export, files


def deliver_native(session, path, *, checkpoint, policy, selection='raw'):
    """Product-owned native packet, bound to a separately saved training checkpoint."""
    path, checkpoint = Path(path), Path(checkpoint)
    if len({p.resolve() for p in (path, receipt_path(path), checkpoint, policy_path(checkpoint))}) != 4:
        raise ValueError('checkpoint and adapter paths must differ')
    path.parent.mkdir(parents=True, exist_ok=True)
    export, _ = _serialize(session, [(path, session.export_inference)], policy=policy,
                           selection=selection, training_sha256=_sha256(checkpoint))
    return export


def deliver(session, output, checkpoint, *, selection, export_format, extra_files=()):
    writers = []
    if export_format in ('v1', 'both'):
        writers.append((output / 'adapter.pt', session.export))
    if export_format in ('v2', 'both'):
        writers.append((output / 'adapter-v2.pt', session.export_inference))
    export, files = _serialize(session, writers, policy=checkpoint['export_policy'],
                                selection=selection, training_sha256=checkpoint['sha256'])
    for name in extra_files:
        files[name] = checkpoint['sha256'] if name == 'training.pt' else _sha256(output / name)
    write(output / 'manifest.json', dict(manifest=session.manifest, export=export,
          completed_steps=checkpoint['completed_steps'], files=files))
    return writers[0][0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--interface', choices=('image', 'response'), default='image')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--stop-after', type=int)
    parser.add_argument('--checkpoint-every', type=int, default=32)
    parser.add_argument('--selection', choices=('raw',), default='raw')
    parser.add_argument('--export-format', choices=('v1', 'v2', 'both'), default='v1')
    parser.add_argument('--export-policy', choices=EXPORT_POLICIES)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args(argv)
    if args.checkpoint_every < 1:
        parser.error('checkpoint interval must be positive')
    from particle_sliders.lifecycle import SessionConfig, backend, open_session
    if args.interface == 'response':
        from particle_sliders.response import response_backend as backend, open_response as open_session
    config = SessionConfig.from_dict(json.loads(args.config.read_text()))
    contract = backend(config.backend)
    resume = args.resume
    if resume and resume.is_dir():
        resume = resume / 'training.pt'
    policy = export_policy(args.export_policy, resume)
    if args.check:
        contract.describe(config).check('train', precision=config.options.get('base_precision'))
        contract.validate(config.options)
        print(json.dumps(dict(status='checked', backend=config.backend)))
        return 0
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('worker output must be new/empty')
    native_training = getattr(contract, "open_training", None)
    context = (native_training(config, resume=resume) if callable(native_training)
               else open_session(config, resume=resume, operation='train'))
    with context as session:
        if args.export_format in ('v2', 'both'):
            from particle_sliders.inference import InferenceSpec
            if not isinstance(session.binding.inference, InferenceSpec):
                raise ValueError('v2 export requires native InferenceSpec before training')
        horizon = session.game.recipe.total_steps
        target = horizon if args.stop_after is None else args.stop_after
        if not 0 < target <= horizon:
            raise ValueError('stop-after must be positive and within the fixed budget')
        if session.game.completed_steps > target:
            raise ValueError('resume is past requested target')
        args.output.mkdir(parents=True, exist_ok=True)
        final_checkpoint = None
        marker = None
        def checkpoint():
            nonlocal final_checkpoint, marker
            directory = args.output / 'checkpoints' / f'step-{session.game.completed_steps:06d}'
            directory.mkdir(parents=True, exist_ok=True)
            marker = save_checkpoint(session, directory / 'training.pt', policy,
                                     marker=directory / 'checkpoint.json')
            final_checkpoint = directory
            write(args.output / 'latest.json', dict(checkpoint=str(directory), completed_steps=session.game.completed_steps))
        def on_step(metrics):
            step = session.game.completed_steps
            with (args.output / 'metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(metrics, allow_nan=False) + '\n')
                stream.flush()
            if step % args.checkpoint_every == 0 or step == target:
                checkpoint()
            write(args.output / 'progress.json', dict(status='training', completed_steps=step, target_steps=target,
                  checkpoint=str(final_checkpoint) if final_checkpoint else None))
            print(f'step {step}/{target}', flush=True)
        if session.game.completed_steps < target:
            if 'on_step' in inspect.signature(session.train).parameters:
                session.train(stop_after=target, on_step=on_step)
            else:
                # Older pinned product cores own the same update math, without
                # the callback convenience. Advance through their public train
                # API; never import/rebind a newer core into that environment.
                while session.game.completed_steps < target:
                    next_step = session.game.completed_steps + 1
                    metrics = session.train(stop_after=next_step)
                    if session.game.completed_steps != next_step:
                        raise RuntimeError('session did not reach the requested update boundary')
                    if not isinstance(metrics, dict):
                        metrics = getattr(session, 'last_metrics', None)
                    if not isinstance(metrics, dict):
                        metrics = {'step': session.game.completed_steps}
                    on_step(metrics)
        else:
            # The restored checkpoint already reached this boundary. Export
            # it directly without replaying a training update.
            checkpoint()
        if (session.game.completed_steps != target or final_checkpoint is None
                or final_checkpoint.name != f'step-{target:06d}'):
            raise RuntimeError('session did not checkpoint the requested update boundary')
        adapter = deliver(session, args.output, marker, selection=args.selection, export_format=args.export_format)
    # A completed export still owns native resources until session.close()
    # succeeds. Only publish a terminal success after leaving that scope.
    status = 'completed' if target == horizon else 'checkpointed'
    result = dict(status=status, completed_steps=target, checkpoint=str(final_checkpoint),
                  adapter=str(adapter), export_policy=policy, rendered_images=0, lr_search=False)
    write(args.output / 'progress.json', dict(status=status, completed_steps=target,
          target_steps=target, checkpoint=str(final_checkpoint)))
    write(args.output / 'result.json', result)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
