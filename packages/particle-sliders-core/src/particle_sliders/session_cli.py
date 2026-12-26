"""Installed CLI for registered image backends; all models must be locally staged."""
import argparse
from dataclasses import asdict
import json
import sys
from pathlib import Path


def main(argv=None):
    # Keep plan/dispatch dependency-light, including installed console entrypoints.
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == 'collect':
        try:
            from particle_sliders_vibe import main as collect_main
        except ModuleNotFoundError as exc:
            if exc.name != 'particle_sliders_vibe':
                raise
            raise SystemExit('collect requires particle-sliders-vibe. Install the add-on or see VIBE-COLLECTION.md.') from exc
        return collect_main(argv[1:])
    from .execution.cli import should_dispatch, main as execution_main
    if should_dispatch(argv):
        return execution_main(argv)
    return legacy_main(argv)


def legacy_main(argv=None):
    import torch
    from .execution.session_worker import EXPORT_POLICIES, deliver, export_policy, save_checkpoint
    from .lifecycle import SessionConfig, atomic_save, backend, open_session
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('capabilities', 'train', 'evaluate', 'render', 'infer'))
    parser.add_argument('--interface', choices=('image', 'response'), default='image')
    parser.add_argument('--config', type=Path, help='training/session configuration; not used by infer')
    parser.add_argument('--runtime', type=Path, help='native-only local runtime options JSON for infer')
    parser.add_argument('--mode', choices=('render', 'response'), default='render', help='native-only inference operation')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--artifact', type=Path)
    parser.add_argument('--stop-after', type=int)
    parser.add_argument('--export-format', choices=('v1', 'v2', 'both'), default='v1',
                        help='train exports: v1 adapter.pt, v2 native-only adapter-v2.pt, or both')
    parser.add_argument('--selection', choices=('raw',), default='raw')
    parser.add_argument('--export-policy', choices=EXPORT_POLICIES,
                        help='delivery weights after training, independent of packet format')
    parser.add_argument('--row', type=int, default=0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--strength', type=float, default=1.)
    parser.add_argument('--native', type=Path, help='JSON native render arguments; images are local paths')
    parser.add_argument('--split', default='train', help='product-owned read-only evaluate split')
    args = parser.parse_args(argv)
    if args.operation != 'evaluate' and args.split != 'train':
        parser.error('--split applies only to evaluate')
    if args.operation != 'train' and args.export_format != 'v1':
        parser.error('--export-format applies only to train')
    if args.operation != 'train' and args.export_policy is not None:
        parser.error('--export-policy applies only to train')
    if args.operation == 'infer':
        return infer(args, parser)
    if args.config is None:
        parser.error('--config is required for session operations')
    config = SessionConfig.from_dict(json.loads(args.config.read_text()))
    resolve, open_registered = backend, open_session
    if args.interface == 'response':
        from .response import response_backend, open_response
        resolve, open_registered = response_backend, open_response
    if args.operation == 'capabilities':
        print(json.dumps(asdict(resolve(config.backend).describe(config)), indent=2))
        return
    if args.out is None:
        parser.error('--out is required')
    if args.operation == 'train' and args.out.exists() and any(args.out.iterdir()):
        raise ValueError('training output must be a new empty directory to preserve existing receipts')
    if args.operation == 'train':
        policy = export_policy(args.export_policy, args.resume)
    native = json.loads(args.native.read_text()) if args.native else {}
    references = native.get('images')
    native_training = (getattr(resolve(config.backend), 'open_training', None)
                       if args.operation == 'train' and args.artifact is None else None)
    context = (native_training(config, resume=args.resume) if callable(native_training)
               else open_registered(config, resume=args.resume, artifact=args.artifact,
                   operation=args.operation, strength=args.strength, references=bool(references),
                   output_type=native.get('output_type'), native_request=native))
    with context as session:
        if args.operation == 'train':
            if args.export_format in ('v2', 'both'):
                from .inference import InferenceSpec
                from .lifecycle import UnsupportedOperation
                if not isinstance(session.binding.inference, InferenceSpec):
                    raise UnsupportedOperation('v2 export requires a product native-only InferenceSpec before training')
            horizon = session.game.recipe.total_steps
            target = horizon if args.stop_after is None else args.stop_after
            if not 0 < target <= horizon or session.game.completed_steps > target:
                raise ValueError('stop-after must be positive and within the remaining fixed budget')
            args.out.mkdir(parents=True, exist_ok=True)
            with (args.out / 'metrics.jsonl').open('a') as stream:
                if session.game.completed_steps < target:
                    session.train(stop_after=target,
                        on_step=lambda metrics: stream.write(json.dumps(metrics, allow_nan=False) + '\n'))
            if session.game.completed_steps != target:
                raise RuntimeError('session did not reach the requested update boundary')
            marker = save_checkpoint(session, args.out / 'training.pt', policy,
                                     marker=args.out / 'checkpoint.json')
            deliver(session, args.out, marker, selection=args.selection, export_format=args.export_format,
                    extra_files=('training.pt', 'checkpoint.json', 'metrics.jsonl'))
        elif args.operation == 'evaluate':
            atomic_save(args.out, {'kind': getattr(session.capabilities, 'response_kind', 'native velocity response'), 'quality_validated': False,
                'split': args.split, 'row': args.row, 'seed': args.seed, 'strength': args.strength,
                'response': session.evaluate(args.row, seed=args.seed, strength=args.strength, split=args.split).cpu()})
        else:
            from PIL import Image
            if references:
                native['images'] = []
                for path in references:
                    with Image.open(path) as image:
                        native['images'].append(image.copy())
            output = session.render(strength=args.strength, seed=args.seed, **native)
            output = getattr(output, 'images', output)
            if isinstance(output, list):
                if len(output) != 1:
                    raise ValueError('CLI output requires one image; use session.render for batches')
                output = output[0]
            args.out.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(output, torch.Tensor):
                atomic_save(args.out, {'kind': 'native latent', 'value': output.cpu()})
            else:
                output.save(args.out)


def infer(args, parser):
    """Native-only CLI; deliberately accepts no session/training configuration."""
    import torch
    from .lifecycle import atomic_json, atomic_save
    from .inference import open_inference
    if args.config is not None or args.resume is not None:
        parser.error('infer accepts no training config/resume; use --artifact and --runtime')
    if args.artifact is None or args.out is None:
        parser.error('infer requires --artifact and --out')
    options = json.loads(args.runtime.read_text()) if args.runtime else {}
    native = json.loads(args.native.read_text()) if args.native else {}
    references = native.get('images')
    output_type = native.pop('output_type', None)
    with open_inference(args.artifact, options=options, operation=args.mode,
                        strength=args.strength, references=bool(references), output_type=output_type, native_request=native) as session:
        if references:
            from PIL import Image
            native['images'] = []
            for path in references:
                with Image.open(path) as image:
                    native['images'].append(image.copy())
        if args.mode == 'render':
            output = session.render(strength=args.strength, seed=args.seed, output_type=output_type, **native)
        else:
            output = session.response(strength=args.strength, seed=args.seed, **native)
        output = getattr(output, 'images', output)
        if isinstance(output, list):
            if len(output) != 1:
                raise ValueError('CLI requires one output; use open_inference for batches')
            output = output[0]
        receipt = dict(selection=session.selection, artifact_sha256=session.manifest['sha256'],
                       origin=session.manifest['origin'], kind='native ' + args.mode)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(output, torch.Tensor):
            atomic_save(args.out, dict(receipt, value=output.detach().cpu()))
        else:
            output.save(args.out)
        atomic_json(str(args.out) + '.json', receipt)


if __name__ == '__main__':
    raise SystemExit(main())
