"""Enforce product → slider core → HyperGAN without product or backend imports."""
import ast
from pathlib import Path

import pytest
import particle_sliders

PRODUCTS = {'iris_sliders', 'qwen_image_sliders', 'krea2', 'fibo_particle_slider',
            'moss_sliders', 'anima', 'anima_sliders', 'lumen_studio', 'supra',
            'yue2_sliders', 'sana_sliders', 'music3', 'yue2'}


def reverse_imports(source, filename):
    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.level == 0:
            module, names = node.module or '', tuple(alias.name for alias in node.names)
            modules = [(module, names)]
        elif isinstance(node, ast.Import):
            modules = [(alias.name, ()) for alias in node.names]
        else:
            continue
        for module, names in modules:
            name = module.split('.')[0]
            if name in PRODUCTS or name.endswith(('_sliders', '_particle_slider')) and name != 'particle_sliders':
                found.add((filename, module, names))
    return found


def test_core_has_no_uninventoried_product_imports():
    root = Path(particle_sliders.__file__).parent
    actual = set()
    for source in root.glob('*.py'):
        actual |= reverse_imports(source.read_text(), source.name)
    assert actual == set()


@pytest.mark.parametrize('source', [
    'from iris_sliders.train import build_game', 'import krea2',
    'from qwen_image_sliders.projection import predict', 'import future_model_sliders',
    'import music3', 'from yue2 import lifecycle',
])
def test_guard_detects_new_reverse_edges(source):
    assert reverse_imports(source, 'new_backend.py')


def test_core_distribution_does_not_depend_on_products():
    from importlib.metadata import requires
    dependencies = requires('particle-sliders-core') or []
    forbidden = ('iris-particle', 'qwen-image-particle', 'krea2-particle',
                 'fibo-particle', 'moss-sliders', 'anima-particle', 'yue2-particle')
    assert not any(any(name in dependency.lower() for name in forbidden) for dependency in dependencies)
    assert any(dependency.lower().startswith('hypergan[components]') for dependency in dependencies)
    assert not any(dependency.lower().startswith('particlegan') for dependency in dependencies)


def test_core_routes_backend_imports_and_identity_probes_through_hypergan():
    # Tests may compare directly to upstream reference behavior. The runtime
    # must also work without any application-level ParticleGAN imports.
    root = Path(particle_sliders.__file__).parent
    for path in root.rglob('*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or '']
            elif isinstance(node, ast.Call) and node.args:
                name = getattr(node.func, 'id', None) or getattr(node.func, 'attr', None)
                if name not in ('import_module', '__import__', 'version', 'distribution'):
                    continue
                value = node.args[0]
                if not isinstance(value, ast.Constant) or not isinstance(value.value, str):
                    continue
                modules = [value.value]
            else:
                continue
            assert all(module.split('.')[0] != 'particlegan' for module in modules), (path, node.lineno)
