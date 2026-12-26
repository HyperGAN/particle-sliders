"""Explicit runtime boundary for the model-independent core distribution."""
from pathlib import Path

from setuptools.command.build_py import build_py


CORE_MODULES = frozenset({
    '__init__', '_release', '_restore_training', '_training',
    'adapter_activation', 'adapter_attachment', 'adapter_loading', 'adaptive_steering', 'alpha_breaking', 'alpha_search',
    'alpha_tune', 'alpha_tune_jev', 'anima_v2', 'anima_v2_attachment', 'anima_v2_game', 'audio', 'backends',
    'bispf_game', 'candidate_failure', 'distillation', 'endpoint_game', 'engine', 'export_receipt', 'export_v2',
    'field_critic', 'forge_receipt', 'formulation', 'formulation_game', 'grad_regularizers', 'hndl_critic',
    'inference', 'initialization', 'isolation', 'isolation_eval', 'legacy_compat', 'lifecycle', 'native_lora',
    'native_lora_compat', 'optimizer_policy', 'calibration', 'peft_scaling', 'prompt_steering', 'readout_critic', 'recipe',
    'reference', 'response', 'restoration', 'routed_mixer', 'routed_projection', 'scalar_search', 'session_cli',
    'strength_schedule', 'teachers', 'anima_v2_audio',
    'joint2', 'joint2_attachment', 'joint2_audio', 'joint2_game', 'paired_profiles',
    'raw_v20_game', 'weight_policy',
})


class CoreBuildPy(build_py):
    def find_package_modules(self, package, package_dir):
        modules = super().find_package_modules(package, package_dir)
        if package == 'particle_sliders':
            return [item for item in modules if item[1] in CORE_MODULES]
        return modules

    def run(self):
        super().run()
        # A previous embedded-product build can leave files in build/lib.
        # install_lib copies that whole directory, so trim stale outputs too.
        outputs = {Path(name).absolute() for name in self.get_outputs(include_bytecode=False)}
        root = Path(self.build_lib)
        if root.exists():
            for path in root.rglob('*'):
                if (path.is_file() or path.is_symlink()) and path.absolute() not in outputs:
                    path.unlink()
