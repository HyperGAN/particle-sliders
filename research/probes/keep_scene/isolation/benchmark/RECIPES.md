# Exact settings and source for each slider

Each heading is the stable ID used by the public score files. Follow a function link for the actual implementation at the revision used to prepare this handoff. Read the compact configuration below each entry for the parameter values. The accompanying `methods.json` also includes raw source URLs and per-concept weight fingerprints.

* `weights` means an ordinary fixed-weight forward pass at a constant dial. An internal learned gate can respond to different activations. It needs no external timing at inference.
* `timing` changes the effective strength during sampling. `combined` also changes the weights. `control` covers Off and the original weights at fixed dials.
* `render.parent` identifies the trained or corrected weights. `render.gain` multiplies the user dial. `render.edit.gain` scales an exported edit. Both default to 1. A profile or embedded readout changes strength at runtime. Observed multipliers follow denoising order on the actual ten-step run. Counters for training steps and zero-based denoising positions serve different purposes.
* `fit` contains common parameters. `fit_by_concept` preserves choices when the fitted answer differs by task. A time target during fitting does not by itself require a timed loader. The numeric gates in this study belong to the implementations and do not define leaderboard wins.
* `surg-paired` is the Paired correction. `paired` is Cross-train. `pairedpost` is Crossed prompts. The extra controls `dial104` and `dial119` are for the targeted Paired follow-up only.
* Reproducing the native candidate files requires the host, base model and original training states. The published per-image measurements allow independent scoring without them. The per-concept SHA-256 values in the JSON identify the source weights before any final render-time edit.

## Controls and experiments

### off

**Off** · control · Use the same prompt and noise with the slider off.

[`native.generate`][src1] · [`panel.configure`][src2] · [`panel.render`][src3]

### dial050

**Ordinary 0.5×** · control · Use the original file at a constant dial for all steps.

[`native.generate`][src1] · [`panel.configure`][src2] · [`panel.render`][src3]

```json
{
  "render": {
    "gain": 0.5,
    "name": "dial050"
  }
}
```

### dial075

**Ordinary 0.75×** · control · Use the original file at a constant dial for all steps.

[`native.generate`][src1] · [`panel.configure`][src2] · [`panel.render`][src3]

```json
{
  "render": {
    "gain": 0.75,
    "name": "dial075"
  }
}
```

### dial090

**Ordinary 0.9×** · control · Use the original file at a constant dial for all steps.

[`native.generate`][src1] · [`panel.configure`][src2] · [`panel.render`][src3]

```json
{
  "render": {
    "gain": 0.9,
    "name": "dial090"
  }
}
```

### raw

**Ordinary 1×** · control · Use the original file at a constant dial for all steps.

[`native.generate`][src1] · [`panel.configure`][src2] · [`panel.render`][src3]

```json
{
  "render": {
    "name": "raw"
  }
}
```

### dial110

**Ordinary 1.1×** · control · Use the original file at a constant dial for all steps.

[`native.generate`][src1] · [`panel.configure`][src2] · [`panel.render`][src3]

```json
{
  "render": {
    "gain": 1.1,
    "name": "dial110"
  }
}
```

### dial125

**Ordinary 1.25×** · control · Use the original file at a constant dial for all steps.

[`native.generate`][src1] · [`panel.configure`][src2] · [`panel.render`][src3]

```json
{
  "render": {
    "gain": 1.25,
    "name": "dial125"
  }
}
```

### dial150

**Ordinary 1.5×** · control · Use the original file at a constant dial for all steps.

[`native.generate`][src1] · [`panel.configure`][src2] · [`panel.render`][src3]

```json
{
  "render": {
    "gain": 1.5,
    "name": "dial150"
  }
}
```

### dial104

**Ordinary 1.04×** · control · Use the original file at a constant dial for all steps.

[`native.generate`][src1] · [`panel.configure`][src2] · [`panel.render`][src3]

```json
{
  "render": {
    "gain": 1.04,
    "name": "dial104"
  }
}
```

### dial119

**Ordinary 1.19×** · control · Use the original file at a constant dial for all steps.

[`native.generate`][src1] · [`panel.configure`][src2] · [`panel.render`][src3]

```json
{
  "render": {
    "gain": 1.19,
    "name": "dial119"
  }
}
```

### loud185

**1.85× late** · timing · Use the same start as Keep framing, then run at 1.85× instead of 1.7×. Look for extra detail and changes to the subject.

[`levels.PLANS`][src4] · [`levels.prepare`][src5] · [`cold.fit`][src6] · [`bundle.automatic`][src7]

```json
{
  "render": {
    "embedded": "loud185",
    "name": "loud185"
  },
  "observed_multipliers": [
    {
      "steps": [
        0.0,
        0.0,
        0.0,
        1.85,
        1.85,
        1.85,
        1.85,
        1.85,
        1.85,
        1.85
      ],
      "scenes": "all 24"
    }
  ]
}
```

### loud200

**2× late** · timing · Use the same start as Keep framing, then run at 2× instead of 1.7×. Look for extra detail and changes to the subject.

[`levels.PLANS`][src4] · [`levels.prepare`][src5] · [`cold.fit`][src6] · [`bundle.automatic`][src7]

```json
{
  "render": {
    "embedded": "loud200",
    "name": "loud200"
  },
  "observed_multipliers": [
    {
      "steps": [
        0.0,
        0.0,
        0.0,
        2.0,
        2.0,
        2.0,
        2.0,
        2.0,
        2.0,
        2.0
      ],
      "scenes": "all 24"
    }
  ]
}
```

### pair-trust

**Allow target** · weights · Let angles change when both the slider and the example change them the same way. It can also let through mistakes in the examples.

[`tangent.Problem`][src8] · [`tangent.project`][src9] · [`climb.climb`][src10] · [`admit.bake`][src11]

```json
{
  "render": {
    "name": "pair-trust",
    "parent": "pair-trust"
  },
  "fit": {
    "mode": "transport",
    "rule": {
      "kind": "angle",
      "centered": true,
      "ridge": 0.03,
      "whitening": 0.03,
      "blend": 1.0,
      "restore": 0.0
    }
  }
}
```

### pair-angle

**Angles** · weights · Keep how closely pairs of internal signals point the same way. Their sizes can still change. Use the settings found on the toy problems.

[`tangent.Problem`][src8] · [`tangent.project`][src9] · [`climb.climb`][src10] · [`fit.learn`][src12]

```json
{
  "render": {
    "name": "pair-angle",
    "parent": "pair-angle"
  },
  "fit": {
    "kind": "angle",
    "centered": true,
    "ridge": 0.0562341,
    "whitening": 3.0,
    "blend": 1.0,
    "restore": 0.0
  }
}
```

### pair-fixed

**Angles preset** · weights · Protect the angles between pairs of features with the starting settings, before the toy search.

[`tangent.Problem`][src8] · [`tangent.project`][src9] · [`climb.climb`][src10] · [`fit.learn`][src12]

```json
{
  "render": {
    "name": "pair-fixed",
    "parent": "pair-fixed"
  },
  "fit": {
    "kind": "angle",
    "centered": true,
    "ridge": 0.03,
    "whitening": 0.03,
    "blend": 1.0,
    "restore": 0.0
  }
}
```

### pair-angle-match

**Angles, matched** · weights · Keep how closely pairs of internal signals point the same way. Their sizes can still change. Borrow the settings from Distances to test which measurement helps.

[`tangent.Problem`][src8] · [`tangent.project`][src9] · [`climb.climb`][src10] · [`fit.learn`][src12]

```json
{
  "render": {
    "name": "pair-angle-match",
    "parent": "pair-angle-match"
  },
  "fit": {
    "kind": "angle",
    "centered": true,
    "ridge": 0.03,
    "whitening": 1.687024,
    "blend": 0.5,
    "restore": 0.0
  }
}
```

### pair-admit

**Angles, short** · weights · Use information seen while checking the training examples. Try to keep the angles between pairs of internal features steady.

[`tangent.Problem`][src8] · [`tangent.project`][src9] · [`climb.climb`][src10] · [`admit.bake`][src11]

```json
{
  "render": {
    "name": "pair-admit",
    "parent": "pair-admit"
  },
  "fit": {
    "mode": "strict",
    "rule": {
      "kind": "angle",
      "centered": true,
      "ridge": 0.03,
      "whitening": 0.03,
      "blend": 1.0,
      "restore": 0.0
    }
  }
}
```

### h1

**Auto** · timing · The original timing search winner. Start at 1.55× on step four, then go to 1.7× for the last three.

[`timing_rule.Profile`][src13] · [`timing_rule.loader`][src14] · [`timing.Runner`][src15] · [`panel.render`][src3] · [`native._direct`][src16]

```json
{
  "render": {
    "name": "h1",
    "profile": {
      "body": 1.55,
      "end": 1.7,
      "shoulder": 0,
      "skip": 3,
      "stop": 7
    }
  },
  "observed_multipliers": [
    {
      "steps": [
        0,
        0,
        0,
        1.55,
        1.55,
        1.55,
        1.55,
        1.7,
        1.7,
        1.7
      ],
      "scenes": "all 24"
    }
  ]
}
```

### learn-high-x103

**Baked** · weights · Use a small part of each layer to guess the stage. Aim to wait 3 steps, then push at 1.7×. Some layers see only the words and cannot tell the time. Raise the result by 3%.

[`clock_gate.compile_gate`][src17] · [`clock_gate.all_variants`][src18] · [`clock_gate.system`][src19] · [`clock_gate.estimate`][src20] · [`edit.Bake`][src21] · [`panel.configure`][src2]

```json
{
  "render": {
    "edit": {
      "gain": 1.03
    },
    "name": "learn-high-x103",
    "parent": "learn-high"
  },
  "fit": {
    "variant": {
      "name": "learn-high",
      "ridge": 0.04,
      "timing": true,
      "split": 3,
      "threshold": 0.5,
      "slope": 28.0,
      "gain": 1.7,
      "text_gain": 1.0,
      "fit_late": false,
      "mask_roles": []
    },
    "samples": 96,
    "step": 256
  }
}
```

### polish-teacher

**Baked + example** · weights · Use the original slider with the switch on as the target. Correct the Baked file once. The result keeps the same fixed dial.

[`polish.solve`][src22] · [`polish.fit`][src23] · [`response.Linearized`][src24] · [`clock_gate.compile_gate`][src17]

```json
{
  "render": {
    "name": "polish-teacher",
    "parent": "polish-teacher"
  },
  "fit_by_concept": {
    "fur": {
      "base": "learn-high-x103",
      "steps": [
        0,
        2,
        3,
        5,
        8
      ],
      "calibrate": [
        0,
        1,
        2,
        3,
        4,
        5
      ],
      "hold": [
        6,
        7
      ],
      "objective": "teacher",
      "selected": {
        "basis_mix": 0.0,
        "ridge": 0.17782794100389232,
        "trust_multiplier": 0.21550703997360257,
        "rms_step": 0.26453079298885157,
        "largest_step": 2.0,
        "predicted_relative_mse": 0.688765517874201,
        "cv_relative_mse": 0.26999193150438966
      }
    },
    "glass": {
      "base": "learn-high-x103",
      "steps": [
        0,
        2,
        3,
        5,
        8
      ],
      "calibrate": [
        0,
        1,
        2,
        3,
        4,
        5
      ],
      "hold": [
        6,
        7
      ],
      "objective": "teacher",
      "selected": {
        "basis_mix": 1.0,
        "ridge": 0.05623413251903491,
        "trust_multiplier": 0.4234119052044219,
        "rms_step": 0.11758351963342945,
        "largest_step": 2.0,
        "predicted_relative_mse": 0.3825194277881273,
        "cv_relative_mse": 0.3242692090903669
      }
    }
  }
}
```

### polish-push

**Baked + late boost** · weights · Use the same quiet early target as Baked + late fit and aim a quarter higher in the desired direction later. The file uses the original playback code.

[`polish.solve`][src22] · [`polish.fit`][src23] · [`response.Linearized`][src24] · [`clock_gate.compile_gate`][src17]

```json
{
  "render": {
    "name": "polish-push",
    "parent": "polish-push"
  },
  "fit_by_concept": {
    "fur": {
      "base": "learn-high-x103",
      "steps": [
        0,
        2,
        3,
        5,
        8
      ],
      "calibrate": [
        0,
        1,
        2,
        3,
        4,
        5
      ],
      "hold": [
        6,
        7
      ],
      "objective": "push",
      "selected": {
        "basis_mix": 0.0,
        "ridge": 0.17782794100389232,
        "trust_multiplier": 0.24781318137829403,
        "rms_step": 0.2832971852686201,
        "largest_step": 2.0,
        "predicted_relative_mse": 0.6452985039932431,
        "cv_relative_mse": 0.26723922835677577
      }
    },
    "glass": {
      "base": "learn-high-x103",
      "steps": [
        0,
        2,
        3,
        5,
        8
      ],
      "calibrate": [
        0,
        1,
        2,
        3,
        4,
        5
      ],
      "hold": [
        6,
        7
      ],
      "objective": "push",
      "selected": {
        "basis_mix": 0.5,
        "ridge": 0.0316227766016838,
        "trust_multiplier": 0.2909022402318515,
        "rms_step": 0.2367477880900197,
        "largest_step": 2.0,
        "predicted_relative_mse": 0.5351795500237478,
        "cv_relative_mse": 0.32505437916832414
      }
    }
  }
}
```

### polish-hybrid

**Baked + late fit** · weights · Push the first three predictions toward No slider and use the Paired correction on later predictions. Fold the result into Baked.

[`polish.solve`][src22] · [`polish.fit`][src23] · [`response.Linearized`][src24] · [`clock_gate.compile_gate`][src17]

```json
{
  "render": {
    "name": "polish-hybrid",
    "parent": "polish-hybrid"
  },
  "fit_by_concept": {
    "fur": {
      "base": "learn-high-x103",
      "steps": [
        0,
        2,
        3,
        5,
        8
      ],
      "calibrate": [
        0,
        1,
        2,
        3,
        4,
        5
      ],
      "hold": [
        6,
        7
      ],
      "objective": "hybrid",
      "selected": {
        "basis_mix": 0.25,
        "ridge": 0.1778279410038923,
        "trust_multiplier": 0.2664190611697417,
        "rms_step": 0.2287572078066382,
        "largest_step": 2.0,
        "predicted_relative_mse": 0.6134964563873541,
        "cv_relative_mse": 0.2678162662116184
      }
    },
    "glass": {
      "base": "learn-high-x103",
      "steps": [
        0,
        2,
        3,
        5,
        8
      ],
      "calibrate": [
        0,
        1,
        2,
        3,
        4,
        5
      ],
      "hold": [
        6,
        7
      ],
      "objective": "hybrid",
      "selected": {
        "basis_mix": 0.625,
        "ridge": 0.0316227766016838,
        "trust_multiplier": 0.33160872096079025,
        "rms_step": 0.19947812388632927,
        "largest_step": 2.0,
        "predicted_relative_mse": 0.47895680858032524,
        "cv_relative_mse": 0.3077913924995764
      }
    }
  }
}
```

### polish-paired

**Baked + Paired** · weights · Start with Baked. Measure how well it matches the requested change on training pairs. Nudge the output weights to keep that part and reduce the rest.

[`polish.solve`][src22] · [`polish.fit`][src23] · [`response.Linearized`][src24] · [`clock_gate.compile_gate`][src17]

```json
{
  "render": {
    "name": "polish-paired",
    "parent": "polish-paired"
  },
  "fit_by_concept": {
    "fur": {
      "base": "learn-high-x103",
      "steps": [
        0,
        2,
        3,
        5,
        8
      ],
      "calibrate": [
        0,
        1,
        2,
        3,
        4,
        5
      ],
      "hold": [
        6,
        7
      ],
      "objective": "paired",
      "selected": {
        "basis_mix": 1.0,
        "ridge": 0.05623413251903492,
        "trust_multiplier": 0.40909914081505666,
        "rms_step": 0.0979968477381672,
        "largest_step": 2.0,
        "predicted_relative_mse": 0.45286416906287763,
        "cv_relative_mse": 0.49300920794681613
      }
    },
    "glass": {
      "base": "learn-high-x103",
      "steps": [
        0,
        2,
        3,
        5,
        8
      ],
      "calibrate": [
        0,
        1,
        2,
        3,
        4,
        5
      ],
      "hold": [
        6,
        7
      ],
      "objective": "paired",
      "selected": {
        "basis_mix": 1.0,
        "ridge": 0.1,
        "trust_multiplier": 0.8183488162974794,
        "rms_step": 0.12574659010117917,
        "largest_step": 1.9999999999999998,
        "predicted_relative_mse": 0.20100278961828977,
        "cv_relative_mse": 0.6173497968673752
      }
    }
  }
}
```

### polish-quiet

**Baked + quiet** · weights · Measure early predictions and try to make them match No slider. Preserve what Baked already does later.

[`polish.solve`][src22] · [`polish.fit`][src23] · [`response.Linearized`][src24] · [`clock_gate.compile_gate`][src17]

```json
{
  "render": {
    "name": "polish-quiet",
    "parent": "polish-quiet"
  },
  "fit_by_concept": {
    "fur": {
      "base": "learn-high-x103",
      "steps": [
        0,
        2,
        3,
        5,
        8
      ],
      "calibrate": [
        0,
        1,
        2,
        3,
        4,
        5
      ],
      "hold": [
        6,
        7
      ],
      "objective": "quiet",
      "selected": {
        "basis_mix": 0.0,
        "ridge": 0.316227766016838,
        "trust_multiplier": 0.45988587088055743,
        "rms_step": 0.33758671258033446,
        "largest_step": 2.0,
        "predicted_relative_mse": 0.42428281345655805,
        "cv_relative_mse": 0.26683178587798384
      }
    },
    "glass": {
      "base": "learn-high-x103",
      "steps": [
        0,
        2,
        3,
        5,
        8
      ],
      "calibrate": [
        0,
        1,
        2,
        3,
        4,
        5
      ],
      "hold": [
        6,
        7
      ],
      "objective": "quiet",
      "selected": {
        "basis_mix": 1.0,
        "ridge": 0.05623413251903492,
        "trust_multiplier": 0.4153471066025405,
        "rms_step": 0.09062534904956812,
        "largest_step": 2.0,
        "predicted_relative_mse": 0.3839158517991406,
        "cv_relative_mse": 0.265597994186952
      }
    }
  }
}
```

### learn-high-x110

**Baked +10%** · weights · Use a small part of each layer to guess the stage. Aim to wait 3 steps, then push at 1.7×. Some layers see only the words and cannot tell the time. Raise the result by 10%.

[`clock_gate.compile_gate`][src17] · [`clock_gate.all_variants`][src18] · [`clock_gate.system`][src19] · [`clock_gate.estimate`][src20] · [`edit.Bake`][src21] · [`panel.configure`][src2]

```json
{
  "render": {
    "edit": {
      "gain": 1.1
    },
    "name": "learn-high-x110",
    "parent": "learn-high"
  },
  "fit": {
    "variant": {
      "name": "learn-high",
      "ridge": 0.04,
      "timing": true,
      "split": 3,
      "threshold": 0.5,
      "slope": 28.0,
      "gain": 1.7,
      "text_gain": 1.0,
      "fit_late": false,
      "mask_roles": []
    },
    "samples": 96,
    "step": 256
  }
}
```

### learn-high-x106

**Baked +6%** · weights · Use a small part of each layer to guess the stage. Aim to wait 3 steps, then push at 1.7×. Some layers see only the words and cannot tell the time. Raise the result by 6%.

[`clock_gate.compile_gate`][src17] · [`clock_gate.all_variants`][src18] · [`clock_gate.system`][src19] · [`clock_gate.estimate`][src20] · [`edit.Bake`][src21] · [`panel.configure`][src2]

```json
{
  "render": {
    "edit": {
      "gain": 1.06
    },
    "name": "learn-high-x106",
    "parent": "learn-high"
  },
  "fit": {
    "variant": {
      "name": "learn-high",
      "ridge": 0.04,
      "timing": true,
      "split": 3,
      "threshold": 0.5,
      "slope": 28.0,
      "gain": 1.7,
      "text_gain": 1.0,
      "fit_late": false,
      "mask_roles": []
    },
    "samples": 96,
    "step": 256
  }
}
```

### learn-wait2

**Baked 2** · weights · Use a small part of each layer to guess the stage. Aim to wait 2 steps, then push at 1.35×. Some layers see only the words and cannot tell the time. Use the result as is.

[`clock_gate.compile_gate`][src17] · [`clock_gate.all_variants`][src18] · [`clock_gate.system`][src19] · [`clock_gate.estimate`][src20] · [`edit.Bake`][src21] · [`panel.configure`][src2]

```json
{
  "render": {
    "name": "learn-wait2",
    "parent": "learn-wait2"
  },
  "fit": {
    "variant": {
      "name": "learn-wait2",
      "ridge": 0.04,
      "timing": true,
      "split": 2,
      "threshold": 0.5,
      "slope": 28.0,
      "gain": 1.35,
      "text_gain": 1.0,
      "fit_late": false,
      "mask_roles": []
    },
    "samples": 96,
    "step": 256
  }
}
```

### learn-wait2-x103

**Baked 2 +3%** · weights · Use a small part of each layer to guess the stage. Aim to wait 2 steps, then push at 1.35×. Some layers see only the words and cannot tell the time. Raise the result by 3%.

[`clock_gate.compile_gate`][src17] · [`clock_gate.all_variants`][src18] · [`clock_gate.system`][src19] · [`clock_gate.estimate`][src20] · [`edit.Bake`][src21] · [`panel.configure`][src2]

```json
{
  "render": {
    "edit": {
      "gain": 1.03
    },
    "name": "learn-wait2-x103",
    "parent": "learn-wait2"
  },
  "fit": {
    "variant": {
      "name": "learn-wait2",
      "ridge": 0.04,
      "timing": true,
      "split": 2,
      "threshold": 0.5,
      "slope": 28.0,
      "gain": 1.35,
      "text_gain": 1.0,
      "fit_late": false,
      "mask_roles": []
    },
    "samples": 96,
    "step": 256
  }
}
```

### learn-high

**Baked, no boost** · weights · Use a small part of each layer to guess the stage. Aim to wait 3 steps, then push at 1.7×. Some layers see only the words and cannot tell the time. Use the result as is.

[`clock_gate.compile_gate`][src17] · [`clock_gate.all_variants`][src18] · [`clock_gate.system`][src19] · [`clock_gate.estimate`][src20] · [`edit.Bake`][src21] · [`panel.configure`][src2]

```json
{
  "render": {
    "name": "learn-high",
    "parent": "learn-high"
  },
  "fit": {
    "variant": {
      "name": "learn-high",
      "ridge": 0.04,
      "timing": true,
      "split": 3,
      "threshold": 0.5,
      "slope": 28.0,
      "gain": 1.7,
      "text_gain": 1.0,
      "fit_late": false,
      "mask_roles": []
    },
    "samples": 96,
    "step": 256
  }
}
```

### learn-wait2-x106

**Baked, wait two** · weights · Use a small part of each layer to guess the stage. Aim to wait 2 steps, then push at 1.35×. Some layers see only the words and cannot tell the time. Raise the result by 6%.

[`clock_gate.compile_gate`][src17] · [`clock_gate.all_variants`][src18] · [`clock_gate.system`][src19] · [`clock_gate.estimate`][src20] · [`edit.Bake`][src21] · [`panel.configure`][src2]

```json
{
  "render": {
    "edit": {
      "gain": 1.06
    },
    "name": "learn-wait2-x106",
    "parent": "learn-wait2"
  },
  "fit": {
    "variant": {
      "name": "learn-wait2",
      "ridge": 0.04,
      "timing": true,
      "split": 2,
      "threshold": 0.5,
      "slope": 28.0,
      "gain": 1.35,
      "text_gain": 1.0,
      "fit_late": false,
      "mask_roles": []
    },
    "samples": 96,
    "step": 256
  }
}
```

### surg-paired-push-wait3

**Boost + Keep framing** · combined · Strengthen the changes the training pairs agree on. Then leave the first three steps alone and use the new file at 1.7× for the last seven.

[`response.objectives`][src25] · [`response.Linearized`][src24] · [`response.Surgery`][src26] · [`anima.fit`][src27] · [`timing_rule.loader`][src14] · [`panel.render`][src3]

```json
{
  "render": {
    "name": "surg-paired-push-wait3",
    "parent": "surg-paired-push",
    "profile": {
      "body": 1.7,
      "end": 1.7,
      "shoulder": 0,
      "skip": 3,
      "stop": 7
    }
  },
  "fit_by_concept": {
    "fur": {
      "prompts": [
        0,
        1,
        2,
        3,
        4,
        5
      ],
      "positions": [
        0,
        2,
        3,
        5,
        8
      ],
      "hold": [
        6,
        7
      ],
      "objective": "paired-push",
      "step_scale": 1.0,
      "selected": {
        "basis_mix": 1.0,
        "ridge": 0.5623413251903491,
        "trust_multiplier": 0.7954082730491366,
        "rms_step": 0.09376000935901568,
        "largest_step": 1.9999999999999998,
        "predicted_relative_mse": 0.47649431118721225,
        "cv_relative_mse": 0.8433480919948253
      }
    },
    "glass": {
      "prompts": [
        0,
        1,
        2,
        3,
        4,
        5
      ],
      "positions": [
        0,
        2,
        3,
        5,
        8
      ],
      "hold": [
        6,
        7
      ],
      "objective": "paired-push",
      "step_scale": 1.0,
      "selected": {
        "basis_mix": 1.0,
        "ridge": 0.31622776601683794,
        "trust_multiplier": 0.6879717341558889,
        "rms_step": 0.08348573270324142,
        "largest_step": 2.0,
        "predicted_relative_mse": 0.447162116541263,
        "cv_relative_mse": 0.6536252964833723
      }
    }
  },
  "observed_multipliers": [
    {
      "steps": [
        0,
        0,
        0,
        1.7,
        1.7,
        1.7,
        1.7,
        1.7,
        1.7,
        1.7
      ],
      "scenes": "all 24"
    }
  ]
}
```

### frame-chord-match

**Chord** · weights · Give each patch the same starting length. Measure the straight line between two points on the ball. Sphere follows the curved surface.

[`transport.fit`][src28] · [`transport.frames`][src29] · [`transport.transport`][src30] · [`admit.bake`][src11] · [`frame_climb.climb`][src31]

```json
{
  "render": {
    "name": "frame-chord-match",
    "parent": "frame-chord-match"
  },
  "fit": {
    "mode": "frame",
    "rule": {
      "kind": "chord",
      "ridge": 0.8,
      "trust": 0.0,
      "blend": 0.5125,
      "retain_mean": 0.375,
      "restore": 0.0
    }
  }
}
```

### surg-paired-time-clean-wait3

**Cleanup + timing** · combined · First teach the file to act later and trim changes that miss the target. Then leave the first three steps alone and use the new file at 1.7× for the last seven.

[`response.objectives`][src25] · [`response.Linearized`][src24] · [`response.Surgery`][src26] · [`anima.fit`][src27] · [`timing_rule.loader`][src14] · [`panel.render`][src3]

```json
{
  "render": {
    "name": "surg-paired-time-clean-wait3",
    "parent": "surg-paired-time-clean",
    "profile": {
      "body": 1.7,
      "end": 1.7,
      "shoulder": 0,
      "skip": 3,
      "stop": 7
    }
  },
  "fit_by_concept": {
    "fur": {
      "prompts": [
        0,
        1,
        2,
        3,
        4,
        5
      ],
      "positions": [
        0,
        2,
        3,
        5,
        8
      ],
      "hold": [
        6,
        7
      ],
      "objective": "paired-time-clean",
      "step_scale": 1.0,
      "selected": {
        "basis_mix": 0.0,
        "ridge": 0.5623413251903491,
        "trust_multiplier": 0.34763293382498023,
        "rms_step": 0.42363602789075117,
        "largest_step": 2.0,
        "predicted_relative_mse": 0.7672025166506591,
        "cv_relative_mse": 0.7422434844604667
      }
    },
    "glass": {
      "prompts": [
        0,
        1,
        2,
        3,
        4,
        5
      ],
      "positions": [
        0,
        2,
        3,
        5,
        8
      ],
      "hold": [
        6,
        7
      ],
      "objective": "paired-time-clean",
      "step_scale": 1.0,
      "selected": {
        "basis_mix": 1.0,
        "ridge": 0.1,
        "trust_multiplier": 0.34593398948396176,
        "rms_step": 0.11284570878365009,
        "largest_step": 2.0,
        "predicted_relative_mse": 0.5527303449802587,
        "cv_relative_mse": 0.49653603062109025
      }
    }
  },
  "observed_multipliers": [
    {
      "steps": [
        0,
        0,
        0,
        1.7,
        1.7,
        1.7,
        1.7,
        1.7,
        1.7,
        1.7
      ],
      "scenes": "all 24"
    }
  ]
}
```

### carrier-plain

**Compressed** · weights · Use 15 of 16 slots for the original edit. Leave it on the entire time to see what is lost just by squeezing it.

[`compression.compress`][src32] · [`anima.run`][src33] · [`compression.Control`][src34]

```json
{
  "render": {
    "name": "carrier-plain",
    "parent": "carrier-plain"
  },
  "fit": {
    "internal_gate": false,
    "gain": 1.0,
    "text": 1.0,
    "transport": null,
    "reference": [
      0.0,
      0.0,
      0.0,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7
    ]
  }
}
```

### carrier-base

**Compressed + clock** · weights · Use the spare slot to estimate when the picture is ready. The parts that read words keep acting throughout.

[`switch.install`][src35] · [`anima.run`][src33] · [`compression.Control`][src34]

```json
{
  "render": {
    "name": "carrier-base",
    "parent": "carrier-base"
  },
  "fit": {
    "internal_gate": true,
    "gain": 1.7,
    "text": 1.0,
    "transport": null,
    "reference": [
      0.0,
      0.0,
      0.0,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7
    ]
  }
}
```

### carrier-local

**Correct each block** · weights · Ask each layer to repair its own share of the text change, so it cannot rely on another layer to fix it.

[`transport.solve`][src36] · [`anima.run`][src33] · [`compression.Control`][src34]

```json
{
  "render": {
    "name": "carrier-local",
    "parent": "carrier-local"
  },
  "fit": {
    "internal_gate": true,
    "gain": 1.7,
    "text": 1.0,
    "transport": {
      "carry": 0.0,
      "ridge": 0.08333333333333333,
      "clip": 2.0,
      "gain": 1.15
    },
    "reference": [
      0.0,
      0.0,
      0.0,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7
    ]
  }
}
```

### carrier-cancel

**Correct residual** · weights · Leave the text edits in place. Teach several image layers together to cancel the unwanted early changes.

[`transport.solve`][src36] · [`anima.run`][src33] · [`compression.Control`][src34]

```json
{
  "render": {
    "name": "carrier-cancel",
    "parent": "carrier-cancel"
  },
  "fit": {
    "internal_gate": true,
    "gain": 1.7,
    "text": 1.0,
    "transport": {
      "carry": 1.0,
      "ridge": 0.08333333333333333,
      "clip": 2.0,
      "gain": 1.15
    },
    "reference": [
      0.0,
      0.0,
      0.0,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7
    ]
  }
}
```

### paired

**Cross-train** · weights · Compare two subjects in the same starting conditions. If the requested edit makes their responses too similar, build some of that difference back into the examples. Train a new file and play it at 1×.

[`anima.fit`][src37] · [`anima.crossed`][src38] · [`cross.correction`][src39] · [`train.ChangedPairs`][src40] · [`panel.render`][src3]

```json
{
  "render": {
    "gain": 1.0,
    "name": "paired",
    "parent": "paired"
  },
  "fit": {
    "seed": 1,
    "rates": {
      "g": 0.00075,
      "particle": 0.03,
      "d": 0.009000000000000001
    },
    "step": 256,
    "recipe": "unified_v21",
    "method": "crossed-training-conditions-v1",
    "controls": 1,
    "tag": "selected",
    "rule": {
      "amount": 1.125,
      "radial": 0.8125,
      "interaction": 0.0625,
      "local": 1.0,
      "guard": 0.25,
      "cap": 0.6875
    },
    "offsets": [
      3
    ]
  }
}
```

### paired-x85

**Cross-train 0.85×** · weights · Compare two subjects in the same starting conditions. If the requested edit makes their responses too similar, build some of that difference back into the examples. Train a new file and play it at 0.85×.

[`anima.fit`][src37] · [`anima.crossed`][src38] · [`cross.correction`][src39] · [`train.ChangedPairs`][src40] · [`panel.render`][src3]

```json
{
  "render": {
    "gain": 0.85,
    "name": "paired-x85",
    "parent": "paired"
  },
  "fit": {
    "seed": 1,
    "rates": {
      "g": 0.00075,
      "particle": 0.03,
      "d": 0.009000000000000001
    },
    "step": 256,
    "recipe": "unified_v21",
    "method": "crossed-training-conditions-v1",
    "controls": 1,
    "tag": "selected",
    "rule": {
      "amount": 1.125,
      "radial": 0.8125,
      "interaction": 0.0625,
      "local": 1.0,
      "guard": 0.25,
      "cap": 0.6875
    },
    "offsets": [
      3
    ]
  }
}
```

### paired-x115

**Cross-train 1.15×** · weights · Compare two subjects in the same starting conditions. If the requested edit makes their responses too similar, build some of that difference back into the examples. Train a new file and play it at 1.15×.

[`anima.fit`][src37] · [`anima.crossed`][src38] · [`cross.correction`][src39] · [`train.ChangedPairs`][src40] · [`panel.render`][src3]

```json
{
  "render": {
    "gain": 1.15,
    "name": "paired-x115",
    "parent": "paired"
  },
  "fit": {
    "seed": 1,
    "rates": {
      "g": 0.00075,
      "particle": 0.03,
      "d": 0.009000000000000001
    },
    "step": 256,
    "recipe": "unified_v21",
    "method": "crossed-training-conditions-v1",
    "controls": 1,
    "tag": "selected",
    "rule": {
      "amount": 1.125,
      "radial": 0.8125,
      "interaction": 0.0625,
      "local": 1.0,
      "guard": 0.25,
      "cap": 0.6875
    },
    "offsets": [
      3
    ]
  }
}
```

### pairedpost

**Crossed prompts** · weights · Try the slider with two different prompts at the same point in the drawing. If the responses become too similar, teach the file to keep the difference.

[`actor.optimize`][src41] · [`actor.run`][src42] · [`cross.correction`][src39] · [`panel.render`][src3]

```json
{
  "render": {
    "gain": 1.0,
    "name": "pairedpost",
    "parent": "pairedpost"
  },
  "fit": {
    "offset": 3,
    "held": 2,
    "rule": {
      "amount": 1.125,
      "cap": 0.6875,
      "guard": 0.25,
      "interaction": 0.0625,
      "local": 1.0,
      "radial": 0.8125
    },
    "gain": 1.0,
    "lr": 0.003,
    "step": 50,
    "scope": "up"
  }
}
```

### pairedpost-x85

**Crossed · 0.85×** · weights · Try the slider with two different prompts at the same point in the drawing. If the responses become too similar, teach the file to keep the difference. Play it at 0.85×.

[`actor.optimize`][src41] · [`actor.run`][src42] · [`cross.correction`][src39] · [`panel.render`][src3]

```json
{
  "render": {
    "gain": 0.85,
    "name": "pairedpost-x85",
    "parent": "pairedpost"
  },
  "fit": {
    "offset": 3,
    "held": 2,
    "rule": {
      "amount": 1.125,
      "cap": 0.6875,
      "guard": 0.25,
      "interaction": 0.0625,
      "local": 1.0,
      "radial": 0.8125
    },
    "gain": 1.0,
    "lr": 0.003,
    "step": 50,
    "scope": "up"
  }
}
```

### pairedpost-x115

**Crossed · 1.15×** · weights · Try the slider with two different prompts at the same point in the drawing. If the responses become too similar, teach the file to keep the difference. Play it at 1.15×.

[`actor.optimize`][src41] · [`actor.run`][src42] · [`cross.correction`][src39] · [`panel.render`][src3]

```json
{
  "render": {
    "gain": 1.15,
    "name": "pairedpost-x115",
    "parent": "pairedpost"
  },
  "fit": {
    "offset": 3,
    "held": 2,
    "rule": {
      "amount": 1.125,
      "cap": 0.6875,
      "guard": 0.25,
      "interaction": 0.0625,
      "local": 1.0,
      "radial": 0.8125
    },
    "gain": 1.0,
    "lr": 0.003,
    "step": 50,
    "scope": "up"
  }
}
```

### pair-length

**Distances** · weights · Keep pairs of internal signals about as far apart so different parts of the image stay distinct. Use the settings found on the toy problems.

[`tangent.Problem`][src8] · [`tangent.project`][src9] · [`climb.climb`][src10] · [`fit.learn`][src12]

```json
{
  "render": {
    "name": "pair-length",
    "parent": "pair-length"
  },
  "fit": {
    "kind": "length",
    "centered": true,
    "ridge": 0.03,
    "whitening": 1.687024,
    "blend": 0.5,
    "restore": 0.0
  }
}
```

### pair-length-match

**Distances, matched** · weights · Keep pairs of internal signals about as far apart so different parts of the image stay distinct. Borrow the settings from Angles to test which measurement helps.

[`tangent.Problem`][src8] · [`tangent.project`][src9] · [`climb.climb`][src10] · [`fit.learn`][src12]

```json
{
  "render": {
    "name": "pair-length-match",
    "parent": "pair-length-match"
  },
  "fit": {
    "kind": "length",
    "centered": true,
    "ridge": 0.0562341,
    "whitening": 3.0,
    "blend": 1.0,
    "restore": 0.0
  }
}
```

### pair-gram

**Dot products** · weights · Try to keep each pair’s combined score steady. This score depends on how big both signals are and how closely they point the same way.

[`tangent.Problem`][src8] · [`tangent.project`][src9] · [`climb.climb`][src10] · [`fit.learn`][src12]

```json
{
  "render": {
    "name": "pair-gram",
    "parent": "pair-gram"
  },
  "fit": {
    "kind": "gram",
    "centered": true,
    "ridge": 0.1,
    "whitening": 0.1687023,
    "blend": 0.5,
    "restore": 0.0
  }
}
```

### end-diag-21

**Final fit 21** · weights · Run all ten steps on training examples. Adjust the old file 21 times to get closer to Auto’s final result. It can arrive there by a different route.

[`core.reverse`][src43] · [`core.Coefficients`][src44] · [`anima.fit`][src45]

```json
{
  "render": {
    "name": "end-diag-21",
    "parent": "end-diag-21"
  },
  "fit": {
    "kind": "diag",
    "profile_reference": [
      0.0,
      0.0,
      0.0,
      1.55,
      1.55,
      1.55,
      1.55,
      1.7,
      1.7,
      1.7
    ],
    "train_ids": [
      0,
      1,
      2,
      3,
      4,
      5,
      6
    ],
    "validation_ids": [
      7
    ],
    "landmarks": 0.0,
    "fresh_noise": true,
    "rate": 0.045,
    "parameters": 3584,
    "step": 21
  }
}
```

### end-diag-35

**Final fit 35** · weights · Run all ten steps on training examples. Adjust the old file 35 times to get closer to Auto’s final result. It can arrive there by a different route.

[`core.reverse`][src43] · [`core.Coefficients`][src44] · [`anima.fit`][src45]

```json
{
  "render": {
    "name": "end-diag-35",
    "parent": "end-diag-35"
  },
  "fit": {
    "kind": "diag",
    "profile_reference": [
      0.0,
      0.0,
      0.0,
      1.55,
      1.55,
      1.55,
      1.55,
      1.7,
      1.7,
      1.7
    ],
    "train_ids": [
      0,
      1,
      2,
      3,
      4,
      5,
      6
    ],
    "validation_ids": [
      7
    ],
    "landmarks": 0.0,
    "fresh_noise": true,
    "rate": 0.045,
    "parameters": 3584,
    "step": 35
  }
}
```

### end-diag-7

**Final fit 7** · weights · Run all ten steps on training examples. Adjust the old file 7 times to get closer to Auto’s final result. It can arrive there by a different route.

[`core.reverse`][src43] · [`core.Coefficients`][src44] · [`anima.fit`][src45]

```json
{
  "render": {
    "name": "end-diag-7",
    "parent": "end-diag-7"
  },
  "fit": {
    "kind": "diag",
    "profile_reference": [
      0.0,
      0.0,
      0.0,
      1.55,
      1.55,
      1.55,
      1.55,
      1.7,
      1.7,
      1.7
    ],
    "train_ids": [
      0,
      1,
      2,
      3,
      4,
      5,
      6
    ],
    "validation_ids": [
      7
    ],
    "landmarks": 0.0,
    "fresh_noise": true,
    "rate": 0.045,
    "parameters": 3584,
    "step": 7
  }
}
```

### finish

**Finish at 2×** · timing · Aim for Auto with a 2× finish. The loader guessed the last switch one step late in 23 of 24 images.

[`levels.PLANS`][src4] · [`levels.prepare`][src5] · [`cold.fit`][src6] · [`bundle.automatic`][src7]

```json
{
  "render": {
    "embedded": "finish",
    "name": "finish"
  },
  "observed_multipliers": [
    {
      "steps": [
        0.0,
        0.0,
        0.0,
        1.55,
        1.55,
        1.55,
        1.55,
        2.0,
        2.0,
        2.0
      ],
      "scenes": [
        "fur/tuxedo-1"
      ]
    },
    {
      "steps": [
        0.0,
        0.0,
        0.0,
        1.55,
        1.55,
        1.55,
        1.55,
        1.55,
        2.0,
        2.0
      ],
      "scenes": [
        "fur/shiba-1",
        "fur/lynx-1",
        "fur/sable-1",
        "fur/lamb-1",
        "fur/fennec-1",
        "fur/coon-1",
        "fur/cavy-1",
        "fur/lion-1",
        "fur/collie-1",
        "fur/alpaca-1",
        "fur/chinchilla-1",
        "glass/camera-1",
        "glass/iris-1",
        "glass/cook-1",
        "glass/harp-1",
        "glass/horse-1",
        "glass/adult-1",
        "glass/ferry-1",
        "glass/hiker-1",
        "glass/owl-1",
        "glass/courtyard-1",
        "glass/dragon-1",
        "glass/motorbike-1"
      ]
    }
  ]
}
```

### finish-dual

**Finish, corrected** · timing · Use a better detector for the two switches. This time it reached 2× on step eight for all 24 development pictures.

[`sweep.TABLES`][src46] · [`sweep.compile_methods`][src47] · [`cold.fit`][src6] · [`bundle.automatic`][src7]

```json
{
  "render": {
    "embedded": "finish-dual",
    "name": "finish-dual"
  },
  "observed_multipliers": [
    {
      "steps": [
        0.0,
        0.0,
        0.0,
        1.55,
        1.55,
        1.55,
        1.55,
        2.0,
        2.0,
        2.0
      ],
      "scenes": "all 24"
    }
  ]
}
```

### frame-flat-match

**Flat control** · weights · Use the same settings as Sphere. Compare ordinary changes directly, keeping their sizes, to see if curving the space mattered.

[`transport.fit`][src28] · [`transport.frames`][src29] · [`transport.transport`][src30] · [`admit.bake`][src11] · [`frame_climb.climb`][src31]

```json
{
  "render": {
    "name": "frame-flat-match",
    "parent": "frame-flat-match"
  },
  "fit": {
    "mode": "frame",
    "rule": {
      "kind": "flat",
      "ridge": 0.8,
      "trust": 0.0,
      "blend": 0.5125,
      "retain_mean": 0.375,
      "restore": 0.0
    }
  }
}
```

### early-half

**Half start** · timing · Use 0.5× for the first three steps and 1.5× for the last seven. A little early influence may help when the subject itself needs to change.

[`sweep.TABLES`][src46] · [`sweep.compile_methods`][src47] · [`cold.fit`][src6] · [`bundle.automatic`][src7]

```json
{
  "render": {
    "embedded": "early-half",
    "name": "early-half"
  },
  "observed_multipliers": [
    {
      "steps": [
        0.5,
        0.5,
        0.5,
        1.5,
        1.5,
        1.5,
        1.5,
        1.5,
        1.5,
        1.5
      ],
      "scenes": "all 24"
    }
  ]
}
```

### delay3

**Keep framing** · timing · Give the scene three steps to settle. Use 1.7× for the last seven to make up for the quiet start.

[`timing_rule.Profile`][src13] · [`timing_rule.loader`][src14] · [`timing.Runner`][src15] · [`panel.render`][src3] · [`native._direct`][src16]

```json
{
  "render": {
    "name": "delay3",
    "profile": {
      "body": 1.7,
      "end": 1.7,
      "shoulder": 0,
      "skip": 3,
      "stop": 7
    }
  },
  "observed_multipliers": [
    {
      "steps": [
        0,
        0,
        0,
        1.7,
        1.7,
        1.7,
        1.7,
        1.7,
        1.7,
        1.7
      ],
      "scenes": "all 24"
    }
  ]
}
```

### surg-paired-time-clean

**Late + cleanup** · weights · Aim for a stronger late edit while shrinking changes that disagree with the before and after training examples.

[`response.objectives`][src25] · [`response.Linearized`][src24] · [`response.Surgery`][src26] · [`anima.fit`][src27]

```json
{
  "render": {
    "name": "surg-paired-time-clean",
    "parent": "surg-paired-time-clean"
  },
  "fit_by_concept": {
    "fur": {
      "prompts": [
        0,
        1,
        2,
        3,
        4,
        5
      ],
      "positions": [
        0,
        2,
        3,
        5,
        8
      ],
      "hold": [
        6,
        7
      ],
      "objective": "paired-time-clean",
      "step_scale": 1.0,
      "selected": {
        "basis_mix": 0.0,
        "ridge": 0.5623413251903491,
        "trust_multiplier": 0.34763293382498023,
        "rms_step": 0.42363602789075117,
        "largest_step": 2.0,
        "predicted_relative_mse": 0.7672025166506591,
        "cv_relative_mse": 0.7422434844604667
      }
    },
    "glass": {
      "prompts": [
        0,
        1,
        2,
        3,
        4,
        5
      ],
      "positions": [
        0,
        2,
        3,
        5,
        8
      ],
      "hold": [
        6,
        7
      ],
      "objective": "paired-time-clean",
      "step_scale": 1.0,
      "selected": {
        "basis_mix": 1.0,
        "ridge": 0.1,
        "trust_multiplier": 0.34593398948396176,
        "rms_step": 0.11284570878365009,
        "largest_step": 2.0,
        "predicted_relative_mse": 0.5527303449802587,
        "cv_relative_mse": 0.49653603062109025
      }
    }
  }
}
```

### where-gain

**Location dial** · weights · Turn the whole old slider up or down to approximate the strength of Targeted locations. This checks how far a simple dial can go.

[`anima.match`][src48] · [`allocation.solve`][src49] · [`allocation.signal`][src50] · [`anima.fit`][src51]

```json
{
  "render": {
    "name": "where-gain",
    "parent": "where-gain"
  },
  "fit_by_concept": {
    "fur": {
      "rule": {
        "contrast": "allocation",
        "ridge": 3.7037037037037037e-05,
        "amount": 1.0125000000000002
      },
      "fit_prompts": [
        0,
        1,
        2,
        3,
        4,
        5
      ],
      "held_prompts": [
        6,
        7
      ],
      "steps": [
        0,
        2,
        5,
        8
      ],
      "shuffle_seed": 8148,
      "roles": [
        0,
        1,
        2,
        3,
        4,
        7
      ],
      "gain": 1.0
    },
    "glass": {
      "rule": {
        "contrast": "allocation",
        "ridge": 3.7037037037037037e-05,
        "amount": 1.0125000000000002
      },
      "fit_prompts": [
        0,
        1,
        2,
        3,
        4,
        5
      ],
      "held_prompts": [
        6,
        7
      ],
      "steps": [
        0,
        2,
        5,
        8
      ],
      "shuffle_seed": 8148,
      "roles": [
        0,
        1,
        2,
        3,
        4,
        7
      ],
      "gain": 1.0004785745200264
    }
  }
}
```

### carrier-move

**Move text edits** · weights · Turn off those text edits, then ask the parts that can see the drawing progress to bring the useful change back later.

[`transport.solve`][src36] · [`anima.run`][src33] · [`compression.Control`][src34]

```json
{
  "render": {
    "name": "carrier-move",
    "parent": "carrier-move"
  },
  "fit": {
    "internal_gate": true,
    "gain": 1.7,
    "text": 0.0,
    "transport": {
      "carry": 1.0,
      "ridge": 0.08333333333333333,
      "clip": 2.0,
      "gain": 1.15
    },
    "reference": [
      0.0,
      0.0,
      0.0,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7
    ]
  }
}
```

### carrier-mute

**Mute text edits** · weights · Keep the image side’s guess about timing. Remove the slider’s influence on the parts that always see the same words.

[`switch.install`][src35] · [`anima.run`][src33] · [`compression.Control`][src34]

```json
{
  "render": {
    "name": "carrier-mute",
    "parent": "carrier-mute"
  },
  "fit": {
    "internal_gate": true,
    "gain": 1.7,
    "text": 0.0,
    "transport": null,
    "reference": [
      0.0,
      0.0,
      0.0,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7
    ]
  }
}
```

### relay-mute-140

**Muted 140** · weights · Silence the slider in the parts that always see the same words. Give the rest 140 extra training updates to copy Keep framing. The model still reads the full prompt.

[`anima.configure`][src52] · [`anima.recipe`][src53] · [`anima.fit`][src54] · [`toy.search`][src55]

```json
{
  "render": {
    "name": "relay-mute-140",
    "parent": "relay-mute-140"
  },
  "fit": {
    "variant": "mute",
    "constant_gain": 0.0,
    "early_loss_weight": 1.0,
    "lr": 0.024,
    "up_only": false,
    "train_ids": [
      0,
      1,
      2,
      3,
      4,
      5,
      6
    ],
    "hold": [
      7
    ],
    "teacher": [
      0.0,
      0.0,
      0.0,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7
    ],
    "path": "on-policy",
    "step": 140
  }
}
```

### relay-mute-0

**Muted · 0** · weights · Silence the slider in the parts that always see the same words. Stop there, with no extra training. The model still reads the full prompt.

[`anima.configure`][src52] · [`anima.recipe`][src53] · [`anima.fit`][src54] · [`toy.search`][src55]

```json
{
  "render": {
    "name": "relay-mute-0",
    "parent": "relay-mute-0"
  },
  "fit": {
    "variant": "mute",
    "constant_gain": 0.0,
    "early_loss_weight": 1.0,
    "lr": 0.024,
    "up_only": false,
    "train_ids": [
      0,
      1,
      2,
      3,
      4,
      5,
      6
    ],
    "hold": [
      7
    ],
    "teacher": [
      0.0,
      0.0,
      0.0,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7
    ],
    "path": "on-policy",
    "step": 0
  }
}
```

### relay-mute-70

**Muted · 70** · weights · Silence the slider in the parts that always see the same words. Give the rest 70 extra training updates to copy Keep framing. The model still reads the full prompt.

[`anima.configure`][src52] · [`anima.recipe`][src53] · [`anima.fit`][src54] · [`toy.search`][src55]

```json
{
  "render": {
    "name": "relay-mute-70",
    "parent": "relay-mute-70"
  },
  "fit": {
    "variant": "mute",
    "constant_gain": 0.0,
    "early_loss_weight": 1.0,
    "lr": 0.024,
    "up_only": false,
    "train_ids": [
      0,
      1,
      2,
      3,
      4,
      5,
      6
    ],
    "hold": [
      7
    ],
    "teacher": [
      0.0,
      0.0,
      0.0,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7
    ],
    "path": "on-policy",
    "step": 70
  }
}
```

### training

**New targets** · weights · Train a new slider on the same examples. Ask for no change at the beginning and a stronger edit toward the end.

[`train.ChangedPairs`][src40] · [`train.trial`][src56] · [`panel.configure`][src2]

```json
{
  "render": {
    "name": "training",
    "parent": "training"
  },
  "fit": {
    "options": {
      "time": [
        0,
        0,
        0,
        1.55,
        1.55,
        1.55,
        1.55,
        1.7,
        1.7,
        1.7
      ]
    },
    "seed": 1,
    "rates": {
      "g": 0.00075,
      "particle": 0.03,
      "d": 0.009000000000000001
    },
    "step": 256,
    "recipe": "unified_v21"
  }
}
```

### training-x135

**New targets 1.35×** · weights · Train a new slider on the same examples. Ask for no change at the beginning and a stronger edit toward the end. Multiply that edit by 1.35×.

[`train.ChangedPairs`][src40] · [`train.trial`][src56] · [`panel.configure`][src2]

```json
{
  "render": {
    "edit": {
      "gain": 1.35
    },
    "name": "training-x135",
    "parent": "training"
  },
  "fit": {
    "options": {
      "time": [
        0,
        0,
        0,
        1.55,
        1.55,
        1.55,
        1.55,
        1.7,
        1.7,
        1.7
      ]
    },
    "seed": 1,
    "rates": {
      "g": 0.00075,
      "particle": 0.03,
      "d": 0.009000000000000001
    },
    "step": 256,
    "recipe": "unified_v21"
  }
}
```

### training-x160

**New targets 1.6×** · weights · Train a new slider on the same examples. Ask for no change at the beginning and a stronger edit toward the end. Multiply that edit by 1.6×.

[`train.ChangedPairs`][src40] · [`train.trial`][src56] · [`panel.configure`][src2]

```json
{
  "render": {
    "edit": {
      "gain": 1.6
    },
    "name": "training-x160",
    "parent": "training"
  },
  "fit": {
    "options": {
      "time": [
        0,
        0,
        0,
        1.55,
        1.55,
        1.55,
        1.55,
        1.7,
        1.7,
        1.7
      ]
    },
    "seed": 1,
    "rates": {
      "g": 0.00075,
      "particle": 0.03,
      "d": 0.009000000000000001
    },
    "step": 256,
    "recipe": "unified_v21"
  }
}
```

### training-x185

**New targets 1.85×** · weights · Train a new slider on the same examples. Ask for no change at the beginning and a stronger edit toward the end. Multiply that edit by 1.85×.

[`train.ChangedPairs`][src40] · [`train.trial`][src56] · [`panel.configure`][src2]

```json
{
  "render": {
    "edit": {
      "gain": 1.85
    },
    "name": "training-x185",
    "parent": "training"
  },
  "fit": {
    "options": {
      "time": [
        0,
        0,
        0,
        1.55,
        1.55,
        1.55,
        1.55,
        1.7,
        1.7,
        1.7
      ]
    },
    "seed": 1,
    "rates": {
      "g": 0.00075,
      "particle": 0.03,
      "d": 0.009000000000000001
    },
    "step": 256,
    "recipe": "unified_v21"
  }
}
```

### surg-paired

**Paired** · weights · Compare what the slider does with before and after training examples. Try to keep the part they agree on and shrink the rest.

[`response.objectives`][src25] · [`response.Linearized`][src24] · [`response.Surgery`][src26] · [`anima.fit`][src27]

```json
{
  "render": {
    "name": "surg-paired",
    "parent": "surg-paired"
  },
  "fit_by_concept": {
    "fur": {
      "prompts": [
        0,
        1,
        2,
        3,
        4,
        5
      ],
      "positions": [
        0,
        2,
        3,
        5,
        8
      ],
      "hold": [
        6,
        7
      ],
      "objective": "paired",
      "step_scale": 1.0,
      "selected": {
        "basis_mix": 1.0,
        "ridge": 0.5623413251903491,
        "trust_multiplier": 1.0,
        "rms_step": 0.10081476374470079,
        "largest_step": 1.970484894442374,
        "predicted_relative_mse": 0.343579918658231,
        "cv_relative_mse": 0.8307285120507808
      }
    },
    "glass": {
      "prompts": [
        0,
        1,
        2,
        3,
        4,
        5
      ],
      "positions": [
        0,
        2,
        3,
        5,
        8
      ],
      "hold": [
        6,
        7
      ],
      "objective": "paired",
      "step_scale": 1.0,
      "selected": {
        "basis_mix": 1.0,
        "ridge": 0.1778279410038923,
        "trust_multiplier": 0.6946772524817172,
        "rms_step": 0.09008876901390243,
        "largest_step": 2.0,
        "predicted_relative_mse": 0.30796930112817156,
        "cv_relative_mse": 0.5165729369460664
      }
    }
  }
}
```

### surg-paired-wait3

**Paired + Keep framing** · combined · Use the training pairs to reduce changes that go in other directions. Then leave the first three steps alone and use the new file at 1.7× for the last seven.

[`response.objectives`][src25] · [`response.Linearized`][src24] · [`response.Surgery`][src26] · [`anima.fit`][src27] · [`timing_rule.loader`][src14] · [`panel.render`][src3]

```json
{
  "render": {
    "name": "surg-paired-wait3",
    "parent": "surg-paired",
    "profile": {
      "body": 1.7,
      "end": 1.7,
      "shoulder": 0,
      "skip": 3,
      "stop": 7
    }
  },
  "fit_by_concept": {
    "fur": {
      "prompts": [
        0,
        1,
        2,
        3,
        4,
        5
      ],
      "positions": [
        0,
        2,
        3,
        5,
        8
      ],
      "hold": [
        6,
        7
      ],
      "objective": "paired",
      "step_scale": 1.0,
      "selected": {
        "basis_mix": 1.0,
        "ridge": 0.5623413251903491,
        "trust_multiplier": 1.0,
        "rms_step": 0.10081476374470079,
        "largest_step": 1.970484894442374,
        "predicted_relative_mse": 0.343579918658231,
        "cv_relative_mse": 0.8307285120507808
      }
    },
    "glass": {
      "prompts": [
        0,
        1,
        2,
        3,
        4,
        5
      ],
      "positions": [
        0,
        2,
        3,
        5,
        8
      ],
      "hold": [
        6,
        7
      ],
      "objective": "paired",
      "step_scale": 1.0,
      "selected": {
        "basis_mix": 1.0,
        "ridge": 0.1778279410038923,
        "trust_multiplier": 0.6946772524817172,
        "rms_step": 0.09008876901390243,
        "largest_step": 2.0,
        "predicted_relative_mse": 0.30796930112817156,
        "cv_relative_mse": 0.5165729369460664
      }
    }
  },
  "observed_multipliers": [
    {
      "steps": [
        0,
        0,
        0,
        1.7,
        1.7,
        1.7,
        1.7,
        1.7,
        1.7,
        1.7
      ],
      "scenes": "all 24"
    }
  ]
}
```

### surg-paired-push

**Paired boost** · weights · Give more weight to changes that point the same way as the training examples and trim the rest. Accidental changes in those examples can come along too.

[`response.objectives`][src25] · [`response.Linearized`][src24] · [`response.Surgery`][src26] · [`anima.fit`][src27]

```json
{
  "render": {
    "name": "surg-paired-push",
    "parent": "surg-paired-push"
  },
  "fit_by_concept": {
    "fur": {
      "prompts": [
        0,
        1,
        2,
        3,
        4,
        5
      ],
      "positions": [
        0,
        2,
        3,
        5,
        8
      ],
      "hold": [
        6,
        7
      ],
      "objective": "paired-push",
      "step_scale": 1.0,
      "selected": {
        "basis_mix": 1.0,
        "ridge": 0.5623413251903491,
        "trust_multiplier": 0.7954082730491366,
        "rms_step": 0.09376000935901568,
        "largest_step": 1.9999999999999998,
        "predicted_relative_mse": 0.47649431118721225,
        "cv_relative_mse": 0.8433480919948253
      }
    },
    "glass": {
      "prompts": [
        0,
        1,
        2,
        3,
        4,
        5
      ],
      "positions": [
        0,
        2,
        3,
        5,
        8
      ],
      "hold": [
        6,
        7
      ],
      "objective": "paired-push",
      "step_scale": 1.0,
      "selected": {
        "basis_mix": 1.0,
        "ridge": 0.31622776601683794,
        "trust_multiplier": 0.6879717341558889,
        "rms_step": 0.08348573270324142,
        "largest_step": 2.0,
        "predicted_relative_mse": 0.447162116541263,
        "cv_relative_mse": 0.6536252964833723
      }
    }
  }
}
```

### surg-paired-time

**Paired late** · weights · Measure the trained slider on its own examples. Adjust the weights so it aims for less change early and more change late.

[`response.objectives`][src25] · [`response.Linearized`][src24] · [`response.Surgery`][src26] · [`anima.fit`][src27]

```json
{
  "render": {
    "name": "surg-paired-time",
    "parent": "surg-paired-time"
  },
  "fit_by_concept": {
    "fur": {
      "prompts": [
        0,
        1,
        2,
        3,
        4,
        5
      ],
      "positions": [
        0,
        2,
        3,
        5,
        8
      ],
      "hold": [
        6,
        7
      ],
      "objective": "paired-time",
      "step_scale": 1.0,
      "selected": {
        "basis_mix": 0.125,
        "ridge": 0.31622776601683794,
        "trust_multiplier": 0.22681698254744015,
        "rms_step": 0.3349644904747836,
        "largest_step": 2.0,
        "predicted_relative_mse": 0.7750703704713882,
        "cv_relative_mse": 0.634549585204408
      }
    },
    "glass": {
      "prompts": [
        0,
        1,
        2,
        3,
        4,
        5
      ],
      "positions": [
        0,
        2,
        3,
        5,
        8
      ],
      "hold": [
        6,
        7
      ],
      "objective": "paired-time",
      "step_scale": 1.0,
      "selected": {
        "basis_mix": 1.0,
        "ridge": 0.1778279410038923,
        "trust_multiplier": 0.29834155009725655,
        "rms_step": 0.08460333332228463,
        "largest_step": 1.9999999999999998,
        "predicted_relative_mse": 0.658320175653279,
        "cv_relative_mse": 0.6019799558798629
      }
    }
  }
}
```

### surg-paired-half

**Paired ½** · weights · Make half of the Paired adjustment to the file. The original slider still plays at the full user setting.

[`response.objectives`][src25] · [`response.Linearized`][src24] · [`response.Surgery`][src26] · [`anima.fit`][src27]

```json
{
  "render": {
    "name": "surg-paired-half",
    "parent": "surg-paired-half"
  },
  "fit_by_concept": {
    "fur": {
      "prompts": [
        0,
        1,
        2,
        3,
        4,
        5
      ],
      "positions": [
        0,
        2,
        3,
        5,
        8
      ],
      "hold": [
        6,
        7
      ],
      "objective": "paired",
      "step_scale": 0.5,
      "selected": {
        "basis_mix": 1.0,
        "ridge": 0.5623413251903491,
        "trust_multiplier": 1.0,
        "rms_step": 0.10081476374470079,
        "largest_step": 1.970484894442374,
        "predicted_relative_mse": 0.343579918658231,
        "cv_relative_mse": 0.8307285120507808
      }
    },
    "glass": {
      "prompts": [
        0,
        1,
        2,
        3,
        4,
        5
      ],
      "positions": [
        0,
        2,
        3,
        5,
        8
      ],
      "hold": [
        6,
        7
      ],
      "objective": "paired",
      "step_scale": 0.5,
      "selected": {
        "basis_mix": 1.0,
        "ridge": 0.1778279410038923,
        "trust_multiplier": 0.6946772524817172,
        "rms_step": 0.09008876901390243,
        "largest_step": 2.0,
        "predicted_relative_mse": 0.30796930112817156,
        "cv_relative_mse": 0.5165729369460664
      }
    }
  }
}
```

### surg-paired-half-wait3

**Paired ½ + timing** · combined · Apply half of the Paired correction to the file. Then leave the first three steps alone and use the new file at 1.7× for the last seven.

[`response.objectives`][src25] · [`response.Linearized`][src24] · [`response.Surgery`][src26] · [`anima.fit`][src27] · [`timing_rule.loader`][src14] · [`panel.render`][src3]

```json
{
  "render": {
    "name": "surg-paired-half-wait3",
    "parent": "surg-paired-half",
    "profile": {
      "body": 1.7,
      "end": 1.7,
      "shoulder": 0,
      "skip": 3,
      "stop": 7
    }
  },
  "fit_by_concept": {
    "fur": {
      "prompts": [
        0,
        1,
        2,
        3,
        4,
        5
      ],
      "positions": [
        0,
        2,
        3,
        5,
        8
      ],
      "hold": [
        6,
        7
      ],
      "objective": "paired",
      "step_scale": 0.5,
      "selected": {
        "basis_mix": 1.0,
        "ridge": 0.5623413251903491,
        "trust_multiplier": 1.0,
        "rms_step": 0.10081476374470079,
        "largest_step": 1.970484894442374,
        "predicted_relative_mse": 0.343579918658231,
        "cv_relative_mse": 0.8307285120507808
      }
    },
    "glass": {
      "prompts": [
        0,
        1,
        2,
        3,
        4,
        5
      ],
      "positions": [
        0,
        2,
        3,
        5,
        8
      ],
      "hold": [
        6,
        7
      ],
      "objective": "paired",
      "step_scale": 0.5,
      "selected": {
        "basis_mix": 1.0,
        "ridge": 0.1778279410038923,
        "trust_multiplier": 0.6946772524817172,
        "rms_step": 0.09008876901390243,
        "largest_step": 2.0,
        "predicted_relative_mse": 0.30796930112817156,
        "cv_relative_mse": 0.5165729369460664
      }
    }
  },
  "observed_multipliers": [
    {
      "steps": [
        0,
        0,
        0,
        1.7,
        1.7,
        1.7,
        1.7,
        1.7,
        1.7,
        1.7
      ],
      "scenes": "all 24"
    }
  ]
}
```

### relay-fit-140

**Partial 140** · weights · Keep about three fifths of the slider’s effect on those parts. Give the rest 140 extra training updates to copy Keep framing. The model still reads the full prompt.

[`anima.configure`][src52] · [`anima.recipe`][src53] · [`anima.fit`][src54] · [`toy.search`][src55]

```json
{
  "render": {
    "name": "relay-fit-140",
    "parent": "relay-fit-140"
  },
  "fit": {
    "variant": "fit",
    "constant_gain": 0.59375,
    "early_loss_weight": 0.125,
    "lr": 0.024,
    "up_only": false,
    "train_ids": [
      0,
      1,
      2,
      3,
      4,
      5,
      6
    ],
    "hold": [
      7
    ],
    "teacher": [
      0.0,
      0.0,
      0.0,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7
    ],
    "path": "on-policy",
    "step": 140
  }
}
```

### relay-fit-0

**Partial · 0** · weights · Keep about three fifths of the slider’s effect on those parts. Stop there, with no extra training. The model still reads the full prompt.

[`anima.configure`][src52] · [`anima.recipe`][src53] · [`anima.fit`][src54] · [`toy.search`][src55]

```json
{
  "render": {
    "name": "relay-fit-0",
    "parent": "relay-fit-0"
  },
  "fit": {
    "variant": "fit",
    "constant_gain": 0.59375,
    "early_loss_weight": 0.125,
    "lr": 0.024,
    "up_only": false,
    "train_ids": [
      0,
      1,
      2,
      3,
      4,
      5,
      6
    ],
    "hold": [
      7
    ],
    "teacher": [
      0.0,
      0.0,
      0.0,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7
    ],
    "path": "on-policy",
    "step": 0
  }
}
```

### relay-fit-70

**Partial · 70** · weights · Keep about three fifths of the slider’s effect on those parts. Give the rest 70 extra training updates to copy Keep framing. The model still reads the full prompt.

[`anima.configure`][src52] · [`anima.recipe`][src53] · [`anima.fit`][src54] · [`toy.search`][src55]

```json
{
  "render": {
    "name": "relay-fit-70",
    "parent": "relay-fit-70"
  },
  "fit": {
    "variant": "fit",
    "constant_gain": 0.59375,
    "early_loss_weight": 0.125,
    "lr": 0.024,
    "up_only": false,
    "train_ids": [
      0,
      1,
      2,
      3,
      4,
      5,
      6
    ],
    "hold": [
      7
    ],
    "teacher": [
      0.0,
      0.0,
      0.0,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7
    ],
    "path": "on-policy",
    "step": 70
  }
}
```

### early-quarter

**Quarter start** · timing · Use 0.25× for the first three steps and 1.55× for the last seven. A little early influence may help when the subject itself needs to change.

[`sweep.TABLES`][src46] · [`sweep.compile_methods`][src47] · [`cold.fit`][src6] · [`bundle.automatic`][src7]

```json
{
  "render": {
    "embedded": "early-quarter",
    "name": "early-quarter"
  },
  "observed_multipliers": [
    {
      "steps": [
        0.25,
        0.25,
        0.25,
        1.55,
        1.55,
        1.55,
        1.55,
        1.55,
        1.55,
        1.55
      ],
      "scenes": "all 24"
    }
  ]
}
```

### cohort-null

**Random turn** · weights · Move in a random direction by the same distance in the calibration examples. If this works just as well, the shared change may be irrelevant.

[`fit.arms`][src57] · [`fit.direction`][src58] · [`anima.export`][src59] · [`toy.search`][src60]

```json
{
  "render": {
    "name": "cohort-null",
    "parent": "cohort-null"
  },
  "fit": {
    "names": [
      "fur",
      "glass",
      "zoom",
      "dragon",
      "fur-seed7",
      "glass-seed7",
      "mono"
    ],
    "seed": {
      "calibration": 105421,
      "fresh": 706553,
      "shifted": 203749
    },
    "probes": 128,
    "rule": {
      "ridge": 0.045,
      "confidence": 2.0,
      "limit": 1.125,
      "strength": 1.45
    }
  }
}
```

### post140

**Refit 140** · weights · Give the original slider 140 extra training updates to copy Auto’s behavior along the way. It still runs on a fixed dial.

[`distill.learn`][src61] · [`distill.teachers`][src62] · [`distill.loss_for`][src63] · [`panel.configure`][src2]

```json
{
  "render": {
    "name": "post140",
    "parent": "post140"
  },
  "fit": {
    "weights": [
      0.0,
      0.0,
      0.0,
      1.55,
      1.55,
      1.55,
      1.55,
      1.7,
      1.7,
      1.7
    ],
    "train": 70,
    "hold": 1,
    "path": "on-policy",
    "lr": 0.02,
    "scope": "both",
    "metric": "linear",
    "early_weight": 1.0,
    "step": 140
  }
}
```

### post140-x95

**Refit 140 · 0.95×** · weights · Give the original slider 140 extra training updates to copy Auto’s behavior along the way. It still runs on a fixed dial. Multiply that edit by 0.95×.

[`distill.learn`][src61] · [`distill.teachers`][src62] · [`distill.loss_for`][src63] · [`panel.configure`][src2]

```json
{
  "render": {
    "edit": {
      "gain": 0.9500000000000001
    },
    "name": "post140-x95",
    "parent": "post140"
  },
  "fit": {
    "weights": [
      0.0,
      0.0,
      0.0,
      1.55,
      1.55,
      1.55,
      1.55,
      1.7,
      1.7,
      1.7
    ],
    "train": 70,
    "hold": 1,
    "path": "on-policy",
    "lr": 0.02,
    "scope": "both",
    "metric": "linear",
    "early_weight": 1.0,
    "step": 140
  }
}
```

### post280

**Refit 280** · weights · Give the original slider 280 extra training updates to copy Auto’s behavior along the way. It still runs on a fixed dial.

[`distill.learn`][src61] · [`distill.teachers`][src62] · [`distill.loss_for`][src63] · [`panel.configure`][src2]

```json
{
  "render": {
    "name": "post280",
    "parent": "post280"
  },
  "fit": {
    "weights": [
      0.0,
      0.0,
      0.0,
      1.55,
      1.55,
      1.55,
      1.55,
      1.7,
      1.7,
      1.7
    ],
    "train": 70,
    "hold": 1,
    "path": "on-policy",
    "lr": 0.02,
    "scope": "both",
    "metric": "linear",
    "early_weight": 1.0,
    "step": 280
  }
}
```

### post280-x105

**Refit 280 · 1.05×** · weights · Give the original slider 280 extra training updates to copy Auto’s behavior along the way. It still runs on a fixed dial. Multiply that edit by 1.05×.

[`distill.learn`][src61] · [`distill.teachers`][src62] · [`distill.loss_for`][src63] · [`panel.configure`][src2]

```json
{
  "render": {
    "edit": {
      "gain": 1.05
    },
    "name": "post280-x105",
    "parent": "post280"
  },
  "fit": {
    "weights": [
      0.0,
      0.0,
      0.0,
      1.55,
      1.55,
      1.55,
      1.55,
      1.7,
      1.7,
      1.7
    ],
    "train": 70,
    "hold": 1,
    "path": "on-policy",
    "lr": 0.02,
    "scope": "both",
    "metric": "linear",
    "early_weight": 1.0,
    "step": 280
  }
}
```

### post280-x110

**Refit 280 · 1.1×** · weights · Give the original slider 280 extra training updates to copy Auto’s behavior along the way. It still runs on a fixed dial. Multiply that edit by 1.1×.

[`distill.learn`][src61] · [`distill.teachers`][src62] · [`distill.loss_for`][src63] · [`panel.configure`][src2]

```json
{
  "render": {
    "edit": {
      "gain": 1.1
    },
    "name": "post280-x110",
    "parent": "post280"
  },
  "fit": {
    "weights": [
      0.0,
      0.0,
      0.0,
      1.55,
      1.55,
      1.55,
      1.55,
      1.7,
      1.7,
      1.7
    ],
    "train": 70,
    "hold": 1,
    "path": "on-policy",
    "lr": 0.02,
    "scope": "both",
    "metric": "linear",
    "early_weight": 1.0,
    "step": 280
  }
}
```

### cohort-reverse

**Reverse drift** · weights · Push in the opposite direction from Shared drift. Compare the result to see whether removing this shared part helped.

[`fit.arms`][src57] · [`fit.direction`][src58] · [`anima.export`][src59] · [`toy.search`][src60]

```json
{
  "render": {
    "name": "cohort-reverse",
    "parent": "cohort-reverse"
  },
  "fit": {
    "names": [
      "fur",
      "glass",
      "zoom",
      "dragon",
      "fur-seed7",
      "glass-seed7",
      "mono"
    ],
    "seed": {
      "calibration": 105421,
      "fresh": 706553,
      "shifted": 203749
    },
    "probes": 128,
    "rule": {
      "ridge": 0.045,
      "confidence": 2.0,
      "limit": 1.125,
      "strength": 1.45
    }
  }
}
```

### rotate

**Rotation** · weights · Point each small change toward what the training examples ask for. Keep its size at that layer. The final picture can still change strength.

[`grouped.search`][src64] · [`grouped.polar`][src65] · [`anima.fit`][src66]

```json
{
  "render": {
    "name": "rotate",
    "parent": "rotate"
  },
  "fit": {
    "sampled_positions": [
      1,
      3,
      6,
      8
    ],
    "sampled_tokens": 8,
    "states": 32
  }
}
```

### rotate-cv

**Rotation, selected** · weights · Try several ways to turn each piece of the edit toward the examples. Keep the one that predicts other training pairs best. Leaving a piece alone is an option.

[`grouped.search`][src64] · [`grouped.polar`][src65] · [`anima.fit`][src66]

```json
{
  "render": {
    "name": "rotate-cv",
    "parent": "rotate-cv"
  },
  "fit": {
    "sampled_positions": [
      1,
      3,
      6,
      8
    ],
    "sampled_tokens": 8,
    "states": 32
  }
}
```

### cohort

**Shared drift** · weights · Look for a direction shared by unrelated edits. Turn this slider slightly away from it while preserving its measured energy. Some shared changes can be useful.

[`fit.arms`][src57] · [`fit.direction`][src58] · [`anima.export`][src59] · [`toy.search`][src60]

```json
{
  "render": {
    "name": "cohort",
    "parent": "cohort"
  },
  "fit": {
    "names": [
      "fur",
      "glass",
      "zoom",
      "dragon",
      "fur-seed7",
      "glass-seed7",
      "mono"
    ],
    "seed": {
      "calibration": 105421,
      "fresh": 706553,
      "shifted": 203749
    },
    "probes": 128,
    "rule": {
      "ridge": 0.045,
      "confidence": 2.0,
      "limit": 1.125,
      "strength": 1.45
    }
  }
}
```

### where-shuffle

**Shuffled locations** · weights · Mix up the positions in the training examples before learning the correction. This checks whether knowing the right locations helped.

[`allocation.solve`][src49] · [`allocation.signal`][src50] · [`anima.fit`][src51]

```json
{
  "render": {
    "name": "where-shuffle",
    "parent": "where-shuffle"
  },
  "fit": {
    "rule": {
      "contrast": "allocation",
      "ridge": 3.7037037037037037e-05,
      "amount": 1.0125000000000002
    },
    "fit_prompts": [
      0,
      1,
      2,
      3,
      4,
      5
    ],
    "held_prompts": [
      6,
      7
    ],
    "steps": [
      0,
      2,
      5,
      8
    ],
    "shuffle_seed": 8148,
    "roles": [
      0,
      1,
      2,
      3,
      4,
      7
    ]
  }
}
```

### frame-climb

**Sphere** · weights · Treat each patch as a point on a ball. Bring the requested changes together and try to remove changes that already separate parts of the original picture.

[`transport.fit`][src28] · [`transport.frames`][src29] · [`transport.transport`][src30] · [`admit.bake`][src11] · [`frame_climb.climb`][src31]

```json
{
  "render": {
    "name": "frame-climb",
    "parent": "frame-climb"
  },
  "fit": {
    "mode": "frame",
    "rule": {
      "kind": "sphere",
      "ridge": 0.8,
      "trust": 0.0,
      "blend": 0.5125,
      "retain_mean": 0.375,
      "restore": 0.0
    }
  }
}
```

### frame-default

**Sphere preset** · weights · Use the same idea as Sphere with the starting settings, before the search for better ones.

[`transport.fit`][src28] · [`transport.frames`][src29] · [`transport.transport`][src30] · [`admit.bake`][src11] · [`frame_climb.climb`][src31]

```json
{
  "render": {
    "name": "frame-default",
    "parent": "frame-default"
  },
  "fit": {
    "mode": "frame",
    "rule": {
      "kind": "sphere",
      "ridge": 0.8,
      "trust": 1.0,
      "blend": 1.0,
      "retain_mean": 0.0,
      "restore": 1.0
    }
  }
}
```

### shoulder

**Start sooner** · timing · Leave the first two steps alone, try half strength on step three, then use 1.7× for the last seven.

[`levels.PLANS`][src4] · [`levels.prepare`][src5] · [`cold.fit`][src6] · [`bundle.automatic`][src7]

```json
{
  "render": {
    "embedded": "shoulder",
    "name": "shoulder"
  },
  "observed_multipliers": [
    {
      "steps": [
        0.0,
        0.0,
        0.5,
        1.7,
        1.7,
        1.7,
        1.7,
        1.7,
        1.7,
        1.7
      ],
      "scenes": "all 24"
    }
  ]
}
```

### where

**Targeted locations** · weights · Look at where the training pairs differ most. Try to teach the file to focus its effort there. You draw no mask.

[`allocation.solve`][src49] · [`allocation.signal`][src50] · [`anima.fit`][src51]

```json
{
  "render": {
    "name": "where",
    "parent": "where"
  },
  "fit": {
    "rule": {
      "contrast": "allocation",
      "ridge": 3.7037037037037037e-05,
      "amount": 1.0125000000000002
    },
    "fit_prompts": [
      0,
      1,
      2,
      3,
      4,
      5
    ],
    "held_prompts": [
      6,
      7
    ],
    "steps": [
      0,
      2,
      5,
      8
    ],
    "shuffle_seed": 8148,
    "roles": [
      0,
      1,
      2,
      3,
      4,
      7
    ]
  }
}
```

### cancel-60

**Text 0.6×** · weights · Set only the slider’s text edits to 0.6×. Teach the next layer to cancel early changes and bring back the effect later. Your prompt and dial stay the same.

[`fit.fit`][src67] · [`anima.estimate`][src68] · [`compile.configure`][src69] · [`anima.run`][src70]

```json
{
  "render": {
    "name": "cancel-60",
    "parent": "cancel-60"
  },
  "fit": {
    "spec": {
      "width": 7,
      "threshold": 0.5,
      "slope": 28.0,
      "cap": 14.0
    },
    "text_gain": 0.6,
    "samples": 96,
    "reference": [
      0.0,
      0.0,
      0.0,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7
    ],
    "ridge": 0.09,
    "refit": true
  }
}
```

### cancel-170

**Text 1.7×** · weights · Set only the slider’s text edits to 1.7×. Teach the next layer to cancel early changes and bring back the effect later. Your prompt and dial stay the same.

[`fit.fit`][src67] · [`anima.estimate`][src68] · [`compile.configure`][src69] · [`anima.run`][src70]

```json
{
  "render": {
    "name": "cancel-170",
    "parent": "cancel-170"
  },
  "fit": {
    "spec": {
      "width": 7,
      "threshold": 0.5,
      "slope": 28.0,
      "cap": 14.0
    },
    "text_gain": 1.7,
    "samples": 96,
    "reference": [
      0.0,
      0.0,
      0.0,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7
    ],
    "ridge": 0.09,
    "refit": true
  }
}
```

### cancel-100

**Text 1×** · weights · Set only the slider’s text edits to 1×. Teach the next layer to cancel early changes and bring back the effect later. Your prompt and dial stay the same.

[`fit.fit`][src67] · [`anima.estimate`][src68] · [`compile.configure`][src69] · [`anima.run`][src70]

```json
{
  "render": {
    "name": "cancel-100",
    "parent": "cancel-100"
  },
  "fit": {
    "spec": {
      "width": 7,
      "threshold": 0.5,
      "slope": 28.0,
      "cap": 14.0
    },
    "text_gain": 1.0,
    "samples": 96,
    "reference": [
      0.0,
      0.0,
      0.0,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7,
      1.7
    ],
    "ridge": 0.09,
    "refit": true
  }
}
```

### delay2

**Wait two** · timing · Leave the first two steps alone so the subject can take shape. Run the remaining eight at 1.4×.

[`timing_rule.Profile`][src13] · [`timing_rule.loader`][src14] · [`timing.Runner`][src15] · [`panel.render`][src3] · [`native._direct`][src16]

```json
{
  "render": {
    "name": "delay2",
    "profile": {
      "body": 1.4,
      "end": 1.4,
      "shoulder": 0,
      "skip": 2,
      "stop": 7
    }
  },
  "observed_multipliers": [
    {
      "steps": [
        0,
        0,
        1.4,
        1.4,
        1.4,
        1.4,
        1.4,
        1.4,
        1.4,
        1.4
      ],
      "scenes": "all 24"
    }
  ]
}
```

### early-soft

**¾ start** · timing · Use 0.75× for the first three steps and 1.25× for the last seven. A little early influence may help when the subject itself needs to change.

[`sweep.TABLES`][src46] · [`sweep.compile_methods`][src47] · [`cold.fit`][src6] · [`bundle.automatic`][src7]

```json
{
  "render": {
    "embedded": "early-soft",
    "name": "early-soft"
  },
  "observed_multipliers": [
    {
      "steps": [
        0.75,
        0.75,
        0.75,
        1.25,
        1.25,
        1.25,
        1.25,
        1.25,
        1.25,
        1.25
      ],
      "scenes": "all 24"
    }
  ]
}
```

[src1]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/native.py#L84-L98
[src2]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/panel.py#L79-L145
[src3]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/panel.py#L152-L235
[src4]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/auto/levels.py#L23-L30
[src5]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/auto/levels.py#L34-L58
[src6]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/auto/cold.py#L120-L171
[src7]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/auto/bundle.py#L204-L219
[src8]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/geometry/tangent.py#L121-L184
[src9]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/geometry/tangent.py#L188-L193
[src10]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/geometry/climb.py#L167-L212
[src11]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/geometry/admit.py#L136-L181
[src12]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/geometry/fit.py#L126-L179
[src13]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/timing_rule.py#L27-L55
[src14]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/timing_rule.py#L63-L96
[src15]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/timing.py#L91-L179
[src16]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/particle_auto/native.py#L115-L163
[src17]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/clock_gate.py#L34-L66
[src18]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/clock_gate.py#L232-L243
[src19]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/clock_gate.py#L282-L319
[src20]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/clock_gate.py#L365-L409
[src21]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/edit.py#L76-L101
[src22]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/surgery/polish.py#L62-L85
[src23]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/surgery/polish.py#L116-L189
[src24]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/surgery/response.py#L85-L195
[src25]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/surgery/response.py#L64-L82
[src26]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/surgery/response.py#L198-L336
[src27]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/surgery/anima.py#L126-L214
[src28]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/geometry/transport.py#L159-L168
[src29]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/geometry/transport.py#L78-L109
[src30]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/geometry/transport.py#L57-L61
[src31]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/geometry/frame_climb.py#L86-L125
[src32]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/carrier/compression.py#L164-L225
[src33]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/carrier/anima.py#L165-L333
[src34]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/carrier/compression.py#L15-L31
[src35]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/carrier/switch.py#L55-L121
[src36]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/carrier/transport.py#L39-L91
[src37]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/paired/anima.py#L243-L276
[src38]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/paired/anima.py#L151-L164
[src39]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/paired/cross.py#L73-L91
[src40]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/train.py#L45-L97
[src41]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/paired/actor.py#L128-L170
[src42]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/paired/actor.py#L173-L246
[src43]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/endpoints/core.py#L34-L70
[src44]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/endpoints/core.py#L73-L138
[src45]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/endpoints/anima.py#L127-L257
[src46]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/auto/sweep.py#L21-L26
[src47]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/auto/sweep.py#L31-L75
[src48]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/where/anima.py#L166-L193
[src49]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/where/allocation.py#L93-L122
[src50]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/where/allocation.py#L32-L47
[src51]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/where/anima.py#L236-L318
[src52]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/relay/anima.py#L49-L95
[src53]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/relay/anima.py#L36-L46
[src54]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/relay/anima.py#L98-L207
[src55]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/relay/toy.py#L118-L138
[src56]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/train.py#L131-L225
[src57]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/cohort/fit.py#L141-L156
[src58]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/cohort/fit.py#L116-L132
[src59]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/cohort/anima.py#L394-L460
[src60]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/cohort/toy.py#L174-L230
[src61]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/distill.py#L150-L243
[src62]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/distill.py#L43-L76
[src63]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/distill.py#L103-L111
[src64]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/modal/grouped.py#L26-L95
[src65]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/modal/grouped.py#L13-L22
[src66]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/modal/anima.py#L198-L255
[src67]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/residual/fit.py#L23-L56
[src68]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/residual/anima.py#L141-L170
[src69]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/residual/compile.py#L128-L134
[src70]: https://github.com/HyperGAN/particle-sliders/blob/1315d2fa378c0df6a413bd5e3f109302e99e8d70/research/probes/keep_scene/isolation/universal/residual/anima.py#L174-L241
