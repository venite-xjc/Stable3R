# Third-party notices

Source headers and bundled license files are retained. These components do not
become MIT-licensed merely because they are packaged in Stable3R.

| Component | Location / use | License notice |
|---|---|---|
| Pi3 research model | `pi3/`, checkpoint-compatible architecture | `pi3/LICENSE`, non-commercial notice |
| DINOv2 and Meta-derived transformer layers | `pi3/models/dinov2/`, Meta-header files in `pi3/models/layers/` | Apache 2.0; upstream headers and full `pi3/models/dinov2/LICENSE` |
| CroCo/DUSt3R RoPE | `pi3/models/layers/pos_embed.py`, `pi3/models/curope/` | Naver CC BY-NC-SA 4.0; upstream `LICENSE` / `NOTICE` and full `CC-BY-NC-SA-4.0.txt` in `pi3/models/curope/` |
| CUT3R/DUSt3R evaluation utilities | `stable3r/evaluation/legacy/` | retained CC BY-NC-SA 4.0 text and provenance |
| Project-local CASTLE attention kernels | `castle/` and derived dense implementation | retained parent distribution terms in `castle/LICENSE`; inspected source provenance in `castle/NOTICE` |
| StreamVGGT and other baselines | externally cloned code, not bundled | each upstream repository's original terms |

The root license retains the parent Pi3 research distribution's terms; the
component-specific licenses above additionally govern their respective files.
Checkpoint licensing is separate from code licensing. The final public checkpoint
must be accompanied by its own accurate model notice and provenance.

Upstream license sources:

- DINOv2: https://github.com/facebookresearch/dinov2/blob/main/LICENSE
- CroCo: https://github.com/naver/croco/blob/master/LICENSE and `NOTICE`
- CC BY-NC-SA 4.0 legal text: https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.txt
- MAE portions of CroCo positional embeddings: https://github.com/facebookresearch/mae/blob/main/LICENSE; the full upstream text is retained as `pi3/models/curope/MAE-LICENSE`.

Stable3R's RoPE changes preserve the original arithmetic: package-local CUDA
extension loading takes precedence, the CUDA dispatch uses PyTorch's current
`scalar_type()` API, and the build honors `TORCH_CUDA_ARCH_LIST`. The vendored
positional embedding code retains the parent project's package imports and
PyTorch fallback changes. Original Naver source notices are retained.
