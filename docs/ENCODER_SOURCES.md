# Encoder and hardware source audit: Task 2

Audit date: 2026-11-16. This document records primary-source contracts and a
tiny, randomly initialized architecture check. It does **not** claim that
the real pretrained checkpoints or a Blackwell GPU were executed locally.
No package, model, dataset or archive was downloaded for this audit.

## Exact configured checkpoints

| Checkpoint | Published contract | Implication |
|---|---|---|
| `google/siglip2-base-patch16-224` | `model_type: siglip`; nested vision `model_type: siglip_vision_model`; saved Transformers version `4.49.0.dev0` | This FixRes checkpoint uses existing SigLIP classes. Its name is not evidence that native `siglip2` classes are required. |
| Same image processor | `SiglipImageProcessor`, `SiglipProcessor`, 224-by-224, mean/std `[0.5,0.5,0.5]`, rescale `1/255`, bilinear resample value 2 | A slow `AutoImageProcessor` is sufficient and avoids requiring a fast torchvision backend. Processor resizing/normalization must be preserved. |
| `microsoft/deberta-v3-base` | `model_type: deberta-v2`, hidden size 768, 12 layers, 12 heads, maximum positions 512 | `AutoModel` resolves to `DebertaV2Model`; use a guarded hidden-state pooling path rather than assuming a pooler. |
| Same tokenizer | `do_lower_case: false`, `vocab_type: spm` | AutoTokenizer resolves via DeBERTa-v2 mapping. SentencePiece is required for the slow tokenizer; fast conversion may additionally need protobuf. |

Primary checkpoint files:

- [SigLIP 2 FixRes config](https://huggingface.co/google/siglip2-base-patch16-224/raw/main/config.json)
- [SigLIP image preprocessing config](https://huggingface.co/google/siglip2-base-patch16-224/blob/main/preprocessor_config.json)
- [DeBERTa-v3 config](https://huggingface.co/microsoft/deberta-v3-base/blob/main/config.json)
- [DeBERTa-v3 tokenizer config](https://huggingface.co/microsoft/deberta-v3-base/blob/main/tokenizer_config.json)

These public files were inspected without fetching the checkpoint weights.
They establish published configuration, not proof that arbitrary historical
Transformers releases load the real checkpoints correctly.

Observed repository revisions available for explicit YAML pinning are
`75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2` for SigLIP 2, reported by the
[official model API](https://huggingface.co/api/models/google/siglip2-base-patch16-224),
and `8ccc9b6f36199bec6961081d44eb72fb3f7353f3` for DeBERTa-v3, reached from
the [official repository head's commit link](https://huggingface.co/microsoft/deberta-v3-base/commit/8ccc9b6f36199bec6961081d44eb72fb3f7353f3).
These are repository revisions, not locally verified weight-file hashes.

## Versioned Transformers evidence

The [4.49.0 AutoModel mapping](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/auto/modeling_auto.py)
contains `deberta-v2 -> DebertaV2Model`, `siglip -> SiglipModel`, and
`siglip_vision_model -> SiglipVisionModel`. The
[4.49.0 tokenizer mapping](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/auto/tokenization_auto.py)
contains both DebertaV2 tokenizer implementations, with availability dependent
on sentencepiece/tokenizers. The
[4.49.0 image processor mapping](https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/models/auto/image_processing_auto.py)
registers slow and fast SigLIP image processors.

The versioned [DebertaV2Model source](https://raw.githubusercontent.com/huggingface/transformers/v4.49.0/src/transformers/models/deberta_v2/modeling_deberta_v2.py)
returns a BaseModelOutput. The versioned
[SiglipVisionModel source](https://raw.githubusercontent.com/huggingface/transformers/v4.49.0/src/transformers/models/siglip/modeling_siglip.py)
returns BaseModelOutputWithPooling and documents loading a vision-only model
from a full SigLIP repository. Production adapters should still validate output
type, rank, feature width and finite values; class documentation is not a
reason to silently accept incompatible outputs.

Native `model_type: siglip2`/NaFlex is a different contract: ordinary released
Transformers support starts at 4.50.0. The special `4.49.0-SigLIP-2` tag was not
an ordinary PyPI release. The [4.50.0 release notes](https://github.com/huggingface/transformers/releases/tag/v4.50.0)
distinguish backward-compatible FixRes from native NaFlex. This repository's
configured FixRes model does not establish NaFlex support. Earlier source
evidence is also retained in [SOURCE_AUDIT.md](SOURCE_AUDIT.md).

A further dependency interaction matters for the target text checkpoint. Its
[published file listing](https://huggingface.co/microsoft/deberta-v3-base/tree/main)
contains `pytorch_model.bin` (371 MB) and no listed `model.safetensors`. The
[Transformers 4.57.1 loading guard](https://raw.githubusercontent.com/huggingface/transformers/v4.57.1/src/transformers/utils/import_utils.py)
requires Torch 2.6 or later for this binary loading path, even when weights-only
loading is requested. The same restriction does not apply to safetensors.
Therefore a broad combination of Torch 2.4 and all Transformers 4.x releases
would falsely imply target compatibility. A general Torch floor of 2.6 avoids
that known combination; Blackwell still needs an appropriate CUDA-enabled wheel.
No binary checkpoint was fetched to inspect its contents.

Appropriate fallback policies are explicit configuration or narrowly tested
schema/API handling. Network, missing-file, malformed-configuration or arbitrary
ValueError exceptions should retain their cause; retrying another Auto class
after these errors is not evidence of compatibility. A tensor/tuple/hidden-state
pooling alternative must be tested for its own mask/rank/feature semantics.

## Tiny local architecture check: actual commands and results

The active local installation was Transformers **4.48.3**, below the project's
declared 4.49 floor, and PyTorch **2.8.0+cpu**. The check below deliberately uses
tiny real Transformers architecture classes with random weights. It isolates
the output/weight-loading interfaces and is **not pretrained validation** or a
claim that the declared supported version matrix has been executed.

Run from the repository root in PowerShell:

```powershell
@'
from pathlib import Path
import tempfile
import torch
import transformers
from transformers import AutoModel, DebertaV2Config, SiglipConfig, SiglipModel, SiglipVisionModel

torch.manual_seed(1729)
torch.set_num_threads(1)
text_cfg=DebertaV2Config(vocab_size=32,hidden_size=16,num_hidden_layers=1,
    num_attention_heads=2,intermediate_size=32,max_position_embeddings=16,
    relative_attention=False)
text=AutoModel.from_config(text_cfg)
text.train()
ids=torch.tensor([[2,3,4,0],[2,5,6,7]])
mask=ids.ne(0).long()
text_out=text(input_ids=ids,attention_mask=mask,return_dict=True)
assert text_out.last_hidden_state.shape==(2,4,16)
assert getattr(text_out,'pooler_output',None) is None
text_out.last_hidden_state.square().mean().backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all()
           for p in text.parameters() if p.requires_grad)
print('Transformers:',transformers.__version__)
print('Tiny DebertaV2 AutoModel output keys:',list(text_out.keys()),
      'shape:',tuple(text_out.last_hidden_state.shape),'backward PASS')

cfg=SiglipConfig(
    text_config={'vocab_size':32,'hidden_size':16,'intermediate_size':32,
                 'num_hidden_layers':1,'num_attention_heads':2,
                 'max_position_embeddings':8},
    vision_config={'hidden_size':16,'intermediate_size':32,'num_hidden_layers':1,
                   'num_attention_heads':2,'image_size':16,'patch_size':8})
full=SiglipModel(cfg).eval()
pixels=torch.randn(2,3,16,16)
with tempfile.TemporaryDirectory(prefix='.encoder-source-',dir=Path.cwd()) as tmp:
    full.save_pretrained(tmp)
    vision,info=SiglipVisionModel.from_pretrained(tmp,config=cfg.vision_config,
        output_loading_info=True,local_files_only=True)
    assert not info['missing_keys'],info
    assert not info['mismatched_keys'],info
    vision.eval()
    expected=full.vision_model(pixel_values=pixels,return_dict=True).pooler_output
    out=vision(pixel_values=pixels,return_dict=True)
    torch.testing.assert_close(expected,out.pooler_output,rtol=0,atol=0)
    assert out.pooler_output.shape==(2,16)
    vision.train()
    loss=vision(pixel_values=pixels,return_dict=True).pooler_output.square().mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in vision.parameters() if p.requires_grad)
    print('Tiny SiglipVisionModel output keys:',list(out.keys()),
          'pooled:',tuple(out.pooler_output.shape),'backward PASS')
    print('Vision-only local full-checkpoint extraction: missing',
          len(info['missing_keys']),'mismatched',len(info['mismatched_keys']),
          'unexpected',len(info['unexpected_keys']),'exact feature equality PASS')
print('Tiny randomly initialized architecture validation only; no real pretrained validation or downloads')
'@ | python -B -
```

Actual output:

```text
Transformers: 4.48.3
Tiny DebertaV2 AutoModel output keys: ['last_hidden_state'] shape: (2, 4, 16) backward PASS
Tiny SiglipVisionModel output keys: ['last_hidden_state', 'pooler_output'] pooled: (2, 16) backward PASS
Vision-only local full-checkpoint extraction: missing 0 mismatched 0 unexpected 24 exact feature equality PASS
Tiny randomly initialized architecture validation only; no real pretrained validation or downloads
```

The 24 unused keys are full-model text/logit parameters; the vision-only module
had no missing or mismatched parameters and exactly matched the saved vision
tower. This proves the tiny local extraction path, not the real checkpoint's
weight integrity. Temporary local checkpoint files were removed automatically.
The exact unused set was additionally checked by comparing the two tiny
architectures' state dictionaries: it consisted only of `logit_bias`,
`logit_scale` and keys under `text_model.`. Examples include
`text_model.embeddings.token_embedding.weight`,
`text_model.encoder.layers.0.self_attn.k_proj.weight` and
`text_model.head.weight`; unexplained missing/unused vision keys must not be
silently permitted by production loading checks.

## Blackwell deployment boundary

The official [PyTorch 2.7 announcement](https://pytorch.org/blog/pytorch-2-7/)
announces Blackwell support and CUDA 12.8 pre-built wheels for Linux x86/arm64.
This is a deployment starting point, not a guarantee that any package whose
version number is at least 2.7 contains the required CUDA kernels. CPU wheels
remain CPU wheels, and different CUDA wheel variants support different targets.

The [NVIDIA Blackwell compatibility guide](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html)
requires either compatible native cubins or forward-compatible PTX for kernel
launch. Therefore absence of an exact architecture string in
`torch.cuda.get_arch_list()` alone does not prove incompatibility: compatible
PTX may be available. Architecture-specific PTX has additional restrictions.

Before deployment, record the actual GPU capability, driver, CUDA-enabled Torch
build, compiled architecture list and BF16 support, and execute/synchronize tiny
CUDA allocation and matrix operations. Then run the two-example encoder smoke
and record peak allocated VRAM. Driver-reported CUDA capability does not replace
`torch.version.cuda` or execution tests. No Blackwell, CUDA, BF16 or peak-VRAM
test was possible in this source audit's CPU-only environment.
