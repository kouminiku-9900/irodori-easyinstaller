# Third-Party Notices

This repository is intended to be published as a convenience installer for the modified macOS VoiceDesign workflow.

Last reviewed on 2026-04-13.

## What Is Included

- Modified source code based on `Aratako/Irodori-TTS`
- Launcher scripts and setup scripts for local execution
- Documentation for installation and use

## What Is Not Included

- Model checkpoints such as `model.safetensors`, `.pt`, `.pth`, or `.ckpt`
- Codec weight files
- Hugging Face cache contents
- Generated WAV outputs

## Upstream Code

- Project: `Aratako/Irodori-TTS`
- URL: <https://github.com/Aratako/Irodori-TTS>
- License: MIT

This repository keeps the upstream MIT license and adds local modifications for the macOS VoiceDesign launcher flow.

## Downloaded Model Assets

These assets are downloaded by the user at runtime and are not redistributed in this repository:

- `Aratako/Irodori-TTS-500M-v2-VoiceDesign`
  - URL: <https://huggingface.co/Aratako/Irodori-TTS-500M-v2-VoiceDesign>
  - Model card license: MIT
  - Additional model-card restrictions: no impersonation, no misinformation
- `Aratako/Semantic-DACVAE-Japanese-32dim`
  - URL: <https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim>
  - Model card license: MIT
- `sbintuitions/sarashina2.2-0.5b`
  - URL: <https://huggingface.co/sbintuitions/sarashina2.2-0.5b>
  - Model card license: MIT
  - Used as runtime tokenizer/model assets when required by the checkpoint metadata.

If you redistribute this repository, keep the runtime download behavior intact unless you have separately verified that bundling those assets is permitted.

## Runtime Dependency Fetched During Install

- Project: `facebookresearch/dacvae`
- URL: <https://github.com/facebookresearch/dacvae>
- License: Apache-2.0

The current `pyproject.toml` installs `dacvae` from the upstream Git repository during environment setup.
