# License Clearing

Checked on 2026-04-13.

This document is a practical redistribution checklist for this easy-install repository. It is not legal advice.

## Distribution Scope

This repository is intended to distribute only:

- Source code derived from `Aratako/Irodori-TTS`
- Local launcher and bootstrap scripts
- Documentation and notices

This repository must not distribute:

- Model checkpoints or codec weights
- Hugging Face cache directories
- Generated WAV files
- Private datasets or training artifacts

## License Review

| Item | Source | License / Terms Observed | Included in this repo? | Clearing status |
| --- | --- | --- | --- | --- |
| Irodori-TTS source code | <https://github.com/Aratako/Irodori-TTS> | MIT | Yes | OK, keep MIT license notice |
| VoiceDesign checkpoint | <https://huggingface.co/Aratako/Irodori-TTS-500M-v2-VoiceDesign> | MIT, plus ethical restrictions in model card | No, runtime download only | OK if not bundled and restrictions are documented |
| Semantic-DACVAE-Japanese-32dim codec weights | <https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim> | MIT | No, runtime download only | OK if not bundled |
| Sarashina2.2 tokenizer/model files | <https://huggingface.co/sbintuitions/sarashina2.2-0.5b> | MIT | No, runtime download only | OK if not bundled |
| `facebookresearch/dacvae` package source | <https://github.com/facebookresearch/dacvae> | Apache-2.0 | No vendored copy; installed during setup | OK, notice provided |

## Ethical Restrictions to Preserve

The VoiceDesign model card includes ethical restrictions. This easy-install repo should preserve the same intent:

- Do not intentionally generate voices impersonating real-world individuals without explicit consent.
- Do not generate synthetic speech intended to mislead others or spread misinformation.
- Users are responsible for complying with applicable laws and platform rules.
- Generated speech should be disclosed as synthetic where context reasonably requires disclosure.

## Practical Checks Before Push

Run:

```bash
./scripts/check-distributable.sh
```

Expected result:

```text
Distribution check passed.
No model or codec weight files were found in the publishable tree.
```

## Conclusion

The source-only easy-install repository is acceptable to publish under the current review if:

- `LICENSE`, `THIRD_PARTY_NOTICES.md`, and this file are kept in the repository.
- Model and codec assets remain runtime downloads from their official Hugging Face repositories.
- No generated audio, checkpoints, codec weights, local caches, or datasets are committed.
- The ethical-use restrictions above remain visible to users.
