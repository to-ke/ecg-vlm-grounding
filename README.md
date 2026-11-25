# ecg-vlm-grounding

Perception-targeted fine-tuning of open VLMs for ECG image interpretation. The proposal is `CPH100 Final Proj Proposal.md`.

## Layout and ownership

Each top-level folder has one owner. If you edit only your own folders, two people can work on `main` with few merge conflicts.

| Path | Owner | Contents |
|------|-------|----------|
| `contract/` | Data prep, read by both | The sample format spec, JSON schema, and example samples. This is the interface between the two halves. |
| `ecgdata/` | Data prep | Python package for loading, labelling, rendering, and generating samples, plus its tests, notebooks, and `requirements.txt`. |
| `ecgtrain/` | Training/eval | Python package for training, inference, and scoring, plus its tests, notebooks, and `requirements.txt`. |
| `plans/` | Both | One plan file per person. Do not edit the other person's plan. |
| `openspec/` | Both | One folder per change, so changes never collide. See the naming rule below. |
| `data/` | Nobody (git-ignored) | Generated datasets, renders, and caches. Keep them local or on Google Drive. |

## Rules for working on `main`

1. Edit only folders you own. If you need something in the other person's folder, ask for it.
2. Treat `contract/` as an API. Only data prep edits it. Any change to the sample format bumps `contract_version` in `contract/SPEC.md`, and the commit message starts with `contract:` so the other person notices it in `git log`.
3. Add dependencies to your own `requirements.txt` (`ecgdata/` or `ecgtrain/`), never to a shared root file.
4. Commit small, push often, and pull with `git pull --rebase` so history stays a straight line.
5. Keep notebooks inside your own folder: `ecgdata/notebooks/` or `ecgtrain/notebooks/`.
6. OpenSpec spec names start with the owner's prefix, `data-` or `train-`. Two archived changes then never write the same `openspec/specs/<name>/spec.md`.

Root files (`README.md`, `.gitignore`, `.gitattributes`, `openspec/config.yaml`) are shared. Change them rarely, and in a commit of their own.
