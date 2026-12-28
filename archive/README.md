# Reproduction archive

[Open the complete snapshot](https://github.com/nzt1005/quantum-transformer-resource-estimation_v2/tree/65f7759f210a11974b87adb2e3608383ee7e695a) · [GPT-2 study](../gpt2/README.md)

The links below pin a single Git revision. Each directory opens with its original paths, so the scripts, manuscript references and data remain consistent.

| Folder | Contents |
|---|---|
| [data/](https://github.com/nzt1005/quantum-transformer-resource-estimation_v2/tree/65f7759f210a11974b87adb2e3608383ee7e695a/data) | CPU measurements, trial logs and resource estimates |
| [latex/](https://github.com/nzt1005/quantum-transformer-resource-estimation_v2/tree/65f7759f210a11974b87adb2e3608383ee7e695a/latex) | Manuscript source and two PDF figures |
| [outputs/](https://github.com/nzt1005/quantum-transformer-resource-estimation_v2/tree/65f7759f210a11974b87adb2e3608383ee7e695a/outputs) | Tables, summaries and plots |
| [synthetic/](https://github.com/nzt1005/quantum-transformer-resource-estimation_v2/tree/65f7759f210a11974b87adb2e3608383ee7e695a/synthetic) | Synthetic decoder, validation code and reproduction instructions |

To work with all four folders locally, run this command from a full clone. It checks out the snapshot in a separate directory and leaves the current working tree unchanged.

```bash
git worktree add --detach ../qre-snapshot 65f7759f210a11974b87adb2e3608383ee7e695a
```

Follow `synthetic/README.md` in that directory using its own `requirements.txt`. All dependencies for the GPT-2 analysis live on the main branch.
