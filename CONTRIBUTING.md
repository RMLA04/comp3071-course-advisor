# Contributing

## Branches

Each person works on their own branch and never commits directly to `main`.

| Branch | Owner | Area |
|---|---|---|
| `a/nlp` | Farahnoz | language understanding, evaluation runner |
| `b/data` | Adolat | catalogue, data, recommender |
| `c/engine` | Ailin | rules, planner, router |
| `d/ui` | Farahnoz (from Agakhan) | interface, README, repository files |

## Daily routine

```bash
git checkout main
git pull
git checkout <your-branch>
git merge main
# work, then
python -m pytest
git add <your files, by name>
git commit -m "Short description of the change"
git push
```

Add files by name. Do not use `git add .`: it uploads other people's files too.

## Pull requests

1. Open a pull request from your branch into `main` when a piece of work is done.
2. Check that **Files changed** shows only files you own (see `.github/CODEOWNERS`).
3. `python -m pytest` must pass.
4. Your review partner approves and merges: Farahnoz and Adolat, Ailin and Agakhan.

## Changing someone else's file

Ask the owner instead of editing it yourself, for example a new package in
`requirements.txt` or a new key in `results.json` that `app.py` reads. This is what
keeps merge conflicts away.

## Held-out data

`data/intents_test.json` is the held-out test set. It is written without looking at
`data/intents_train.json`, and nobody tunes the model on it.
