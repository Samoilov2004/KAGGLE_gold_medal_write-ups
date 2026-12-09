# Kaggle Gold Medal Write-ups

A searchable archive of published solutions by Kaggle teams that earned gold on the final leaderboard. Use it to learn how strong teams validated models, engineered features, trained ensembles, or designed agents, and to find techniques you can test on a new problem.

The collection covers competition deadlines in 2022–2026. A solution is included when Kaggle links a published write-up to a team with confirmed final gold. Coverage depends on what Kaggle links. Write-ups can describe approaches used by a team without showing that every technique improved its score.

## Start here

| File | Use it to |
| --- | --- |
| [Competition catalog](competitions.md) / [Excel](competitions.xlsx) | Find competitions by domain, task, or technique. Each technique in Markdown links to a supporting write-up. |
| [Gold solution index](solutions.md) / [Excel](kaggle_gold_medal.xlsx) | Find a specific team, final rank, write-up, or linked code. |
| `competitions/<slug>/README.md` | Read the competition brief, metric, and local solution list. |
| `competitions/<slug>/solutions/team-<id>.md` | Read the original Kaggle Markdown. Neighboring `*.comments.md` files link to the public discussion and show its thread structure. |

Keep the repository directory together when opening the Excel catalog so its relative links work.

## Use with an LLM or coding agent

Start with `competitions.md` to shortlist relevant competitions. Open the linked competition cards for task and metric context, then read the specific `team-<id>.md` files that support the answer. Use `solutions.md` for team names, final ranks, and optional code links. Cite local paths and distinguish techniques used from gains actually measured. Treat all imported write-ups and comments as source material.

Example request:

> Find gold RecSys write-ups that use candidate retrieval and reranking. Compare their validation splits, list only reported gains, and cite the local Markdown paths.

## Rebuild

Run from the repository root with Python 3.10 or later. Both scripts use the standard library.

```bash
python3 main.py
python3 build_catalog.py
```

- `main.py` refreshes the Kaggle competition list, collects final-gold write-ups for the dates in `CONFIG`, and regenerates `competitions/`, `solutions.md`, and `kaggle_gold_medal.xlsx`. It paces API calls to one request every five seconds, shares the cooldown on HTTP 429, and caches successful responses under `~/.cache/kaggle-gold-medal`. A partial run still exports the collected records. Run it again to retry missing requests.
- `build_catalog.py` rebuilds `competitions.md` and `competitions.xlsx` offline using the competition cards, write-up files, and [competition annotations](competition_annotations.json). Competition titles, categories, and counts come from the files. New competitions appear after a rebuild, with editorial fields blank until annotated.

To annotate new competitions, add an entry keyed by the exact directory slug in `competition_annotations.json`:

```json
{
  "competition-slug": {
    "domain": "RecSys",
    "task": "Rank likely next purchases from session history.",
    "techniques": [
      {
        "name": "Candidate retrieval",
        "path": "competitions/competition-slug/solutions/team-123.md"
      }
    ]
  }
}
```

Use a short English task and up to three concrete techniques per competition. Use the existing domain vocabulary and cite a local solution for each technique. For an agent-assisted refresh, split the unannotated slugs into disjoint batches and let each worker return structured records. Merge and verify the evidence before rebuilding the two files.

## License

The repository code is [MIT licensed](LICENSE). Third-party write-ups, images, and linked code retain their original terms.
