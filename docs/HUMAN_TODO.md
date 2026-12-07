# What needs a human

Everything else in the project is automated and done, or being done in the cloud sessions. These steps need you.
They are in priority order for the Dec 7 deadline. **Only the report is submitted**, so steps 1 and 4 matter most.

## 1. Hand-label the rollout breaks — DONE (all 80 rollouts, Dec 7)
The proposal says: *"For RQ2, I will hand-label the step where each rollout visibly breaks."* The report currently uses
automatic object-tracking labels. Your hand labels become a separate analysis in RQ2, with agreement statistics against
the automatic labels and the early-warning results under your labels.

1. Get the branch:
   ```bash
   git fetch origin claude/festive-sagan-dzeb04 && git checkout claude/festive-sagan-dzeb04 && git pull
   ```
2. Open `labeling/index.html` in a browser by double-clicking it. It works offline, with no server or install.
3. For each rollout in the left-hand list, step through it. The real emulator is on the left and DIAMOND on the right.
   - Find the **first step at which the generated game is clearly no longer the real game**: an object is lost, in a
     clearly wrong place, frozen or duplicated, or the scene has degraded (smeared, faded, gone).
   - Press **B** (*Break at this t*) at that step. If it never breaks, press **N** (*No visible break*). If you can't tell,
     press **U** (*Unsure*).
   - Keys: ←/→ move ±1 step, Shift+←/→ move ±10 steps, Space plays or pauses, `[` and `]` go to the previous and next rollout.
   - Your labels are saved in the browser as you go. The automatic labels appear only after you have labelled a rollout.
   - If you're short on time, label at least 10 rollouts per game. Partial labels still work: unlabelled rollouts are
     left out of the hand-label analysis.
4. Click **Export CSV** and save the file as `labeling/manual_labels.csv`. Then either commit it:
   ```bash
   git add labeling/manual_labels.csv && git commit -m "Hand labels" && git push origin claude/festive-sagan-dzeb04
   ```
   or paste the CSV into the Claude chat.
5. Tell Claude it's done. Claude merges the labels (`scripts/07b_merge_manual_labels.py`), reruns the analysis
   (`scripts/04_figures_core.py`) and updates the report.

## 2. Push the status tag(s)
The cloud environment can push only to its branch, so it can't create tags. To add them:
```bash
git fetch origin claude/festive-sagan-dzeb04
```
```bash
git tag -a v1.0-dec6 da900b5 -F docs/tags/v1.0-dec6.txt
```
```bash
git push origin v1.0-dec6
```
The final version's tag message is `docs/tags/v2.0-dec7.txt`; tag the final commit of the branch the same way
(`git tag -a v2.0-dec7 origin/claude/festive-sagan-dzeb04 -F docs/tags/v2.0-dec7.txt`, then `git push origin v2.0-dec7`). Or create the tags as GitHub Releases in the web UI (Releases → Draft a new release) and paste in the
message text.

## 3. Review and merge the pull request
[PR #1](https://github.com/jacob-melendez/understanding-world-models/pull/1) (`claude/festive-sagan-dzeb04` → `main`)
updates automatically as Claude pushes. Merge it once the final report is in.

## 4. Proofread and submit the report
- The submission is **`report/report-v2.pdf`** (36 pages; final and reviewed). `report/report.pdf` is the earlier
  three-game version, kept only as a fallback.
- Check:
  - the title, your name, the course and the date;
  - any page limit or format rules from the course;
  - that the course-concept mapping reads correctly to you (the report ties each method to a course week);
  - the FreqForcing reference (arXiv:2607.27110, as given in your proposal).
- Submit it before the deadline.

## 5. Share the code (optional)
The code isn't required for submission. The GitHub repository is **private**. If you want to reference it in the
report or share it with course staff, add them under Settings → Collaborators, or make the repository public.
