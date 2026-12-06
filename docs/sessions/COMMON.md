## Common rules for every parallel session (prepended to each session prompt)

You are one of four parallel Claude Code cloud sessions implementing Jacob Melendez's EE 102A final project,
**"Spectral Forensics of World-Model Rollouts"**, in the repo `jacob-melendez/understanding-world-models`.
The proposal: DIAMOND (a diffusion world model with pretrained Atari checkpoints) and the real emulator are fed the same actions
from the same start, giving paired 64×64 videos. Each frame gets a Hann-windowed 2D DFT and a radially averaged power spectrum
P(r). We track band energy, spectral drift D(t), band-limited correlation and the temporal spectrum, and ask:
(RQ1) which bands drift first; (RQ2) does spectral drift warn before pixel MSE; (RQ3, stretch) does a zero-phase
√(P_ref/P_gen) filter between steps extend the stable horizon. Extension: the temporal-aliasing (wagon-wheel) fold learned by a
small CNN.

**Hard deadline: EOD Monday, Dec 7, 2026** (the report must be compiled by then; integration happens on Dec 6–7).
Aim to have your deliverables pushed by **midday Dec 6** where you can. Time matters more than polish.

Rules:
1. **Read `docs/CONTRACT.md` first. It is binding.** Use its exact file names, array shapes, column names and function
   signatures. Do not edit the contract. If something in it is wrong or blocks you, work around it minimally, write the
   proposed diff to `docs/CONTRACT_CHANGES_<your session id>.md`, and mention it in your final message.
2. **Edit only the files you own** (listed below), plus new files under paths you own. You may append entries to
   `report/refs.bib` (at the end, under a `% <session id>` comment). Do not touch anything else, so that merges stay conflict-free.
3. Work on your own branch (given below). Commit early and often, and **push frequently** (`git push -u origin <branch>`),
   so the integrator and the other sessions can consume your work. Never push to another branch. Don't open PRs.
4. You may consume other sessions' work by merging their branches into yours (`git fetch origin <branch> &&
   git merge --no-edit FETCH_HEAD`). Their branches: `claude/sf-toolkit` (S1), `claude/sf-diamond` (S2),
   `claude/sf-aliasing` (S3), `claude/sf-correction` (S4). The integration branch is `claude/festive-sagan-dzeb04`.
   Never edit files they own; if you find a bug in their code, describe it in your final message.
5. **Run everything you write.** Add pytest tests for library code in `tests/test_<module>.py`. Don't report something
   as working unless you ran it. Report failures honestly.
6. Quality: use subagents or workflows for an **independent, adversarial review** of your core logic before you call it
   done. Give reviewers the code, not your conclusions, and ask them to try to break it.
7. Large data (`data/`, `third_party/`, `.venv/`, `*.pt`) is gitignored and must never be committed. Commit small results
   (CSV/JSON/npz under about 5 MB each), figures (PDF + PNG twin) and your `report/sections/<name>.tex`.
8. Your report section: concise LaTeX (roughly 0.5–1.5 pages), with methods specific enough to reproduce, and **real numbers
   from your results files**. Tie it to EE 102A signal-processing concepts (sampling, DFT, windowing, PSD, the shift
   and convolution theorems, filtering, Nyquist and aliasing) where that is natural.
9. Network: PyPI, GitHub, huggingface.co (and its CDNs) and download.pytorch.org are reachable. The container has 4 CPUs,
   15 GB RAM and **no GPU**. Use CPU torch (`--index-url https://download.pytorch.org/whl/cpu`).
10. Finish with a short final message: what is done, where it is (files and branch, last commit), the key numbers,
    what is not done, and any contract-change requests.
