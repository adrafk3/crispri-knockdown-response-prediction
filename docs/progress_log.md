# Progress log

One line per piece of work: date (time), step / piece, outcome. Details in `docs/report_notes.md`.

- 2026-12-07 (10:32): step 3e piece 0: code (`mlp_recipe.py`: `3e_wd`, `3e_donordrop`, `retest-change`, parameterised `final`), pre-registration in `docs/report_notes.md`, row 3e amended (skip rule, plumbing checks). No runs yet.
- 2026-12-07 (13:01): step 3e (1) width × wd grid: not kept. Plumbing passed (bit-identical); best h2048 wd0.3 w51-60 +0.0014 ± 0.0010 (K1 +0.2 SE, K2 +1.4 SE fail, K3 ok); wd 1/3 worse at 3 seeds; M* unchanged → (2) runs.
- 2026-12-07 (13:52): step 3e (2) donor dropout p 0.3: not kept. Plumbing passed (seeds 8245/1/2 bit-identical to 3d); seeds 3–9 +0.0016 ± 0.0012 (+1.3 SE), rep0 +0.0011, rep1 +0.0021; 3-seed side +0.0034.
- 2026-12-07 (13:52): step 3e final: nothing kept, so no new network; final network stays a3_mlp_3d_avg10 (CV 0.6562). Step 3e closed; next 3c.
- 2026-12-07 (15:05): step 3f piece 0 / 3c / final blend: pre-registration in `docs/report_notes.md` (3f post-hoc ensemble, not pre-registered by origin; 3c grid of 567 distinct settings; final-blend criteria), strategy rows 3f + 3c amended. No runs yet.
- 2026-12-07 (15:24): step 3f piece 1: ensemble mlp_ens_3d_dd built (net +0.0030 ± 0.0006 vs a3_mlp_3d_avg10; blend 0.6632, +0.0017 ± 0.0004 vs incumbent, all 3 criteria met) but the reviewer reproduction check failed (0.6632 / +0.0017 vs 0.6634 / +0.0019, tol 1e-4) → pre-registered stop; 3c parts grid ready, select not run. Waiting for user.
- 2026-12-07 (15:49): step 3f kept (user decision: the reproduction gap was the reviewer's own gene groups, seed 777); mlp_ens_3d_dd logged; next: 20-seed control, 3c select.
- 2026-12-07 (15:49): step 3c: not kept (cross-fitted +0.0003 ± 0.0002, K1 +0.3 SE, rep1 −0.0001); sub 2 unchanged. Final blend blend_sub2_mlpens CV 0.6632, +0.0017 ± 0.0004 vs incumbent, all criteria met → submissions/submission_5.csv written (not uploaded). 20-seed control running.
- 2026-12-07 (16:30): step 3f 20-seed control: ensemble − M*_avg20 +0.0022 ± 0.0006 (network), blend +0.0015 ± 0.0005; 10→20 seeds only +0.0008 / +0.0002 → the gain is recipe diversity. Approach/Originality updated. Step 3 closed.
