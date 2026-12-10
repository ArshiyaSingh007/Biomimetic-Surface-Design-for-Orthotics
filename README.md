# 🦶 Biomimetic Surface Design for Orthotics

### Nature-inspired textures that drain sweat from a silicone toe separator without losing its grip, designed with physics-informed neural networks (PINNs)

**Arshiya Singh** (ME23B159) · Guide: **Prof. R. Gnanamoorthy** · Department of Mechanical Engineering, IIT Madras · *IndiaTrib-2026*

![Title](readme_figures/slide_01_title.jpg)

| 💧 **−91%** | ✋ **0.60** | ✅ **r = 0.96** | 🧮 **0.001%** |
|:---:|:---:|:---:|:---:|
| sweat retained vs flat silicone | friction coefficient, same as flat | PINN vs Abaqus pressure-map match | sweat solver error vs exact fin solution |

---

## 1 · The problem

> Toe separators ease bunions and overlapping toes, but silicone traps sweat. The skin stays damp and sore, and sweat was the **2nd most common reason patients abandoned them** (Illgner et al. 2014).

![The problem](readme_figures/slide_02_problem.jpg)

**The question:** can a surface texture move sweat out of the skin–silicone contact *without* losing the grip that keeps the separator in place?

---

## 2 · The approach

Six textures inspired by nature, each simulated in a 3D PINN contact model with a thin-film sweat model coupled to it.

![Six textures](readme_figures/six_textures.png)

| 🌵 Cactus slots | 🫧 Absorbent channels | 🐸 Tree-frog pillars | 🕸️ Open lattice | 🐍 Snake scales | 🪲 Beetle bumps |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **best** | runner-up | limited | limited | limited | limited |

### The test

Every design gets the same load case: the toe squeezes the separator's waist by 1 mm, then slides 1 mm along it, with the same materials and the same friction coefficient (0.6). That way the designs can be compared fairly.

![Test set-up](readme_figures/slide_08_test_setup.jpg)

### How the PINN works

There is no mesh. A neural network predicts the displacement field, and training minimises the physics: Neo-Hookean strain energy + contact penalty + frictional work.

![PINN workflow](readme_figures/slide_07_pinn_workflow.jpg)

---

## 3 · The journey: Stages 0 → 4

![Stages](readme_figures/slide_09_stages.jpg)

| Stage | What happened | Outcome |
|---|---|---|
| **0** | Plain silicone baseline | Contact model reaches the input friction (0.59 vs 0.60) |
| **1** | Four textures, each with its own control | Controls disagreed 17× in pressure, so all designs moved to one shared baseline |
| **2** | All textures on the shared baseline | 🌵 Cactus slots: **−55% sweat** with the smallest pressure cost |
| **3** | PINN rebuilt to match the Abaqus run | Matches: 34 vs 31 kPa mean pressure, **r = 0.96** |
| **4** | Deeper into the cactus family | 🏆 **Continuous channels: −91% sweat**, same grip |

---

## 4 · Results

### Stage 2: cactus slots win the screening

![All designs](readme_figures/slide_13_all_designs.jpg)

### Stage 4: three ways to arrange the slots

![Cactus family](readme_figures/cactus_family.png)

![Stage 4 designs](readme_figures/slide_14_stage4_designs.jpg)

### 💧 Where the sweat sits

Separate slots still leave sweat stranded on the solid strips between them. Continuous channels give it a straight path out to the open edge of the contact.

![Sweat maps](readme_figures/sweat_maps_flat_A_B_C.png)

| Design | Sweat retained | Grip μ | Pressure (p99) vs flat |
|---|:---:|:---:|:---:|
| Flat silicone | 100% | 0.60 | 1.0× |
| Separate slots *(first design)* | 45% | 0.60 | 2.3× |
| **Continuous channels** 🏆 | **9%** | **0.60** | **2.5×** |
| Slots turned to the slide | 45% | 0.59 | 2.8× |

![Winner](readme_figures/slide_15_winner.jpg)

---

## 5 · Validation

### ✅ Contact and friction: PINN vs Abaqus

![PINN vs Abaqus](readme_figures/pinn_vs_abaqus_maps.png)

![Abaqus match](readme_figures/slide_11_abaqus_match.jpg)

### ✅ Sweat model: verified against fin theory

The sweat film obeys a fin-type equation:

$$\nabla\cdot\big(M(h)\,\nabla w\big) - k(h)\,w + S = 0,\qquad M(h) = D_0\,(h/h_{ref})^3 + D_f$$

*w* = sweat held · *S* = sweat production · *k* = evaporation · *M* = flow through the gap *h* · *w* = 0 at the open edges

![Sweat model](readme_figures/slide_16_sweat_model.jpg)

![Sweat model checks](readme_figures/sweat_model_checks.png)

| Check | Result |
|---|---|
| Exact fin solution (uniform gap) | **0.001%** error, 2nd-order convergence |
| Mass balance | closes to 1e-12; 95–99% drains at the edges |
| Grid refinement (4× finer cells) | < 0.15% change |
| Sweat rate ×0.02 to ×3 | no effect on any % (the model is linear) |
| 300 random sets of the assumed constants | channels best in **300 / 300**; reduction 36–98% (median 87%) |

> ⚠️ **Honest caveat:** the fin equation is a *verification* test (the equations are solved correctly). It is not *physical validation*. The ranking is robust, but the size of the gain still needs an experiment.

---

## 6 · Next steps 🔬

![Future work](readme_figures/slide_18_future_work.jpg)

1. **Fabricate**: SLA-printed mould, medical-grade platinum-cure silicone, 0.23 × 0.25 mm channels open to the contact edges.
2. **Bench test**: measure wet friction and sweat clearance on human skin.
3. **Close the loop**: feed the measurements back into the sweat model constants.

---

## 🗂️ What's in this folder

```
ToeSeparator_Biomimetic_PINN/
├── 00_early_1d_prototype/              1D friction + moisture PINN proof of concept
├── stage0_plain_silicone_baseline/
│   ├── v1_first_baseline/              first 3D deep-energy PINN of plain silicone
│   └── v2_shared_baseline/             shared baseline used by every later stage + slide sweep
├── stage1_texture_screening/           cactus, snake, beetle, lattice (each with its own control)
├── stage2_shared_baseline_screening/   cactus, lattice, tree-frog pillars + absorbent (one control)
├── stage3_abaqus_validation/
│   ├── first_abaqus_run/               parser for the Abaqus contact reports
│   └── abaqus_matched_pinn/            PINN rebuilt to the Abaqus set-up, evaluation, comparison plots
├── stage4_cactus_channel_family/       separate slots vs continuous channels vs turned slots (+ saved runs)
├── sweat_model_verification/           fin-solution, mass-balance, grid, sweat-rate and Monte Carlo checks
├── figures_and_presentation/           texture renders, deck/poster figure scripts, deck builder (pptxgenjs)
└── readme_figures/                     images used in this README
```

### Key scripts

| Script | What it does |
|---|---|
| `stage0_.../v2_shared_baseline/baseline_pinn_model.py` | Deep-energy PINN: Neo-Hookean bodies, penalty contact, Coulomb friction |
| `stage2_.../cactus_slots/cactus_slots_pinn_v2.py` | Periodic patch of cactus slots, PINN mechanics |
| `stage2_.../cactus_slots/sweat_film_fv.py` | Finite-volume thin-film sweat solver |
| `stage3_.../abaqus_matched_pinn/train_abaqus_matched_pinn.py` | Train the PINN on the Abaqus geometry and load path |
| `stage3_.../abaqus_matched_pinn/plot_pinn_vs_abaqus.py` | Side-by-side contact-pressure maps |
| `stage4_.../run_channel_design.py` | Run `flat`, `A` (slots), `B` (channels) or `C` (turned) |
| `stage4_.../compare_channel_designs.py` | Comparison table + sweat and pressure maps |
| `sweat_model_verification/run_sweat_model_checks.py` | All five sweat-model checks (≈3 min on 2 cores) |
| `figures_and_presentation/render_textured_separators.py` | 3D renders of the separator with each texture |

### ▶️ Run it

```bash
pip install -r requirements.txt

# Stage 4: the winning design study (writes to runs/; saved runs are already included)
cd stage4_cactus_channel_family
bash run_all_designs.sh              # flat + A + B + C, then the comparison
python compare_channel_designs.py runs

# Sweat-model checks (uses the saved Stage 4 runs)
cd ../sweat_model_verification
python run_sweat_model_checks.py && python plot_sweat_checks.py
```

Everything ran on **2 CPU cores, no GPU**. Stage 4 and the sweat checks run straight from this folder and reproduce the reported numbers exactly. Scripts from earlier stages still have output folders hard-coded from the original working directories (`/mnt/project-files/...`, `/home/claude/...`). Change those before you run them.

### ⚠️ Caveats

- PINN results come from one or two seeds. Trust integrated quantities and trends, not pointwise peaks.
- The texture studies model small periodic patches of the contact. The sweat model is geometry-based with no capillary term, so treat sweat numbers as **rankings**.
- Whether sweat makes silicone on real skin grippier or more slippery is unresolved in the literature, so the wet friction ranking needs a bench test.

---

## 📚 References

1. Illgner et al., *J Am Podiatr Med Assoc* 104(1):30–33, 2014
2. Ju et al., *Nat Commun* 3:1247, 2012
3. Federle et al., *J R Soc Interface* 3:689–697, 2006
4. Parker & Lawrence, *Nature* 414:33–34, 2001
5. Zhang & Mak, *Prosthet Orthot Int* 23(2):135–141, 1999
