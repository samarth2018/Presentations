# Progressive Distillation for Few-Step Diffusion

## Overview

We start with a **teacher diffusion model** trained using SRM that requires **1000 sampling steps**.

Our goal is to train a **student model** that can generate samples in **fewer steps**, using **progressive distillation**.

---

## Key Idea

Instead of directly learning a fast sampler, we:

> Train a student to **mimic multiple teacher steps with a single step**

This is done iteratively, halving the number of steps each round.

---

## Notation

- \( x \sim \mathcal{D} \): data sample  
- \( \varepsilon \sim \mathcal{N}(0, I) \): noise  
- \( z_t = (1 - t)x + t\varepsilon \): noisy input  
- \( u_\theta(z_t, t) \): predicted velocity  
- \( N \): number of sampling steps  

---

## Training Procedure (One Round)

At each round, the student learns to reduce steps from \( N \to N/2 \).

### 1. Sample time step

\[
i \sim \text{Uniform} \{1, ..., N\}
\]

\[
t = \frac{i}{N}, \quad t' = \frac{i-1}{N}, \quad t_{\text{mid}} = \frac{t + t'}{2}
\]

---

### 2. Generate noisy input

\[
z_t = (1 - t)x + t\varepsilon
\]

---

### 3. Teacher: two-step prediction

Teacher performs **two small steps**:

\[
z_{\text{mid}} = z_t + (t_{\text{mid}} - t)\, u_{\text{teacher}}(z_t, t)
\]

\[
z_{\text{target}} = z_{\text{mid}} + (t' - t_{\text{mid}})\, u_{\text{teacher}}(z_{\text{mid}}, t_{\text{mid}})
\]

---

### 4. Student: single-step prediction

Student predicts in **one step**:

\[
z_{\text{student}} = z_t + (t' - t)\, u_\theta(z_t, t, t')
\]

---

### 5. Training objective

\[
\mathcal{L} = \| z_{\text{student}} - z_{\text{target}} \|_2^2
\]

---

## Progressive Rounds

After training converges:

- Student becomes the new teacher  
- Number of steps is halved  

\[
N \leftarrow \frac{N}{2}
\]

---

## Step Reduction Schedule

| Round | Teacher Steps | Student Steps |
|------|-------------|--------------|
| 1 | 1000 | 500 |
| 2 | 500 | 250 |
| 3 | 250 | 125 |
| 4 | 125 | 62 |
| 5 | 62 | 31 |
| 6 | 31 | **15** |
| ... | ... | ... |
| 9 | 2 | **1** |

---

## Key Insight

At each round, the student learns:

\[
\text{Two small denoising steps} \;\approx\; \text{One larger step}
\]

This allows us to progressively compress the diffusion process from **1000 steps → few steps → even 1 step**.

---

## Why This Works

- The teacher provides **accurate multi-step targets**
- The student learns **larger step transitions**
- Repeating this process builds a **fast sampler**

---

## Result

After multiple rounds, we obtain a model that:

- Produces high-quality samples  
- Requires significantly fewer steps (e.g., 15 or even 1)  
- Maintains performance close to the original teacher  
