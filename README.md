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

- x ~ D : data sample  
- ε ~ N(0, I) : noise  
- z<sub>t</sub> = (1 - t)x + tε : noisy input  
- u<sub>θ</sub>(z<sub>t</sub>, t) : predicted velocity  
- N : number of sampling steps  

---

## Training Procedure (One Round)

At each round, the student learns to reduce steps from N → N/2.

### 1. Sample time step

i ~ Uniform {1, ..., N}  

t = i / N  
t' = (i - 1) / N  
t<sub>mid</sub> = (t + t') / 2  

---

### 2. Generate noisy input

z<sub>t</sub> = (1 - t)x + tε  

---

### 3. Teacher: two-step prediction

Teacher performs **two small steps**:

z<sub>mid</sub> = z<sub>t</sub> + (t<sub>mid</sub> - t) · u<sub>teacher</sub>(z<sub>t</sub>, t)  

z<sub>target</sub> = z<sub>mid</sub> + (t' - t<sub>mid</sub>) · u<sub>teacher</sub>(z<sub>mid</sub>, t<sub>mid</sub>)  

---

### 4. Student: single-step prediction

Student predicts in **one step**:

z<sub>student</sub> = z<sub>t</sub> + (t' - t) · u<sub>θ</sub>(z<sub>t</sub>, t, t')  

---

### 5. Training objective

L = || z<sub>student</sub> - z<sub>target</sub> ||²  

---

## Progressive Rounds

After training converges:

- Student becomes the new teacher  
- Number of steps is halved  

N ← N / 2  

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

Two small denoising steps ≈ One larger step  

---

## Why This Works

- The teacher provides accurate multi-step targets  
- The student learns larger step transitions  
- Repeating this process builds a fast sampler  

---

## Result

After multiple rounds, we obtain a model that:

- Produces high-quality samples  
- Requires significantly fewer steps (e.g., 15 or even 1)  
- Maintains performance close to the original teacher  
