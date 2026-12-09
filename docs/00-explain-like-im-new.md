# 00 - Explain Like I'm New

Purpose: explain what the Interpretable Regulatory Genomics project does, why it matters and how the pieces fit together, without assuming any biology background.

## Contents

1. [What problem are we solving?](#1-what-problem-are-we-solving)
2. [A simple analogy](#2-a-simple-analogy)
3. [What does the model receive?](#3-what-does-the-model-receive)
4. [What does the model predict?](#4-what-does-the-model-predict)
5. [Why is this important?](#5-why-is-this-important)
6. [How does this repository approach the problem?](#6-how-does-this-repository-approach-the-problem)
7. [Repository learning path](#7-repository-learning-path)
8. [Do I need a biology background?](#8-do-i-need-a-biology-background)
9. [Key takeaways](#key-takeaways)

---

## 1. What Problem Are We Solving?

Imagine a book with **3 billion letters**.

That book is the **human genome (DNA)**.

Only a very small portion of those letters directly contains instructions for building proteins.

The rest may look unimportant at first, but hidden within it are short regions that act like **control switches**.

These switches decide:
- When a gene should turn **ON**
- When a gene should turn **OFF**
- How strongly a gene should be expressed

Our project trains machine learning models that examine a short DNA sequence and answer one question:

**"Is this DNA sequence a regulatory switch, or is it simply ordinary background DNA?"**

In practice the "switches" are candidate cis-regulatory elements (cCREs) catalogued by the ENCODE project. The project also asks a harder follow-up question: when a model gets the answer right, is it reading regulatory patterns, or only simple properties of the sequence such as its GC content?

---

## 2. A Simple Analogy

Imagine standing in front of a **very long wall** covered completely with wallpaper.

Hidden behind the wallpaper are a few **light switches**.

From the outside, every part of the wall looks almost identical.

Your task is to walk along the wall and identify where the hidden switches are located without removing the wallpaper.

This is what our models try to do.

| Real World | Our Project |
| :--- | :--- |
| Wall | DNA |
| Hidden light switches | Regulatory DNA elements |
| Person searching | Machine learning model |

Most of the wall is simply wallpaper. Only a few small regions actually hide a switch. Finding those switches is the challenge.

---

## 3. What Does the Model Receive?

The model receives a short DNA sequence (in this project, a window of 1,000 base pairs).

Example:
`ATCGGCTAACGTTAGCG...`

The sequence is a long string made from four letters: **A**, **T**, **C**, **G**.

The model studies the pattern of these letters to determine whether the sequence behaves like a regulatory element.

---

## 4. What Does the Model Predict?

The workflow is conceptually very simple.

```text
DNA Sequence
   │
   ▼
Model analyzes patterns
   │
   ▼
Is this a regulatory switch?
   │
 ┌─┴─┐
 ▼   ▼
Yes  No
```

If the answer is **Yes**, the sequence is likely involved in controlling nearby genes.
If the answer is **No**, the sequence is most likely ordinary background DNA.

---

## 5. Why Is This Important?

Only about **2%** of the human genome directly codes for proteins. The remaining **98%** contains many regions that help control gene activity.

Researchers have discovered that many disease-associated genetic variants occur inside these regulatory regions.

Being able to identify these regions helps scientists better understand diseases such as:
- Cancer
- Diabetes
- Heart disease
- Neurological disorders

Instead of manually examining millions of DNA sequences, a model can prioritise which regions deserve further biological investigation. Its predictions are hypotheses, not proof of biological function.

---

## 6. How Does This Repository Approach the Problem?

Rather than relying on a single model, this repository compares several approaches under controlled conditions:

```text
Baseline models (logistic regression, random forest, XGBoost on k-mer counts)
   │
   ▼
Small deep learning models (two compact CNNs)
```

A third stage, pretrained DNA language models, was planned but is deliberately on hold and has not been started.

The comparison is shortcut-controlled: test sets are matched so that simple composition (GC, CpG, repeat content) scores about chance, and baselines receive the same tuning effort as the CNNs. Many early impressive numbers shrank under these controls, and several early claims were later corrected. Null and negative results are reported as such. The current record is in the [experiment registry](../experiments/REGISTRY.md) (runs 01-33) with write-ups in [docs/results/](results/).

---

## 7. Repository Learning Path

Read the documentation in this order. It moves from simple concepts to technical implementation.

1. **00 - Explain Like I'm New** (this document)
2. [01 - Project Charter](01-project-charter.md)
3. [11 - Glossary and Project Memory](11-glossary-project-memory.md)
4. [12 - Contributor Onboarding](12-contributor-onboarding.md)
5. [06 - Modeling Roadmap](06-modeling-roadmap.md)
6. [Experiment registry](../experiments/REGISTRY.md) and [results write-ups](results/) for what was actually found

Some numbered documents pre-date the current data tables; where they disagree with the registry, the registry wins.

---

## 8. Do I Need a Biology Background?

No.

Many valuable contributions require only software engineering or machine learning experience. You can contribute by:
- Improving documentation
- Fixing bugs
- Writing tests
- Improving Python code
- Building visualization tools
- Improving machine learning models
- Improving data pipelines

If you're comfortable with Python, Git, or machine learning, you already have skills that can help this project.

---

## Key Takeaways

- The project studies **non-coding DNA**.
- Some DNA regions act as **regulatory switches** that control genes.
- The models predict whether a DNA sequence contains one of these switches.
- Several machine learning models are compared under controls that remove simple composition shortcuts.
- Contributors from software engineering, data science and machine learning backgrounds are welcome, even without genomics experience.

---

## Next step

Once you are comfortable with the big picture, continue with the [Project Charter](01-project-charter.md) for the technical goals, then see [CONTRIBUTING.md](../CONTRIBUTING.md) to start contributing.
