This is where I would take the project to the next level.

I would build something substantially more ambitious than an ADMET prediction dashboard:

Molecular Intelligence & Discovery Platform

Recommended flagship project

Phase 1 · Levels 2–3

An AI-powered drug-discovery research platform that takes a library of molecules, evaluates their drug-like properties, predicts ADMET liabilities, assesses structural compatibility with a biological target, measures model uncertainty, and produces an evidence-based shortlist of compounds for experimental investigation.

The central question the software should answer is:

Given 10,000 candidate molecules and a biological target, which compounds are worth spending experimental resources on, why, and how confident are we in those recommendations?

This is a genuinely useful research problem. It also gives you a single product in which all three of your proposed engines have a meaningful purpose.

Choosing the most promising drug candidates from your hit list

torx-software.com

1. What the finished product should do

Imagine a medicinal chemist uploads a compound library and selects a target.

The platform performs three independent but connected investigations:

Engine A — ADMET Trust

P1

Inno-ADMET | DrugFlow Docs

documents.drugflow.com

Predict whether molecules have promising properties, detect potential toxicities, quantify uncertainty and abstain when predictions are unreliable.

Engine B — Scientific Benchmark

P2

Data splitting to avoid information leakage with DataSAIL - PMC

pmc.ncbi.nlm.nih.gov

Establish whether your models genuinely generalize to unfamiliar chemical structures, experimental campaigns and molecular series.

Engine C — Structure-Aware Discovery

P3

Google’s DeepMind did it again, this time through Isomorphic Labs and set to revolutionize pharma | by LucianoSphere (Luciano Abriata, PhD) | Advances in biological science | Feb, 2026 | Medium

medium.com

Combine docking, molecular properties, synthetic accessibility and trustworthy ADMET predictions to prioritize compounds for further experiments.

The important architectural principle: don't allow one engine to hide the weaknesses of another. A favorable docking score must not compensate for a potentially serious toxicity liability, and an uncertain prediction must not be presented as a confident recommendation.

2. How to implement the three engines

Engine A — P1: ADMET Trust Suite

Purpose: Predict drug-like properties and toxicity while being honest about prediction reliability.

I would begin with three endpoint families, not dozens.

The first three prediction tasks

Celltrion | Global Pharmaceutical Company

1. Aqueous solubility

Regression · AqSolDB

Predict how readily a molecule dissolves.

RCSB PDB - 5VA1: Cryo-EM structure of the human ether-a-go-go related K+ channel

2. hERG inhibition

Binary classification · TDC hERG

Estimate potential cardiac safety liability.

Human Liver Microsomes-50 Donors - Creative Bioarray | Creative Bioarray

3. Human liver microsomal clearance

Regression · TDC Clearance_Microsome_AZ / OpenADMET

Estimate how quickly a compound is metabolized by liver microsomes.

These have complementary characteristics: solubility and clearance are regression problems, while hERG is a classification problem.

TDC offers AqSolDB with 9,982 molecules, hERG with 648 molecules and microsomal clearance with 1,102 molecules. The smaller hERG dataset is particularly important to treat cautiously when reporting uncertainty.

TDC+2

A second dataset source: OpenADMET

I would also incorporate the real-world ExpansionRx dataset.

OpenADMET ExpansionRx dataset

It contains 15,226 experimental records covering nine endpoints, including LogD, kinetic solubility, HLM/MLM clearance, Caco-2 permeability and protein binding.

It is especially valuable because the original challenge concerned predicting later-stage compounds using earlier-stage drug-discovery data. Both ML-ready and raw measurement data are available, so you can study handling censored measurements rather than simply discarding them.

Datasets at Hugging Face+1

Your model competition

For each endpoint, train the following candidates:

Model

Representation

Purpose

Random Forest

Morgan fingerprints

Strong classical baseline

LightGBM

RDKit descriptors

Fast tabular baseline

XGBoost

Fingerprints + descriptors

Additional tree-based comparison

Chemprop D-MPNN

Molecular graph

Structure-aware deep learning

Chemprop ensemble

Molecular graph

Ensemble predictions and uncertainty

Main reference: Chemprop.

More importantly, don't choose the winning model using only random-split performance.

A model with excellent random-split performance but poor scaffold-split performance may be memorizing familiar chemical structures.

The trust and abstention system

Your product should produce more than predictions.

For example:

Illustrative compound prediction

Compound ID

CMP-00124

Solubility prediction -4.2 log mol/L

hERG predicted probability 0.18

Clearance prediction 12.5 µL/min/mg

Model reliability

Calibration status

Within validated range

Applicability domain

Moderate similarity

Prediction uncertainty Elevated

Abstain — experimental confirmation recommended

Illustrative values only, not measured experimental results.

Implement:

Temperature scaling for classification probabilities.

Brier score and ECE.

Ensemble disagreement.

Prediction intervals for regression.

Applicability-domain checks.

Risk-coverage curves.

An abstention policy calibrated on validation data.

One technical distinction matters: temperature scaling is appropriate for classification probabilities. For regression, use calibrated prediction intervals, conformal methods or validated ensemble uncertainty rather than applying temperature scaling indiscriminately.

The decision should be based on a defined acceptable error or risk level. Do not automatically send every uncertain result into a positive compound ranking.

Repositories to learn from:

OpenADMET Models

OpenADMET Demos

Chemprop

Netcal

TorchUncertainty

OpenADMET's Anvil system is particularly useful because it already provides YAML-defined, reproducible workflows for data preparation, featurization, LightGBM, Chemprop, training and evaluation. It also demonstrates ensemble training and inference.

OpenADMET Models documentation+2

Engine B — P2: Hard-Split Drug Response Benchmark

Purpose: Establish whether your models can predict genuinely unfamiliar molecules, not just compounds that resemble the training data.

This is potentially one of the most valuable parts of your entire project.

Most educational ML projects stop after obtaining an impressive test score. Yours should investigate when and why the model stops being trustworthy.

Four different generalization challenges

1. Random split

Baseline difficulty

2. Scaffold split

Structural generalization

3. Cluster split

Chemical series generalization

4. Temporal / campaign split

Real-world generalization

Train on earlier experimental campaigns and evaluate on genuinely later compounds, where trustworthy dates or campaign identifiers exist.

TDC already provides random, scaffold, cold-start and combination split methodologies. You can extend this with your own Butina clustering and time-aware split implementations.

TDC+1

Create a real benchmark leaderboard

For every endpoint, record:

Metric

What it tells you

AUROC

Classification discrimination

AUPRC

Performance when positive classes are rare

MAE

Average regression error

Spearman

Whether compounds are ranked correctly

Brier score

Quality of predicted probabilities

ECE

Probability calibration

Bootstrap CI

Statistical uncertainty in the metric

Risk-coverage

Reliability when abstaining on uncertain compounds

Your benchmark should expose the performance difference between random, scaffold, cluster, temporal and external evaluations.

For example, the following is an illustrative result format, not actual experimental data:

Example: performance deterioration under harder splits

Illustrative AUROC for a hERG classifier; actual values must come from your experiments.

The point of the benchmark is not to maximize that first bar. It is to reveal the actual generalization boundary of your system.

An excellent real-world benchmark to study

Study this closely

OpenADMET CYP Challenge Tutorial

This is particularly relevant now.

The 2026 OpenADMET CYP challenge involved:

Four CYP isoforms.

Direct inhibition regression.

Time-dependent inhibition classification.

A structure-prediction track evaluated against 20 novel CYP3A4 cryo-EM complexes.

More than 6,000 submissions.

The data have since been unblinded and released, making this an unusually useful real-world benchmark to analyze.

OpenADMET+2

There is also a particularly important lesson from this competition: the publicly visible leaderboard for time-dependent inhibition was susceptible to overfitting. Some initially leading submissions dropped dramatically when evaluated on the hidden compounds only.

That is exactly the sort of failure your P2 benchmark should be designed to prevent.

OpenADMET

Your additional contribution: create an explicit contamination audit that checks standardized structures, duplicates, scaffold overlap, close analogs, replicate measurements, and possible overlap with pretraining datasets.

Give each benchmark run a reproducible dataset version, split manifest and model configuration.

What about perturbation datasets?

I would include them, but as a separate benchmark family in the platform.

They answer a different scientific question:

What happens to a cell when it is exposed to a particular compound?

Useful resources:

TDC Drug Response — GDSC1 and GDSC2 connect compound SMILES and cancer-cell gene expression to drug sensitivity.

Broad PRISM Repurposing — chemical-perturbation viability measurements across cancer cell lines.

LINCS L1000 — gene-expression responses to chemical and genetic perturbations at different doses, times and cell lines.

TDC documents more than 177,000 drug-cell-line pairs in GDSC1. PRISM's primary screen covered 4,518 compounds and hundreds of cell lines.

TDC+2

Do not combine these measurements into the same leaderboard as hERG, clearance or solubility. They require different inputs, split strategies, labels and evaluation metrics.

I'd make them a separate cell_response module that can become a future expansion.

Engine C — P3: Structure-Aware Filter Cascade

Purpose: Move beyond predicting molecular properties and start evaluating candidate molecules against an actual biological target.

This is where your project becomes a computational discovery platform rather than simply an ADMET predictor.

Dock molecules with confidence - ProteinIQ for molecular docking | ProteinIQ | ProteinIQ

RCSB PDB - 4WKQ: 1.85 angstrom structure of EGFR kinase domain with gefitinib

Network Pharmacology, Molecular Docking and Molecular Dynamics Studies to Predict the Molecular Targets and Mechanisms of Action of Melissa officinalis Phytoconstituents in Type-2 Diabetes Mellitus

11

The actual screening workflow

Suppose a researcher uploads 10,000 candidate molecules.

Your platform should process them through a sequence of increasingly expensive investigations.

Intelligent compound triage

10,000 candidate compounds

SMILES / SDF / CSV upload

Stage 1 — Chemical quality

RDKit standardization, invalid structures, salts, duplicate compounds, physicochemical descriptors.

Stage 2 — ADMET risk assessment

Solubility, hERG, clearance, calibrated predictions, uncertainty and applicability domain.

Stage 3 — Synthetic accessibility

SA score, molecular complexity and configurable medicinal-chemistry filters.

Stage 4 — Molecular docking

AutoDock Vina, binding-pose generation, docking-score analysis and pose validation.

Final compound prioritization

Promising

Advance for further review

Uncertain

Manual or experimental investigation

High liability

Flag for review

Insufficient evidence

Do not rank confidently

The 10,000-to-final-stage sequence is an illustrative screening workflow, not a promise that a particular percentage of compounds will survive.

The GitHub projects to learn from

1. DOCKSTRING — Essential

dockstring/dockstring

Best docking reference

This is particularly interesting because it connects:

RDKit ligand preparation.

AutoDock Vina.

Protein target preparation.

Docking scores.

Molecular datasets.

Docking benchmark tasks.

Its published benchmark work covers more than 260,000 molecules and 58 protein targets, providing an excellent reference for structure-aware ML research.

PubMed Central (PMC)+1

2. AutoDock Vina

ccsb-scripps/AutoDock-Vina

Study:

Docking configurations.

Search algorithms.

Scoring functions.

Python integration.

Batch virtual screening.

This is the actual docking engine you can integrate into your platform.

GitHub

3. PoseBusters

maabuu/posebusters

Extremely useful for validating generated molecular poses.

Study:

Molecular geometry checks.

Steric clashes.

Chemical validity.

Protein-ligand pose plausibility.

A low docking score should not automatically mean a chemically plausible pose. PoseBusters helps expose that problem.

GitHub

4. RDKit Synthetic Accessibility Score

RDKit SA_Score

Study:

Synthetic accessibility scoring.

Molecular complexity.

Fragment contributions.

Important: SA score is a heuristic, not a synthesis route or proof that a compound can be manufactured economically.

GitHub

A critical scientific design decision

Do not simply add:

ADMET score + docking score + SA score = final drug score

These measurements have different meanings and scales.

Instead, I recommend:

Apply transparent, configurable safety and property filters.

Preserve uncertain candidates in an experimental-review category.

Evaluate docking independently using target-specific validation controls.

Validate poses by redocking known crystallographic ligands and checking pose plausibility.

Rank candidates using a transparent multi-objective or Pareto-based approach.

Your final output should expose the evidence behind every ranking.

Docking is a prioritization tool, not experimental confirmation of binding affinity or biological activity.

3. What the final application should look like

I would make this a proper web application with four main interfaces.

Molecular Intelligence

Illustrative product design

Discovery overview

Research workspace

10,000

Input compounds

3

ADMET endpoints

4

Evaluation splits

1

Selected target

Navigation

ADMET Predictions

Model Reliability

Benchmark Leaderboard

Molecular Docking

Compound evidence dossier

Property

Example output

Chemical identity

Canonical SMILES

Solubility

Prediction + interval

hERG liability

Probability + calibration

Clearance

Prediction + interval

Applicability

Similarity / OOD

Docking

Score + pose

Pose validation

Passed / flagged

Synthetic accessibility

SA score

The numbers and records above are interface examples, not outputs from trained models.

A researcher should be able to open an individual molecule and understand why it was prioritized, what the model predicts, which evidence supports the decision and what remains uncertain.

That individual compound dossier is an important differentiator.

4. Recommended technical architecture

I would use a modular monorepo, with independently installable scientific packages.

molecular-intelligence/
│
├── apps/
│   ├── api/                  # FastAPI
│   ├── dashboard/            # React / Next.js
│   └── worker/               # Background experiments
│
├── packages/
│   ├── chemops/              # Phase 0
│   ├── trustbioeval/         # Phase 0
│   ├── admet_models/         # P1
│   ├── benchmark_engine/     # P2
│   ├── docking_engine/       # P3
│   └── discovery_engine/     # Final prioritization
│
├── datasets/
│   ├── admet/
│   ├── perturbation/
│   └── targets/
│
├── experiments/
│   ├── random_split/
│   ├── scaffold_split/
│   ├── cluster_split/
│   └── temporal_split/
│
├── configs/
│   ├── endpoints/
│   ├── models/
│   ├── docking/
│   └── screening/
│
├── reports/
│   ├── benchmark/
│   ├── model_cards/
│   └── compound_dossiers/
│
├── tests/
├── docker/
├── docs/
│
├── dvc.yaml
├── pyproject.toml
├── Dockerfile
└── README.md

Suggested technology stack

Layer

Technology

Chemistry

RDKit, Datamol

Classical ML

scikit-learn, LightGBM

Deep learning

PyTorch, Chemprop

Evaluation

scikit-learn, Netcal, TorchUncertainty

Benchmarking

TDC, custom split engine

Docking

AutoDock Vina, Dockstring

Pose validation

PoseBusters

API

FastAPI

Frontend

React / Next.js

Database

PostgreSQL

Experiments

MLflow

Data versioning

DVC

Deployment

Docker

CI/CD

GitHub Actions

5. The development roadmap I would follow

Don't try to develop everything in one go. Your first goal should be a scientifically credible working system, then make it increasingly intelligent.

Four development milestones

Milestone 1 — Trustworthy ADMET predictionsFirst deliverable

Three endpoints: solubility, hERG, clearance.

RF, LightGBM and Chemprop.

Random and scaffold evaluation.

Temperature scaling and uncertainty.

FastAPI inference endpoint.

Output: A functioning ADMET prediction API with an honest uncertainty assessment. 2. Milestone 2 — Hard-split benchmark

Add Butina cluster splits.

Add temporal or campaign splits where metadata permit.

Implement leakage and contamination audits.

Bootstrap confidence intervals.

Benchmark leaderboard.

Dataset and model cards.

Output: A reproducible benchmark demonstrating how well models generalize to unfamiliar compounds. 3. Milestone 3 — Structure-aware screening

Choose one well-characterized protein target.

Prepare its structure and validation controls.

Integrate Vina.

Add pose validation.

Add SA scoring.

Connect docking to ADMET evidence.

Output: An evidence-based compound prioritization pipeline. 4. Milestone 4 — Productization

Upload and manage compound libraries.

Background screening jobs.

Interactive molecular visualization.

Individual compound dossiers.

MLflow and DVC integration.

Docker deployment and automated CI.

Output: A usable research application that can screen a compound library and produce reproducible results.

6. The GitHub repositories I would study for this exact project

I've narrowed your reading list to the most relevant projects for these three engines.

Priority

Repository

Main reason to study

1

OpenADMET Demos

Complete ADMET workflow

2

OpenADMET Models

Reproducible model training

3

TDC

Datasets, splits and benchmarks

4

Chemprop

Molecular GNN and D-MPNN

5

ADMET-AI

Finished prediction application

6

Dockstring

Docking and target benchmarks

7

AutoDock Vina

Docking engine

8

PoseBusters

Pose validation

9

PRISM processing

Drug perturbation and response data

The first five teach the prediction, evaluation and software foundations. The last four teach the structure-aware and extended discovery capabilities.

7. What makes this an exceptional portfolio project?

The project should demonstrate more than the ability to train a neural network.

By the time it is complete, you should be able to demonstrate:

Competency

Demonstrable evidence

Cheminformatics

Reusable chemistry package

Applied ML

RF, GBDT, D-MPNN comparison

Scientific evaluation

Hard-split benchmark

Statistical ML

Bootstrap and calibrated predictions

Trustworthy AI

Abstention and applicability-domain controls

Drug discovery

ADMET and docking workflow

MLOps

DVC, MLflow, CI/CD

Backend engineering

Production-style FastAPI

Full-stack development

Working screening dashboard

Scientific communication

Dataset cards, model cards, compound dossiers

And there is an important research opportunity here: your benchmark and trust system could become just as valuable as the predictive models themselves. A researcher needs to know when the software is wrong just as much as when it is right.

8. Let's define the actual flagship product

I would make three decisions before starting implementation.

Configure your discovery platform

1. Which biological target direction interests you most?

Human kinase discovery (e.g. EGFR)

Antiviral target discovery

Drug metabolism / CYP enzyme liabilities

2. What initial scale should we engineer for?

1,000 compounds — manageable MVP

10,000 compounds — serious research prototype

3. What should the main deliverable be?

Research-grade benchmark and Python platform

Finished web application

4. Available computing environment

Laptop / local machine

GPU workstation

Cloud GPU / Colab

Molecular Intelligence & Discovery Platform

Complete technical blueprint and implementation roadmap

Flagship research platform

GPU-enabled

Kinase discovery

Project specification · Version 1.0 · 25 November 2026

Project mission

Build a reproducible, GPU-enabled drug-discovery platform that evaluates molecular properties, predicts kinase inhibition, assesses model reliability, evaluates protein–ligand structural compatibility and prioritizes candidate compounds for experimental follow-up.

The application should be useful to computational chemists, cheminformatics researchers, medicinal chemists and AI drug-discovery teams.

This is not simply an AI model that predicts whether a compound is active.

It is an integrated decision-support system that answers five questions:

Is this molecule chemically valid and suitable for evaluation?

Is it predicted to inhibit the biological target?

Are its ADMET properties acceptable for further investigation?

How reliable are these predictions on this particular molecule?

Is there structural evidence supporting its prioritization?

The system must also know when it doesn't have enough evidence to make a recommendation.

1. Product definition and scope

1.1 The initial scientific target

My recommendation is:

RCSB PDB - 4WRG: 1.9 angstrom structure of EGFR kinase domain

EGFR kinase

Epidermal Growth Factor Receptor · Human

Initial target

Identifier

Value

Gene

EGFR

UniProt

P00533

ChEMBL

CHEMBL203

Initial target state

Wild-type kinase domain

Main outcome

Biochemical kinase inhibition

Primary measurement

IC50 / pIC50

Structural reference

PDB 1M17

The EGFR target identifier and a current ChEMBL 37 assay-level baseline are documented in the EGFR representation research lab.

AIDD Commons+2

Why this target?

It has public bioactivity measurements, known inhibitor chemistry and experimentally determined kinase structures. That makes it a practical target for bringing together ML evaluation and structure-aware discovery.

Important initial scope restriction: use wild-type EGFR and reversible ATP-site inhibition as the first benchmark.

Do not combine EGFR wild-type, L858R, T790M, C797S or other mutants into one undifferentiated prediction task.

Create separate target and assay configurations for each mutant when you expand. Also keep biochemical inhibition, cell-based activity and clinical response as different endpoints.

The structure PDB 1M17 is particularly suitable as an initial reference: it is a human EGFR kinase-domain crystal structure with a bound inhibitor, no reported mutations and 2.60 Å resolution.

rcsb.org+1

Inspect EGFR 1M17 in the Protein Data Bank

1.2 The actual product

Scientific Biominds

scientificbiominds.in

Product name: Molecular Intelligence

The initial product accepts a library of up to 10,000 compounds and returns:

Standardized molecular structures.

Predicted EGFR inhibition.

Predicted solubility, hERG liability and metabolic clearance.

Model calibration and uncertainty.

Applicability-domain warnings.

Structural docking evidence.

Synthetic accessibility estimates.

Compound-level evidence dossiers.

A reproducible screening report.

Product users

User

Primary need

Computational chemist

Compare molecular representations, models and predictions

Medicinal chemist

Inspect compound properties and structural evidence

ML researcher

Run reproducible experiments and benchmarks

Discovery scientist

Prioritize compounds for experimental follow-up

Research team

Compare screening campaigns and model versions

1.3 What is deliberately outside v1?

To prevent uncontrolled scope expansion, do not initially build:

De novo generative chemistry.

Molecular dynamics simulations.

Free-energy perturbation.

Quantum-chemistry calculations.

Clinical outcome prediction.

Automatic synthesis planning.

Every human kinase.

Covalent inhibitor docking.

These can become independent engines later.

The first version should be excellent at one thing: trustworthy, structure-aware prioritization of EGFR inhibitor candidates.

2. Complete system architecture

The platform has five scientific layers and one application layer.

Molecular Intelligence — system architecture

Input layer

SMILES · CSV · SDF · Public datasets · Protein structures

Engine 0 — Chemistry Foundation

SMILES validation

Standardization

Fingerprints

Descriptors

Scaffolds

Split generation

Engine 1 — ADMET and Target Activity

EGFR potency

Solubility

hERG

Clearance

Ensemble models

Uncertainty

Engine 2 — Evaluation and Trust

Hard-split benchmark

Calibration

Leakage audits

Bootstrap CI

Risk-coverage

Applicability domain

Engine 3 — Structure-Aware Discovery

Protein preparation

Ligand preparation

Docking

Pose validation

SA score

Multi-objective ranking

Molecular Intelligence application

FastAPI · Dashboard · Compound dossiers · Benchmark reports

Cross-cutting infrastructure

MLflow

Experiment and model tracking

DVC

Data and pipeline versioning

Docker

Reproducible deployment

GitHub Actions

Automated quality gates

A key architectural rule: the three predictive and decision engines must remain independently testable. The application orchestrates them; it should not contain their scientific implementations.

3. Dataset strategy and scientific data contracts

This is one of the most important parts of the project.

A powerful neural network trained on poorly curated chemical labels can produce beautiful but misleading results. Your data pipeline must therefore be a first-class product component.

3.1 Target activity dataset

Primary source: ChEMBL 37

ChEMBL database

The ChEMBL 37 EGFR baseline research protocol provides useful starting identifiers:

Dataset component

Identifier

EGFR target

CHEMBL203

Primary assay

CHEMBL5736995

Replication assay

CHEMBL3705421

Primary measurement

IC50

Measurement unit

nM

Primary label

pIC50 / pChEMBL

The referenced 2026 EGFR benchmark protocol specifies exact IC50 measurements, non-duplicate records, valid structures and a primary assay separate from an independent replication assay.

AIDD Commons+1

Study the frozen EGFR benchmark protocol

My proposed use:

Primary assay: training and development.

Scaffold-separated molecules: primary test.

Replication assay: independent assay-transfer evaluation.

Additional EGFR assays: external evaluation after careful assay and mutation annotation.

Do not blindly merge the two assays. Assay-to-assay differences are scientifically interesting and should be measured.

Label contract

For IC50 measurements expressed in nM:

\[ pIC_{50}=9-\log_{10}(IC_{50,nM}) \]

Use exact, validated measurements for the primary benchmark. Keep the original units and values alongside the derived values.

ChEMBL's pChEMBL field represents comparable negative-log potency values across several measurement types, but this does not make IC50, Ki and Kd interchangeable experimental outcomes. For the first benchmark, retain IC50 as the primary outcome and keep other measurement types separate.

ChEMBL Interface Documentation+1

A useful raw-record schema:

activity_id
molecule_chembl_id
parent_molecule_chembl_id
target_chembl_id
assay_chembl_id
document_chembl_id

standard_type
standard_relation
standard_value
standard_units
pchembl_value

assay_type
assay_description
target_organism
target_variant
assay_confidence
data_validity_comment

document_year
source_release

The raw records must never be overwritten by the curated dataset.

3.2 ADMET datasets

For the three initial ADMET models, I recommend this combination.

Task

Dataset

Learning problem

Main reference

Solubility

AqSolDB

Regression

AqSolDB

hERG

TDC.hERG

Binary classification

TDC hERG

Metabolic clearance

TDC Clearance_Microsome_AZ

Regression

TDC ADMET

AqSolDB provides 9,982 unique compounds and is released under CC0. TDC documents 648 observations for its hERG task, meaning this task requires particular attention to class balance and uncertainty. TDC also lists the microsomal-clearance task.

doi.org+2

Add one more important source: OpenADMET ExpansionRx

OpenADMET ExpansionRx full dataset

Recommended real-world external evaluation

This dataset is particularly valuable because it contains experimental ADMET measurements from real drug-discovery campaigns.

It contains:

Kinetic solubility.

Human liver microsomal clearance.

Mouse liver microsomal clearance.

Caco-2 permeability.

Plasma protein binding.

Additional permeability and distribution properties.

The complete release contains both ML-ready and raw experimental data. The raw data preserve out-of-range measurement modifiers, which are important when dealing with censored experimental results. The dataset is CC BY 4.0, with usage and attribution conditions to respect.

Datasets at Hugging Face+1

My strategy: Train initial baselines on the TDC/AqSolDB tasks, then use ExpansionRx as an additional real-world generalization exercise. Do not merge the datasets automatically. First establish compatible endpoint definitions, units and compound overlap.

3.3 Dataset catalog

Create a central catalog:

datasets:
  egfr_ic50:
    source: ChEMBL
    release: "37"
    target: CHEMBL203
    primary_assay: CHEMBL5736995
    replication_assay: CHEMBL3705421
    endpoint: IC50
    unit: nM
    label: pIC50
    task: regression

  solubility:
    source: AqSolDB
    endpoint: aqueous_solubility
    task: regression

  herg:
    source: TDC
    endpoint: hERG
    task: classification

  clearance:
    source: TDC
    endpoint: Clearance_Microsome_AZ
    task: regression

  expansionrx:
    source: OpenADMET
    endpoint_group: ADMET
    task: multi_endpoint
    role: external_evaluation

The catalog should also contain a source URL, publication reference, licence, download timestamp, checksum, data version, preprocessing version and intended use.

Licensing is part of the engineering design. ChEMBL is CC BY-SA 3.0, so adaptations and redistribution carry share-alike obligations. ChEMBL also flags certain calculated properties as derived from commercial software, which should not be used outside applicable licensing conditions. Keep the raw public data and your newly generated derived datasets clearly distinguishable.

ChEMBL Interface Documentation

4. Data engineering and leakage prevention

4.1 Molecular standardization pipeline

Every uploaded molecule must pass through this pipeline:

Input SMILES / SDF
       |
       v
Parse and validate
       |
       v
Structure sanitization
       |
       v
Salt / fragment policy
       |
       v
Parent compound identification
       |
       v
Tautomer / charge policy
       |
       v
Stereochemistry preservation
       |
       v
Canonical isomeric SMILES
       |
       v
Duplicate identification
       |
       v
Molecular descriptors
       |
       v
Morgan fingerprints
       |
       v
Bemis-Murcko scaffold
       |
       v
Validated standardized record

Use RDKit as the underlying chemistry engine and study the ChEMBL Structure Pipeline for established standardization patterns.

GitHub+1

Important design decisions:

Preserve the original submitted structure.

Store the standardized parent as a separate representation.

Do not silently eliminate stereochemistry.

Record which fragment was retained and why.

Preserve original salt information.

Make the standardization policy versioned and deterministic.

A compound should have a stable identifier based on a versioned structure identity, not merely its row number.

4.2 Four split strategies

This is a defining feature of the platform.

Split

What it tests

Random

General interpolation

Scaffold

Generalization to new chemical scaffolds

Cluster

Generalization to less-similar chemical families

Temporal

Generalization to later experimental data

Use a nominal 80/10/10 train/validation/test allocation as the starting protocol, with grouping rules taking precedence over exact percentages.

Random split: Group identical standardized parent compounds so duplicates cannot appear in both train and test.

Scaffold split: Assign complete Bemis-Murcko scaffold groups to individual partitions. Treat acyclic molecules explicitly rather than grouping all of them under the same empty scaffold.

Cluster split: Use Morgan fingerprint similarity and Butina clustering. Start with a configurable Tanimoto cutoff, for example 0.6, and assess sensitivity to alternative cutoffs. DeepChem provides a useful reference implementation of Butina splitting.

deepchem 2.8.0 documentation+1

Temporal split: Use actual assay or document chronology where defensible. If publication year is only a proxy, label the result a retrospective publication-time split, not a prospective experiment.

Leakage rules

These must be automatic tests:

No exact standardized parent overlap across train and test.

No scaffold overlap in the scaffold benchmark.

No cluster overlap in the cluster benchmark.

No future observations used in temporal training.

No test-set labels used in model selection or calibration.

No duplicate measurements silently counted as independent compounds.

No external benchmark contamination from known training sources without a documented audit.

Keep a separate locked final test set. Public benchmark results should never be used repeatedly for hyperparameter tuning.

4.3 Dataset manifests

Every split must generate a manifest:

dataset_version
source_release
curation_version
standardization_version
split_strategy
split_seed
scaffold_algorithm
cluster_algorithm
cluster_cutoff
train_ids_hash
validation_ids_hash
test_ids_hash
created_at

Your exact same experiment must be reconstructable from this manifest.

5. Engine 1 — ADMET and EGFR model development

This engine should contain four separately trained scientific tasks.

Four prediction services

EGFR inhibition

pIC50 regression

Solubility

Regression

hERG

Classification

Clearance

Regression

Each model has its own dataset, label definition, splits, validation, calibration and model card.

5.1 Model competition

For each task, benchmark multiple model families.

Model

Input

Role

Mean / majority baseline

None

Minimum performance reference

Ridge

Descriptors and fingerprints

Simple statistical baseline

Random Forest

Morgan fingerprints

Classical nonlinear model

LightGBM

RDKit descriptors

Efficient tabular model

XGBoost

Descriptors and fingerprints

Gradient-boosting comparison

Chemprop D-MPNN

Molecular graph

Structure-aware deep learning

Chemprop ensemble

Molecular graph

Deep-learning ensemble

Do not assume the neural network is the winner.

A properly validated Random Forest or gradient-boosting model may be a better practical predictor on a small endpoint dataset.

5.2 Feature representations

For each compound, calculate:

A. Morgan fingerprints

Radius 2.

2,048 bits initially.

Count fingerprints as an additional experiment.

B. Physicochemical descriptors

Molecular weight.

LogP.

TPSA.

Hydrogen-bond donors and acceptors.

Rotatable bonds.

Ring count.

Fraction Csp3.

Formal charge.

Aromaticity-related features.

C. Molecular graph

Atom features, bond features and molecular connectivity for Chemprop.

D. Optional structure-based features

Introduce these only after the two-dimensional models are established. Do not mix docking features into the primary EGFR potency model before validating their independent contribution.

5.3 Training experiments

Create a structured experiment matrix:

Experiment

Model

Split

Purpose

E01

Ridge

Random

Baseline

E02

Random Forest

Random

Classical ML

E03

LightGBM

Random

Tree baseline

E04

Chemprop

Random

GNN baseline

E05

Ridge

Scaffold

Representation baseline

E06

Random Forest

Scaffold

Hard generalization

E07

LightGBM

Scaffold

Hard generalization

E08

Chemprop

Scaffold

GNN generalization

E09

Model ensembles

Cluster

Robustness

E10

Selected models

Temporal

Distribution shift

Run multiple fixed seeds and record per-seed predictions, not just aggregate metrics.

Use five initial seeds for the main comparisons. Report the variability between runs.

5.4 GPU strategy

You selected GPU computing, which is the right direction for Chemprop and optional GNINA scoring.

Workload

Compute

RDKit standardization

CPU

Descriptor calculation

CPU

Random Forest / LightGBM

CPU

Chemprop D-MPNN training

GPU where beneficial

Chemprop ensemble inference

GPU

AutoDock Vina

CPU workers

GNINA CNN scoring

Compatible NVIDIA GPU

Dashboard and database

CPU

An important distinction: standard AutoDock Vina is not a GPU docking engine. GNINA supports deep-learning docking and CNN scoring with CUDA-enabled GPU builds.

GitHub+2

Use separate environments or containers for the GPU ML environment and the docking environment, so CUDA and cheminformatics dependency conflicts do not compromise the whole platform.

5.5 Uncertainty, calibration and abstention

The system should output three things:

Prediction.

Estimated reliability.

Decision status.

For hERG:

Train the classifier.

Calibrate probabilities with temperature scaling on a held-out calibration set.

Measure Brier score and ECE.

Calculate risk-coverage curves.

Configure a validated abstention policy.

For regression tasks:

Use ensemble disagreement and conformal prediction intervals.

Validate prediction-interval coverage on held-out data.

Measure interval width and error as coverage changes.

For every model, record its applicability domain using chemical similarity and relevant training-distribution checks.

A practical decision contract:

Status

Meaning

Prediction available

Model produced an estimate within its validated domain

Caution

Model has elevated uncertainty or weak similarity

Abstain

Prediction is too uncertain for automated prioritization

Invalid

Structure or required inputs failed validation

A useful nuance: don't treat a non-abstaining model as having experimentally proven safety or activity.

The platform's abstention decision should be a configurable research-review policy, not an automatic instruction to perform a wet-lab experiment.

Reference projects:

Chemprop — graph neural networks.

TorchUncertainty — calibration and selective prediction.

Netcal — ECE and calibration.

OpenADMET Models — ADMET training workflows.

For a particularly relevant complete study, follow OpenADMET's CYP3A4 tutorials. They walk through ChEMBL curation, traditional ML, Chemprop, model comparison, ensemble training and inference. The biological endpoint differs from your kinase target, but the engineering pattern is directly reusable.

OpenADMET Demos documentation+2

6. Engine 2 — Hard-Split Benchmark and Scientific Trust

This should be one of your main differentiators.

Your platform must demonstrate not only whether models work, but also how they fail when exposed to new chemistry.

6.1 Benchmark design

Create an independent benchmark for each endpoint:

benchmarks/
│
├── egfr/
│   ├── random/
│   ├── scaffold/
│   ├── cluster/
│   ├── temporal/
│   └── external_assay/
│
├── solubility/
├── herg/
└── clearance/

Each benchmark run should compare:

Random Forest.

LightGBM.

Chemprop.

An ensemble.

A simple reference baseline.

Metrics

Problem

Metrics

EGFR potency regression

MAE, RMSE, R², Spearman

Solubility regression

MAE, RMSE, R², Spearman

Clearance regression

MAE, RMSE, Spearman

hERG classification

AUROC, AUPRC, MCC, Brier, ECE

All applicable tasks

Bootstrap confidence intervals, applicability-domain and risk-coverage analysis

For classification, calculate both AUROC and AUPRC. AUPRC is especially important for imbalanced toxicity datasets.

For regression, use log-transformed measurements only where scientifically justified, and report the evaluation unit clearly.

Bootstrap confidence intervals should use grouped resampling where the experimental observations are correlated. Do not pretend that repeated measurements on the same compound are independent samples.

6.2 The benchmark leaderboard

The leaderboard should be organized around generalization, not one overall score.

EGFR potency benchmark

Illustrative dashboard structure, not actual model results

Model

Random MAE

Scaffold MAE

Ridge

TBD

TBD

Random Forest

TBD

TBD

LightGBM

TBD

TBD

Chemprop

TBD

TBD

Ensemble

TBD

TBD

Additional leaderboard dimensions

Cluster test performance.

Temporal performance.

Replication assay performance.

Prediction interval coverage.

Calibration quality.

Abstention coverage.

Training data size.

Inference speed.

Every row must reference an immutable experiment and model version.

Public versus private benchmark

I recommend:

Public training data.

Public development validation set.

Public benchmark rules.

Locked primary test results for internal development.

A separately held-out final evaluation for milestone acceptance.

Optional community submission interface later.

This avoids leaderboard overfitting and makes your benchmark meaningful.

6.3 Contamination and leakage auditing

Build a separate audit service.

It should check:

Audit

Requirement

Exact compound duplicates

Detect across all partitions

Parent compound duplicates

Detect salts and parent relationships

Scaffold leakage

Detect common scaffolds across hard splits

Near-duplicate molecules

Report high fingerprint similarity

Assay leakage

Identify duplicate or related measurements

Temporal leakage

Ensure chronology is respected

External dataset contamination

Check known source overlap

Model preprocessing leakage

Verify preprocessing is train-fitted

The result should be a machine-readable report:

{
  "dataset_version": "egfr-chembl37-v1",
  "split": "scaffold",
  "audit_status": "passed",
  "exact_parent_overlap": 0,
  "scaffold_overlap": 0,
  "cross_partition_duplicates": 0,
  "near_duplicate_warnings": 12,
  "temporal_validation": "not_applicable"
}

These are example values. The real report must be generated from the actual audit.

For similarity warnings, report the threshold and both compound identifiers. Do not silently delete structurally related compounds from a benchmark.

6.4 Benchmark publication artifacts

Every benchmark should produce:

benchmark-run/
│
├── dataset_card.yaml
├── model_cards/
├── protocol.yaml
├── split_manifest.json
├── metrics.json
├── predictions.parquet
├── confidence_intervals.json
├── calibration_report.html
├── risk_coverage.csv
├── leakage_audit.json
├── environment.lock
└── report.md

I would also adopt TRIPOD+AI for relevant model-development and evaluation reports, in addition to your machine-readable model cards. TRIPOD+AI is a reporting guideline, not a substitute for your dataset and model schemas.

EQUATOR Network+1

Additional research extension: perturbation benchmarking

Your original P2 also mentions drug response and perturbation datasets.

I would not mix cell response with the EGFR biochemical inhibition leaderboard.

Instead, create a future cell_response benchmark using GDSC or PRISM, with drug × cell-line prediction tasks. That will allow you to investigate whether molecular and ADMET information can complement cellular response models.

This should be a separate experiment family with its own outcomes, split rules and leakage controls.

7. Engine 3 — Structure-Aware Discovery

This is the part that turns Molecular Intelligence into a genuine target-aware research platform.

7.1 Structural starting point

Figure 2 - from Erlotinib binds both inactive and active

academia.edu

Start with:

RCSB PDB 1M17 — EGFR with erlotinib

Use this as your first structural reference, not as the only EGFR receptor structure that will ever be needed.

Before extending the platform, establish a structure registry:

targets/
└── egfr_wt/
    ├── structures/
    │   ├── 1M17/
    │   ├── additional_wt_structure_1/
    │   └── additional_wt_structure_2/
    │
    ├── receptor_metadata.yaml
    ├── binding_site.yaml
    ├── validation/
    └── preparation_protocol.yaml

For every protein structure, record:

PDB identifier.

Protein sequence and mutations.

Resolution.

Missing residues.

Bound ligand.

Biological assembly.

Binding-site definition.

Protein preparation settings.

Source and validation report.

Because kinases are conformationally flexible, a later version should compare several compatible EGFR structures. A score from one receptor conformation should not be presented as universal evidence of binding.

7.2 Docking components

I would use:

Component

Technology

Purpose

Protein structure retrieval

RCSB PDB

Experimental protein structures

Ligand chemistry

RDKit

Structure validation

Docking preparation

Meeko / established preparation tools

Structure preparation

Baseline docking

AutoDock Vina

Classical scoring and pose generation

Deep-learning rescoring

GNINA

CNN-based scoring

Pose validation

PoseBusters

Chemical and geometric plausibility

SA scoring

RDKit SA_Score

Synthetic accessibility heuristic

Visualization

Mol*

Interactive molecular structures

References:

AutoDock Vina

GNINA

PoseBusters

RDKit SA_Score

Mol*

AutoDock Vina supports batch ligand docking, while GNINA provides CNN-based docking and scoring capabilities. PoseBusters adds an important independent check on generated poses.

Autodock Vina 1.2.0 documentation+2

7.3 Docking validation

Do not build your screening leaderboard before validating the docking protocol.

Your first structural experiment should be a redocking validation:

Retrieve 1M17 and retain its crystallographic ligand as a reference.

Prepare the receptor and ligand using a documented, fixed protocol.

Redock the reference ligand into the same binding site.

Align the generated pose with the crystal pose.

Calculate symmetry-aware heavy-atom RMSD.

Review pose geometry and structural contacts.

A useful initial acceptance target is a symmetry-corrected redocking RMSD below 2 Å, alongside acceptable geometry and visual plausibility.

This is a conventional pose-reproduction criterion, not proof that the docking method will rank unrelated inhibitors correctly.

Then add:

Known EGFR inhibitor positive controls.

Appropriate nonbinder or decoy comparisons.

Cross-docking against additional EGFR structures.

PoseBusters validation.

Enrichment metrics such as EF1% and BEDROC where a suitable reference ligand set exists.

Do not claim an observed improvement in docking accuracy until these experiments have actually been performed.

7.4 The 10,000-compound screening cascade

For a 10,000-compound batch, avoid performing every expensive analysis on every molecule immediately.

I recommend:

Screening execution plan

10,000 input compounds

Stage A — All 10,000

Standardization, duplicate audit, fingerprints, descriptors, cheap ADMET inference and EGFR predictions.

Stage B — Candidate review set

Apply transparent, configured property constraints. Preserve promising high-uncertainty compounds in a separate review queue.

Stage C — Docking candidates

Start with an adjustable budget, for example 1,000 compounds, after validating your docking protocol.

Stage D — Structural quality review

Validate poses, inspect known structural controls and evaluate alternative receptor conformations.

Final evidence-based shortlist

Candidate dossiers · Review warnings · Reproducible reports

The 1,000-compound docking budget is an engineering starting point, not a scientific filtering threshold. It can be changed according to compute resources and the quality of the candidate set.

7.5 Multi-objective prioritization

This is an important differentiator.

I would not use a naive weighted sum of:

ADMET + EGFR + docking + synthetic accessibility

These are fundamentally different measurements.

Instead, produce a multi-dimensional candidate profile:

Dimension

Desired evidence

Predicted EGFR potency

Favorable predicted inhibition

Solubility

Sufficient predicted solubility

hERG

Low predicted liability

Clearance

Favorable metabolic profile

Uncertainty

Acceptable validated uncertainty

Applicability domain

Within model's supported chemistry

Docking

Plausible target-specific pose

SA

Reasonable synthetic-accessibility estimate

Create Pareto-frontier analysis to identify compounds that offer a good trade-off across multiple dimensions.

Use explicit, configurable constraints for safety-related liabilities. Let the scientist see the underlying measurements and predictions instead of hiding them behind a proprietary-looking score.

Final output: a compound dossier with a clear evidence trail, including which models and structures contributed, which checks passed, and which concerns remain unresolved.

8. Backend, API and application architecture

Now we turn the scientific system into real software.

8.1 Selected stack

Application technology stack

Component

Technology

Language

Python

Scientific API

FastAPI

Validation

Pydantic

Frontend

Next.js / React

Visualization

RDKit + Mol*

Database

PostgreSQL

Job queue

Celery + Redis

Object storage

S3-compatible storage / MinIO

ML tracking

MLflow

Data versioning

DVC

Pipelines

DVC stages

Scientific computation

RDKit, PyTorch, Chemprop

Docking

Vina + GNINA

Deployment

Docker Compose initially

CI/CD

GitHub Actions

Celery with Redis is a suitable reference architecture for distributing long-running tasks across workers.

Docs+1

My recommendation is to avoid Kubernetes, microservice sprawl and multiple orchestration systems in the first version. One modular monorepo, one API, a few task workers, one database and one storage layer are enough to build a serious prototype.

8.2 Runtime architecture

                  WEB DASHBOARD
                  Next.js / React
                         |
                         v
                    FASTAPI
                         |
             ┌───────────┴───────────┐
             |                       |
        PostgreSQL                Redis
        Metadata DB              Queue broker
                                     |
                                     v
                              CELERY WORKERS
                                     |
                  ┌──────────────────┼───────────────┐
                  |                  |               |
             CPU Worker         GPU Worker       Docking Worker
             RDKit              Chemprop          AutoDock Vina
             LightGBM           GNINA             Pose validation
             DVC pipelines      Ensembles
                  |                  |               |
                  └──────────────────┼───────────────┘
                                     |
                                     v
                               OBJECT STORAGE
                            Files / Models / Reports

                    MLFLOW <----> DVC
                  Experiments      Data versions

Infrastructure separation

PostgreSQL: stores compound metadata, jobs, predictions, experiment references and user projects.

Object storage: stores SDF/CSV files, structures, prediction artifacts, trained model files and reports.

MLflow: manages runs, metrics, artifacts and promoted model versions.

DVC: tracks reproducible data and experiment pipelines.

DVC's pipeline stages are explicitly designed to encode dependencies, parameters and reproducible transformations, while MLflow provides experiment tracking and model registry functionality.

Data Version Control · DVC+1

8.3 API design

Use versioned REST endpoints.

Method

Endpoint

Purpose

POST

/api/v1/libraries

Upload a compound library

GET

/api/v1/libraries/{id}

Retrieve library information

POST

/api/v1/screenings

Submit screening job

GET

/api/v1/jobs/{id}

Check execution state

GET

/api/v1/screenings/{id}/results

Retrieve compound results

GET

/api/v1/compounds/{id}

Retrieve molecular information

GET

/api/v1/compounds/{id}/dossier

Retrieve complete evidence dossier

POST

/api/v1/predictions/admet

Submit an ADMET prediction

POST

/api/v1/predictions/egfr

Submit a target prediction

POST

/api/v1/docking/jobs

Submit validated docking workflow

POST

/api/v1/benchmarks

Launch controlled benchmark

GET

/api/v1/benchmarks/{id}

Retrieve benchmark results

GET

/api/v1/models

List available models

GET

/api/v1/model-cards/{id}

Read model documentation

GET

/health/live

Application liveness

GET

/health/ready

Dependency readiness

8.4 API example

A screening request should look like this:

{
  "library_id": "library_001",
  "target": {
    "id": "EGFR_WT",
    "structure_id": "1M17"
  },
  "engines": {
    "egfr_prediction": true,
    "admet": true,
    "docking": true,
    "pose_validation": true
  },
  "model_bundle": "egfr-admet-v1",
  "docking_profile": "egfr-validated-v1",
  "ranking_policy": "pareto-v1"
}

The API should return a job identifier, not block while processing thousands of molecules.

{
  "job_id": "screen_000123",
  "status": "queued",
  "library_id": "library_001",
  "total_compounds": 10000,
  "created_at": "2026-11-25T11:00:00Z"
}

These are interface examples, not live application responses.

8.5 Job states

Define a controlled state machine:

QUEUED
   |
   v
VALIDATING
   |
   v
STANDARDIZING
   |
   v
PREDICTING
   |
   v
EVALUATING_RELIABILITY
   |
   v
SELECTING_DOCKING_CANDIDATES
   |
   v
DOCKING
   |
   v
POSE_VALIDATION
   |
   v
RANKING
   |
   v
COMPLETED

Additional terminal statuses:

COMPLETED_WITH_WARNINGS

FAILED

CANCELLED

Every job should be restartable from a valid checkpoint and safe against duplicate submission.

9. Complete GitHub repository structure

I recommend a modular monorepo.

This gives you one coherent product while allowing the scientific packages to be installed independently.

molecular-intelligence/
│
├── apps/
│   ├── api/
│   │   ├── app/
│   │   │   ├── api/v1/
│   │   │   ├── core/
│   │   │   ├── schemas/
│   │   │   ├── services/
│   │   │   └── main.py
│   │   └── tests/
│   │
│   ├── dashboard/
│   │   ├── app/
│   │   ├── components/
│   │   ├── features/
│   │   └── tests/
│   │
│   └── worker/
│       ├── tasks/
│       ├── queues/
│       └── tests/
│
├── packages/
│   ├── chemops/
│   │   ├── src/chemops/
│   │   │   ├── smiles.py
│   │   │   ├── standardize.py
│   │   │   ├── fingerprints.py
│   │   │   ├── descriptors.py
│   │   │   ├── scaffolds.py
│   │   │   └── splitting.py
│   │   └── tests/
│   │
│   ├── trustbioeval/
│   │   ├── src/trustbioeval/
│   │   │   ├── metrics/
│   │   │   ├── calibration/
│   │   │   ├── uncertainty/
│   │   │   ├── statistics/
│   │   │   ├── risk_coverage/
│   │   │   └── leakage/
│   │   └── tests/
│   │
│   ├── data_engine/
│   │   ├── src/data_engine/
│   │   │   ├── sources/
│   │   │   ├── ingestion/
│   │   │   ├── curation/
│   │   │   ├── provenance/
│   │   │   └── validation/
│   │   └── tests/
│   │
│   ├── admet_models/
│   │   ├── src/admet_models/
│   │   │   ├── classical/
│   │   │   ├── chemprop/
│   │   │   ├── ensembles/
│   │   │   ├── inference/
│   │   │   └── registry/
│   │   └── tests/
│   │
│   ├── kinase_models/
│   │   ├── src/kinase_models/
│   │   │   ├── activity_prediction/
│   │   │   ├── representations/
│   │   │   ├── target_metadata/
│   │   │   └── inference/
│   │   └── tests/
│   │
│   ├── benchmark_engine/
│   │   ├── src/benchmark_engine/
│   │   │   ├── splits/
│   │   │   ├── experiments/
│   │   │   ├── leaderboard/
│   │   │   ├── reports/
│   │   │   └── cards/
│   │   └── tests/
│   │
│   ├── structure_engine/
│   │   ├── src/structure_engine/
│   │   │   ├── proteins/
│   │   │   ├── ligands/
│   │   │   ├── docking/
│   │   │   ├── validation/
│   │   │   └── scoring/
│   │   └── tests/
│   │
│   └── discovery_engine/
│       ├── src/discovery_engine/
│       │   ├── cascade.py
│       │   ├── pareto.py
│       │   ├── prioritization.py
│       │   └── dossiers.py
│       └── tests/
│
├── datasets/
│   ├── manifests/
│   ├── raw/
│   ├── curated/
│   └── splits/
│
├── targets/
│   └── egfr_wt/
│       ├── structures/
│       ├── preparation/
│       └── validation/
│
├── experiments/
│   ├── egfr/
│   ├── solubility/
│   ├── herg/
│   └── clearance/
│
├── configs/
│   ├── datasets/
│   ├── models/
│   ├── endpoints/
│   ├── splits/
│   └── docking/
│
├── reports/
│   ├── benchmarks/
│   ├── model_cards/
│   ├── dataset_cards/
│   └── compound_dossiers/
│
├── infrastructure/
│   ├── docker/
│   ├── github/
│   └── monitoring/
│
├── docs/
│   ├── architecture/
│   ├── scientific_protocols/
│   ├── api/
│   └── user_guides/
│
├── tests/
│   ├── integration/
│   ├── e2e/
│   └── performance/
│
├── dvc.yaml
├── params.yaml
├── pyproject.toml
├── Dockerfile
├── docker-compose.yml
├── Makefile
└── README.md

Important packaging principle

These should become independently installable Python packages:

pip install chemops
pip install trustbioeval
pip install admet-models
pip install kinase-models
pip install molecular-discovery

Initially, you can install them in editable mode from the same monorepo.

Later, you can publish stable releases independently.

10. GitHub research and implementation library

Here is my curated reading list for implementing this exact product.

I have separated foundational projects, highly relevant complete systems and specialist scientific tools.

A. Whole-project architecture and workflows

必扬动态-新闻动态-苏州必扬医药科技有限公司

1. OpenADMET

GitHub organization

Read first

评估大规模化学文库的机器学习ADMET平台ADMET-AI-CSDN博客

2. ADMET-AI

Repository

Real scientific prediction application, APIs, frontend and inference experience.

Tadalafil: PDE5 Inhibitor for ED and BPH | MolForge | MolForge Blog

3. MolForge

Repository

Configurable ChEMBL ingestion, molecular curation, conformer generation and plugin architecture.

Projects | Department of Biomedical Informatics

4. Therapeutics Data Commons

Repository

Scientific dataset and benchmark infrastructure.

Chemprop - a new era in machine learning prediction?

5. Chemprop

Repository

Molecular graph learning and D-MPNN models.

MolForge deserves particular attention for configurable molecular data pipelines. Its accompanying kinase-study artifacts document a ChEMBL-to-curation-to-splitting workflow with reproducible configurations. It is a relatively small, emerging project, so study its architecture rather than treating it as a mature production dependency.

GitHub+1

B. Specific projects for kinase benchmarking

6. AIDD Commons — EGFR representation baselines

EGFR ChEMBL 37 benchmark lab

This is an especially relevant study exercise.

It specifies exact EGFR assay identifiers and provides reproducible Ridge, Morgan fingerprint and descriptor baselines with hard-split evaluation. Study its protocol, frozen assay definitions, validation practices and split manifests. Its baseline models are intentionally simpler than your proposed final models.

AIDD Commons+1

7. DeepChem

Repository

Study molecular scaffold splitting, Butina splitting, data abstractions and molecular ML pipelines.

C. Structure-aware drug discovery

8. Dockstring

Repository

Learn target-based docking benchmark design and docking integration.

9. AutoDock Vina

Repository

Learn actual molecular docking.

10. GNINA

Repository

Study GPU-compatible CNN-based docking and rescoring.

11. PoseBusters

Repository

Learn how to validate generated poses instead of trusting docking scores blindly.

D. Infrastructure and evaluation

Repository

What to study

scikit-learn

Classical ML and metrics

TorchUncertainty

Calibration and uncertainty

Netcal

Calibration implementation

MLflow

Tracking and registry

DVC

Data pipelines and versioning

Model Card Schema

Machine-readable model documentation

Cookiecutter Data Science

Reproducible project organization

Suggested reading priority: OpenADMET first, MolForge second, AIDD Commons third, Chemprop fourth and Dockstring fifth.

That gives you a meaningful path from data engineering to experimental ML to molecular structure evaluation.

11. Testing and acceptance criteria

Your project must have meaningful acceptance gates, not merely a green test suite.

I would define the following.

11.1 Chemistry acceptance tests

Test

Acceptance condition

Valid SMILES

Parsed successfully

Invalid SMILES

Explicit validation error

Standardization

Repeated run produces identical result under same policy

Salt handling

Correct parent extraction

Stereochemistry

Preserved according to policy

Fingerprints

Correct dimensions and deterministic output

Scaffold extraction

Valid and reproducible

Descriptor generation

No undocumented missing values

Duplicate detection

Identical parent compounds correctly identified

11.2 Evaluation acceptance tests

AUROC matches expected synthetic test fixtures.

AUPRC convention is explicitly defined and tested.

Brier score matches known examples.

ECE behaves correctly under known calibrated and miscalibrated inputs.

Bootstrap confidence intervals reproduce under fixed seeds.

Classification abstention threshold is selected without test labels.

Regression intervals have documented empirical coverage.

Risk-coverage curves are monotonic in coverage by construction and correctly computed.

Invalid probabilities and missing labels are handled explicitly.

11.3 Leakage acceptance tests

These are mandatory release blockers:

Benchmark release gates

Exact parent overlap

0

Scaffold overlap in scaffold split

0

Cluster overlap in cluster split

0

Test data used for tuning

Not allowed

Reproducible split manifest

Required

The near-duplicate audit should also pass a documented review. A high-similarity pair across partitions is not necessarily an exact data error, but it may weaken the interpretation of a supposedly hard split.

11.4 ML acceptance tests

All model inputs match the documented schema.

No training/test data leakage through preprocessing.

Every model can be loaded and used independently.

Fixed-seed experiments are reproducible to specified numerical tolerances.

GPU and CPU inference produce consistent predictions within defined numerical tolerances.

All model artifacts contain training-data and protocol references.

Each model has a validated model card.

Inference failures produce structured error responses.

11.5 Docking acceptance tests

Protein identity and mutation state validated.

Binding-site definition versioned.

Native ligand retained as a structural reference.

Redocking validation passes the pre-specified RMSD criterion.

Pose geometry validated.

Known inhibitor controls behave consistently with the validated docking protocol.

Docking outputs are not mislabeled as experimental binding affinities.

Failed preparation jobs are not silently treated as successful docking results.

11.6 End-to-end application acceptance tests

Your first true product-level demonstration should be:

Upload 10,000 molecular inputs.

Identify invalid and duplicate structures.

Generate standardized compound records.

Run the four prediction tasks.

Generate uncertainty and applicability-domain assessments.

Select a configurable docking candidate set.

Perform structural validation and screening.

Generate compound evidence dossiers.

Export a complete reproducible screening report.

Every output must be traceable to:

screening_id
dataset_version
curation_version
split_protocol
model_version
model_hash
protein_structure_version
docking_protocol_version
software_environment
timestamp

The application should also pass a performance test with 10,000 inputs without API timeouts, lost jobs or memory exhaustion. Set an explicit hardware-specific service-level target after running the first real benchmark on your GPU workstation.

12. The implementation roadmap

I would develop this through eight gated milestones.

The order matters: each milestone produces a working and testable artifact that the next milestone consumes.

Implementation roadmap

M0 — Project foundationPhase 0Build the monorepo, Python packaging, CI, Docker, MLflow and DVC.Deliver:

Working repository template.

Automated test framework.

Data and experiment tracking infrastructure.

Model-card and dataset-card templates.

Acceptance: A new scientific package can be generated, installed and tested automatically. 2. M1 — Chemistry operating systemPhase 0 / P0.1Complete chemops.Deliver:

SMILES processing.

Standardization.

Fingerprinting.

Descriptors.

Bemis-Murcko scaffolds.

Deterministic splitting.

Acceptance: The chemistry library passes unit and integration tests with documented edge cases. 3. M2 — Trusted ADMET and EGFR predictionsP1Develop the four prediction models and inference interfaces.Deliver:

Three ADMET models.

One EGFR potency model.

RF, LightGBM and Chemprop comparison.

Ensemble predictions.

Calibration and abstention.

FastAPI prediction endpoints.

Acceptance: All models have measured performance on held-out validation and test sets, plus model cards. 4. M3 — Hard-split benchmarkP2Establish the scientific benchmark.Deliver:

Random split.

Scaffold split.

Cluster split.

Temporal or assay-transfer evaluation.

Dataset cards.

Leakage audit suite.

Benchmark dashboard.

Acceptance: No forbidden split leakage and all comparisons reproducible from frozen protocols. 5. M4 — Validated docking engineP3Introduce protein preparation, Vina, GNINA and pose checking.Deliver:

EGFR structure registry.

1M17 preparation protocol.

Native-ligand redocking evaluation.

Docking candidate processing.

Pose validation.

Structural results API.

Acceptance: A validated docking protocol with documented controls and limitations. 6. M5 — Discovery engineP3+Connect all predictions and structural measurements into the screening cascade.Deliver:

Configurable filters.

Uncertainty-aware review queues.

Pareto ranking.

Compound dossiers.

Exportable evidence reports.

Acceptance: A researcher can understand the evidence behind every prioritized compound. 7. M6 — Full applicationProduct release candidateBuild the complete dashboard and production-style API.Deliver:

Library upload.

Screening jobs.

Progress tracking.

Results exploration.

Molecular visualization.

Benchmark interface.

Report exports.

Acceptance: The complete 10,000-compound workflow can be run from the UI without manually executing scientific scripts. 8. M7 — Research-grade releaseFlagship v1.0Deliver:

Reproducible experiment archive.

Frozen model versions.

Public scientific documentation.

API documentation.

Dataset and model cards.

Tested deployment.

Example screening campaign.

Acceptance: Another researcher can reproduce the documented benchmark and operate the application on their own environment.

Recommended release gates

Release

Minimum evidence

v0.1

Installable packages and CI

v0.2

Chemistry and standardization pipeline

v0.3

Baseline EGFR and ADMET models

v0.4

Calibration and hard-split evaluations

v0.5

Working inference API

v0.6

Validated EGFR docking

v0.7

Screening cascade and compound dossiers

v0.9

Complete dashboard and end-to-end tests

v1.0

Reproducible flagship release

13. Research experiments that could make this project genuinely interesting

I would not stop once you get everything working.

There are several useful research questions built into the architecture.

Research question

Experiment

Do GNNs really outperform fingerprints?

Chemprop vs RF vs LightGBM across four splits

How much does scaffold separation hurt performance?

Random vs scaffold performance degradation

Does Butina clustering reveal more difficult generalization?

Compare scaffold and cluster evaluations

Does calibration improve candidate selection?

Calibrated vs uncalibrated selective prediction

Can ensemble disagreement identify unreliable molecules?

Error rate against ensemble uncertainty

Does domain similarity help identify model failure?

Error vs nearest-training-neighbor similarity

Do docking scores add information beyond 2D models?

Compare ranking and enrichment with and without docking

Can protein-structure choice change compound rankings?

Single-receptor vs multi-receptor evaluation

Do hard splits change model selection?

Select best model separately on random and scaffold validation

Can public assay data predict a separate assay better?

Primary assay vs independent EGFR assay

The most valuable experiment, in my opinion, is:

Does adding structure-aware evidence actually improve compound prioritization when the underlying predictions are evaluated on chemically novel compounds?

That is more interesting than demonstrating that a docking program can generate a molecular pose.

For this experiment, compare:

ADMET-only.

ADMET + EGFR potency.

ADMET + EGFR potency + docking.

The same combinations with uncertainty-aware abstention.

Evaluate against a genuinely independent assay dataset or a suitable held-out experimental reference, with appropriate confidence intervals.

Only claim improvement if the external experimental evaluation demonstrates it.

14. Engineering, deployment and governance requirements

A company-flagship prototype needs to anticipate problems that ordinary research notebooks do not.

Security

Validate all CSV, SDF and SMILES inputs.

Do not execute arbitrary user-supplied scripts or configuration files.

Keep uploads outside the public web directory.

Restrict access to uploaded libraries.

Use authentication for private projects.

Avoid logging full user compound libraries.

Set limits for uploaded data and computational jobs.

Reliability

Every background task should have an observable state.

Failed jobs should preserve useful error details.

Idempotent tasks must not create duplicate compound records.

Store immutable screening snapshots.

Version model and structural preparation protocols.

Maintain backups for metadata and scientific artifacts.

Scientific governance

Every model should have:

Intended use.

Endpoint definition.

Source dataset.

Dataset version.

Training splits.

Independent test results.

Calibration report.

Applicability-domain limitations.

Known failure modes.

Software and dependency versions.

For reporting, use TRIPOD+AI as a relevant checklist when presenting prediction-model development and evaluation, supplemented by structured model and dataset cards.

EQUATOR Network+1

Commercial-readiness considerations

Because you described this as a potential company flagship prototype, introduce a licence review before integrating any dataset or code into a commercial distribution.

Maintain:

licenses/
├── dependencies.csv
├── datasets.csv
├── model_licenses.csv
├── structure_sources.csv
└── third_party_notices/

Pay particular attention to ChEMBL's share-alike data conditions, OpenADMET ExpansionRx attribution and usage terms, and any optional commercial tools.

Do not use OpenEye components without the required licensing, for example; MolForge explicitly documents its OpenEye dependency as commercially licensed.

ChEMBL Interface Documentation+2

15. What your finished flagship product will demonstrate

Molecular Intelligence v1.0

George Railean | Dribbble

dribbble.com

Conceptual product visualization

Functional capability checklist

Upload and process 10,000 compounds

Predict EGFR kinase inhibition

Predict solubility, hERG and metabolic clearance

Compare Random Forest, LightGBM and Chemprop

Run scaffold and cluster benchmarks

Calculate calibration and confidence intervals

Identify uncertain predictions and abstain

Audit chemical and data leakage

Dock candidates against validated EGFR structures

Validate and visualize molecular poses

Generate Pareto-based candidate rankings

Produce individual compound dossiers

Track experiments using MLflow and DVC

Run the entire application using Docker

Your three biggest intellectual assets

I would treat these as three separate products within the flagship.

1. chemops — reusable chemistry infrastructure

A stable chemistry package that can support EGFR, other kinases and future drug-discovery applications.

2. trustbioeval — scientific trust infrastructure

A reusable framework to identify when models are reliable, poorly calibrated, contaminated or outside their applicability domain.

3. Molecular Intelligence — the commercial-facing application

The software that connects chemical preparation, predictive models, structural evidence and scientific decisions.

This is a strong architecture because the first two components can be reused in multiple research projects, while the third demonstrates their real-world value.

16. My recommended first implementation sprint

Do not start by building the dashboard.

Start by creating a single reproducible scientific workflow that produces a real EGFR dataset and baseline result.

Your first vertical slice should be:

First concrete deliverable

EGFR Research Pipeline v0.1

Input

ChEMBL 37 EGFR activity records (CHEMBL203).

Processing

Download and freeze the source dataset.

Filter the primary assay.

Validate exact IC50 measurements.

Standardize chemical structures.

Identify duplicates and parent compounds.

Calculate Morgan fingerprints and RDKit descriptors.

Generate random and scaffold splits.

Train Ridge, Random Forest and LightGBM.

Calculate MAE, RMSE and Spearman correlation.

Store experiment configurations and predictions.Output

egfr-research-v0.1/
├── dataset_card.yaml
├── curated_dataset.parquet
├── split_manifest.json
├── models/
├── predictions/
├── metrics.json
├── leakage_audit.json
├── mlflow_run/
└── research_report.md

Completion criteria

A fresh environment can reproduce the dataset curation, splits, baseline model results and leakage report from the documented source and configuration.

Once this works, add Chemprop, then ADMET, then calibration, then docking. This prevents you from trying to debug chemistry, GPU environments, model evaluation, docking preparation and frontend code simultaneously.

17. Final architectural decisions

Here is the specification I would freeze for the first implementation.

Decision

Selected approach

Platform

Molecular Intelligence

Target

Human EGFR wild-type

Target identifier

CHEMBL203

Structure

PDB 1M17 initially

Initial target endpoint

Biochemical IC50 / pIC50

ADMET endpoints

Solubility, hERG, microsomal clearance

Target data

ChEMBL 37

ADMET data

TDC + AqSolDB

External ADMET evaluation

OpenADMET ExpansionRx

Classical ML

RF + LightGBM

Deep learning

Chemprop D-MPNN

Evaluation

Random + scaffold + cluster + temporal where valid

Calibration

Temperature scaling for classification

Regression uncertainty

Ensembles + conformal intervals

Docking

AutoDock Vina

Deep-learning rescoring

GNINA

Pose validation

PoseBusters

Prioritization

Multi-objective / Pareto

API

FastAPI

UI

Next.js

GPU

NVIDIA CUDA-compatible environment

Experiment management

MLflow

Data reproducibility

DVC

Deployment

Docker

Three scientific restrictions I would not compromise on:

Do not mix different biological target variants or different activity assay types into one unexplained label.

Do not declare a molecule safe or promising solely because a model predicts a favorable score.

Do not present docking scores as experimentally measured binding affinities.

The three things to create in GitHub first

Repository 1

Repository 2

Repository 3

trustbioeval

An independent evaluation and model-reliability framework.

Keep the two scientific packages inside the monorepo initially, then split them into public repositories once their interfaces and tests are stable.

My final recommendation: make the EGFR research pipeline the first working artifact, and make the 10,000-compound screening application the final flagship demonstration. The research benchmark is what establishes scientific credibility; the application is what makes that credibility useful to other people.

Your first action should be to create the GitHub monorepo, freeze the EGFR ChEMBL 37 dataset contract and implement chemops before training a single neural network.