# Assessing Access to Clean Drinking Water Under Drought
## UC Santa Barbara Economics Undergraduate Seniors Thesis

By Tony Segal

Advised by Dr. Olivier Deschenes

Affiliation: University of California, Santa Barbara

Last Update: March 20, 2026

This repository was used to complete my undergraduate senior thesis at UCSB which analyzes access to safe drinking water in the United States. 

## Abstract
This paper estimates the causal effect of drought on drinking water quality across the United States using a county-level event study design from 2005-2019. Exploiting quasirandom variation in drought using Palmer Drought Severity Index (PDSI), we identify treated counties experiencing two consecutive years of severe drought and compare them against counties remaining in neutral conditions. Using a novel dataset of 32 million chemical samples collected across 89,000 public water systems, we estimate effects on inorganic compounds (IOC), volatile organic compounds (VOC), arsenic, and total trihalomethanes (TTHM) separately for groundwater and surface water sources. Results indicate that drought increases groundwater VOC, groundwater arsenic, and surface water TTHMs, while decreasing groundwater IOC and surface water arsenic. Demographic interaction analysis reveals heterogeneous effects across socioeconomic groups including Latino communities facing comparatively lower surface water arsenic exposure during drought while Black communities experience higher arsenic and IOC concentrations. These findings highlight the uneven burden drought places on disadvantaged populations and carry important implications for water infrastructure investment and climate adaptation policy.

## Data
Raw data for this project was originally obtained and cleaned by the University of Chicago, Energy and Environment Lab from Dr. Wes Austin at the U.S. Environmental Protection Agency (EPA). Raw data files are not included due to their large size, but may be obtained by contacting the author of this paper.

The original data containing public water system (PWS) sample-level observations has a lot of missing county data. `fill_counties.py` uses the EPA's Community Water Systems boundary dataset to identify counties based on majority PWS service zones.

Some summary statistics are presented in `summary_stat.ipynb`.

## Workflow
From the raw data with filled counties the cleaned regression ready data can be obtained from running:
```
Data_Clean_Workflow.py
```
which calls on functions found in `Processing_Functions.py`. Cleaned data sets are stored in the `data` folder.

To produce the tables and figures referenced in the paper for both the main and interaction effects, the following Juypter notebook can be used:
```
Main_Chem_Analysis_Figures&Tables.ipynb
```
which calls on functions found in `Analysis_Functions.py`. Figure images are stored in the `results` folder, while Tables are printed in latex in the notebook.

Robustness checks for the main and interaction effects are analyzed in the following notebook:
```
Robustness_Checks.ipynb
```
which calls on functions found in `Robustness_Functions.py`.

## Paper
The paper writen in latex with tables and figures is in `Paper/Main_WaterQuality_paper.tex`. After compiling the .tex file, the final senior thesis is presented in:
```
Paper/Drought_on_Drinking_Water_Quality_(Final).pdf
```
All citations can be found in `Paper/WaterQuality_references.bib`.

