<!-- SYNTHETIC / FICTIONAL SOP — generated for an NLP/RAG demo. "Acme Pay", all entities, thresholds, and rules are invented and self-consistent within this corpus only. NOT real policy, NOT legal/compliance advice, NOT based on any real company. -->

# Acme Pay AML Operations Manual — Synthetic Corpus

This folder is the **only ingestion point** for the SOP Assistant (Project 2). Every file is a
fictional Standard Operating Procedure for the invented company "Acme Pay". All thresholds,
rules, roles, and timelines are invented and kept **self-consistent across documents** so the
RAG system has clean ground truth.

**Nothing here is real policy, real law, or based on any real company.** It exists solely to
demonstrate an NLP/RAG pipeline without using any confidential or copyrighted material.

## Contents
- 01 Overview & Glossary
- 02 KYC & Onboarding
- 03 Transaction Monitoring Rules (TM-01 … TM-07)
- 04 Structuring Detection SOP
- 05 Alert Triage Workflow & SLAs
- 06 Escalation Matrix
- 07 STR Filing Procedure
- 08 CTR Reporting Thresholds
- 09 PEP Handling & EDD
- 10 Sanctions Screening SOP
- 11 Case Documentation Standards
- 12 False Positive Handling
- 13 Data Retention Policy
- 14 Analyst Training Module
- 15 FAQ

## How it is ingested
The pipeline loads every `.md` in this folder, splits on headings into chunks, embeds them,
and persists them to the vector store (`make corpus` is not needed — these files are already
written; run `make index` / `scripts/02_build_index.py` to build the index).

## Deliberately absent topics (for refusal testing)
There is intentionally **no** content on: company stock price, employee salaries or HR leave,
IT password resets, marketing strategy, or software deployment. Questions on these should
trigger the assistant's "not covered in the SOPs" refusal.
