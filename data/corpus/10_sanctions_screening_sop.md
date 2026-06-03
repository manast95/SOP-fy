<!-- SYNTHETIC / FICTIONAL SOP — generated for an NLP/RAG demo. "Acme Pay", all entities, thresholds, and rules are invented and self-consistent within this corpus only. NOT real policy, NOT legal/compliance advice, NOT based on any real company. -->

# Acme Pay — AML Operations Manual
## Document 10: Sanctions & Watchlist Screening SOP

### 1. When screening runs
- **At onboarding** for every new customer and beneficial owner.
- **Real-time** on every transaction against the consolidated watchlist.
- **Daily batch re-screening** of the entire customer base against updated lists.

### 2. Match scoring
The screening engine produces a fuzzy name-match score from 0 to 100.
- Score **≥ 85**: routed for **mandatory manual review** by the Sanctions Desk.
- Score **70–84**: routed for analyst review (secondary).
- Score **< 70**: auto-cleared, logged.

### 3. Adjudication
The Sanctions Desk dispositions each match as:
- **True positive (confirmed hit):** trigger immediate escalation (Document 06) — freeze account, notify MLRO and Sanctions Desk, prepare STR within 24 hours (Document 07).
- **False positive:** document the rationale (Document 12) and clear.
- **Indeterminate:** escalate to MLRO for decision.

### 4. List management
The consolidated watchlist is refreshed at least **daily**. Any list update automatically triggers a re-screen of the full customer base within **24 hours**.

### 5. Blocking and reporting
A confirmed sanctions hit results in an immediate transaction block and account freeze pending MLRO direction. No funds may be released without MLRO authorisation.
