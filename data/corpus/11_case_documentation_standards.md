<!-- SYNTHETIC / FICTIONAL SOP — generated for an NLP/RAG demo. "Acme Pay", all entities, thresholds, and rules are invented and self-consistent within this corpus only. NOT real policy, NOT legal/compliance advice, NOT based on any real company. -->

# Acme Pay — AML Operations Manual
## Document 11: Case Documentation Standards

### 1. Principle
Every alert and investigation must be fully documented in the case-management system. If it is not recorded, it is treated as not done.

### 2. Required fields for every case
1. Alert ID and fired rule(s).
2. Severity (initial and confirmed).
3. Customer KYC summary and risk rating.
4. Investigation steps taken, with timestamps.
5. Evidence references (transaction IDs, counterparties, documents).
6. A written **narrative** explaining the analyst's reasoning.
7. **Disposition** (False Positive / Escalated / STR Filed / Account Exited).
8. Reviewer sign-off where required.

### 3. Narrative quality standard
The narrative must answer: **who, what, when, how much, and why it is or is not suspicious.** It must be understandable by a reviewer who has not seen the case.

### 4. Four-eyes review
- **Sev-1 and Sev-2** dispositions require a **second reviewer** (L2 or above) to sign off before the case is closed.
- Sev-3 and Sev-4 may be closed by a single analyst but are subject to sampling in quality review.

### 5. Quality review
A weekly quality review samples closed cases for completeness, accuracy, and SLA adherence. Findings feed analyst coaching and rule tuning.
