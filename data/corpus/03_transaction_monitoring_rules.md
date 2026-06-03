<!-- SYNTHETIC / FICTIONAL SOP — generated for an NLP/RAG demo. "Acme Pay", all entities, thresholds, and rules are invented and self-consistent within this corpus only. NOT real policy, NOT legal/compliance advice, NOT based on any real company. -->

# Acme Pay — AML Operations Manual
## Document 03: Transaction Monitoring Rules

The transaction monitoring system (TMS) runs the following named rules. Each fired rule generates an alert with an assigned severity (see Document 05).

### Rule TM-01 — High-value single transfer
Any single transfer **≥ ₹10,00,000** generates an alert. Severity: **Sev-3 (Medium)**.

### Rule TM-02 — Rapid pass-through (funnelling)
Funds received and then transferred out within **60 minutes**, where the outflow is **≥ 90%** of the inflow, across **3 or more** events in a rolling 24 hours. Severity: **Sev-2 (High)**.

### Rule TM-03 — Structuring pattern
**3 or more** transactions, each between **₹8,00,000 and ₹9,99,999**, to or from the same counterparty cluster within a rolling **48 hours**. Severity: **Sev-2 (High)**. See Document 04 for the dedicated SOP.

### Rule TM-04 — Dormant-then-active
An account dormant for **≥ 180 days** that suddenly transacts **≥ ₹5,00,000** within 24 hours of reactivation. Severity: **Sev-3 (Medium)**.

### Rule TM-05 — High-risk geography
Any transaction to or from a counterparty in a **high-risk jurisdiction** (per the Compliance-maintained high-risk country list). Severity: **Sev-2 (High)**.

### Rule TM-06 — Velocity spike
Transaction count or value exceeding **5×** the customer's 90-day rolling average in a single day. Severity: **Sev-4 (Low)** unless combined with another fired rule, in which case severity is raised one level.

### Rule TM-07 — Round-amount cycling
Repeated round-number transfers (multiples of ₹50,000) cycling between a small set of linked accounts. Severity: **Sev-3 (Medium)**.

### Combination escalation
When **two or more** rules fire on the same customer within 24 hours, the combined alert severity is raised by **one level** above the highest individual rule.
