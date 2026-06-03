<!-- SYNTHETIC / FICTIONAL SOP — generated for an NLP/RAG demo. "Acme Pay", all entities, thresholds, and rules are invented and self-consistent within this corpus only. NOT real policy, NOT legal/compliance advice, NOT based on any real company. -->

# Acme Pay — AML Operations Manual
## Document 05: Alert Triage Workflow & SLAs

### 1. Severity levels
| Severity | Label | Examples | Triage SLA |
|----------|-------|----------|------------|
| Sev-1 | Critical | Confirmed sanctions hit; law-enforcement request; clear terrorist-financing indicator | Within **2 hours** |
| Sev-2 | High | Structuring (TM-03), pass-through (TM-02), high-risk geography (TM-05) | Within **8 business hours** |
| Sev-3 | Medium | High-value single transfer (TM-01), dormant-then-active (TM-04) | Within **2 business days** |
| Sev-4 | Low | Velocity spike (TM-06) alone | Within **5 business days** |

"Triage SLA" is the time from alert creation to first analyst action and severity confirmation.

### 2. Triage steps (all alerts)
1. **Acknowledge** the alert in the case system within SLA.
2. **Validate** the fired rule and confirm or adjust severity.
3. **Gather context:** KYC tier, risk rating, transaction history, counterparties, prior alerts.
4. **Decide a path:** Investigate further, dispose as False Positive (Document 12), or escalate (Document 06).
5. **Record** every step in the case record (Document 11).

### 3. SLA breaches
If an alert cannot be actioned within SLA, the analyst must flag it to the Team Lead **before** the SLA expires. Unflagged breaches are reported in the weekly quality review.

### 4. Workload priority
Analysts work alerts in strict severity order: all open Sev-1 first, then Sev-2, then Sev-3, then Sev-4. Within a severity, oldest-first.
