<!-- SYNTHETIC / FICTIONAL SOP — generated for an NLP/RAG demo. "Acme Pay", all entities, thresholds, and rules are invented and self-consistent within this corpus only. NOT real policy, NOT legal/compliance advice, NOT based on any real company. -->

# Acme Pay — AML Operations Manual
## Document 06: Escalation Matrix

### 1. Standard escalation path
L1 Analyst → L2 Senior Analyst → Team Lead → MLRO.

### 2. Escalation matrix by trigger
| Trigger | Escalate to | Timeframe | Required action |
|---------|-------------|-----------|-----------------|
| Sev-1 (Critical) alert | MLRO (via Team Lead) | Within **1 hour** of confirmation | Immediate review; account freeze if warranted |
| Confirmed sanctions hit | MLRO **and** Sanctions Desk | **Immediately** | Freeze account; block transactions; prepare STR |
| Structuring suspected (Sev-2) | L2 Senior Analyst → Team Lead | Within **4 business hours** | Prepare STR recommendation |
| PEP match requiring decision | Sanctions Desk → MLRO | Within **1 business day** | EDD + MLRO sign-off (Document 09) |
| Law-enforcement / court request | MLRO **and** Compliance Head | **Immediately** | Do not tip off the customer; legal review |
| Repeat offender (3+ STRs in 12 months) | MLRO | Within **2 business days** | Consider account exit |

### 3. Account freeze authority
- **L1/L2 Analyst:** may recommend a freeze but may **not** execute one.
- **Team Lead:** may execute a temporary freeze for up to 48 hours.
- **MLRO:** may execute or extend an indefinite freeze.

### 4. Tipping-off rule
Under no circumstances may any analyst inform a customer that they are the subject of an STR or investigation. Tipping off is prohibited and is itself a reportable breach.
